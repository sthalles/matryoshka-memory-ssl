import unittest
import torch
import torch.nn as nn

from criterion import Criterion
from eval_knn import evaluate_scales_knn
from head import MatryoshkaProjectionHead
from main_matryoshka import resolve_scale_configs
from memory_bank import MemoryBank
from random_partition import RandomPartition
import models
import utils


class TestMatryoshka(unittest.TestCase):
    def test_resolve_scale_configs_valid_and_broadcast(self):
        scales, mems, parts = resolve_scale_configs(
            [64, 128, 256, 384],
            [4096, 8192, 16384, 32768],
            [1024, 2048, 4096, 8192],
            embed_dim=384,
            global_batch_size=1024,
        )
        self.assertEqual(scales, [64, 128, 256, 384])
        self.assertEqual(mems, [4096, 8192, 16384, 32768])
        self.assertEqual(parts, [1024, 2048, 4096, 8192])

        scales, mems, parts = resolve_scale_configs(
            [64, 128, 256, 384],
            [16384],
            [4096],
            embed_dim=384,
            global_batch_size=512,
        )
        self.assertEqual(mems, [16384, 16384, 16384, 16384])
        self.assertEqual(parts, [4096, 4096, 4096, 4096])

    def test_resolve_scale_configs_invalid(self):
        with self.assertRaises(ValueError):
            resolve_scale_configs([64, 512], [4096, 8192], [1024, 2048], 384, 1024)
        with self.assertRaises(ValueError):
            resolve_scale_configs([64, 128], [4096, 8192], [1024, 2048], 384, 300)
        with self.assertRaises(ValueError):
            resolve_scale_configs([64, 128], [4096, 8192], [1000, 2048], 384, 1024)
        with self.assertRaises(ValueError):
            resolve_scale_configs([64, 128, 256], [4096, 8192], [1024], 384, 1024)

    def test_prefix_slicing_isolation(self):
        scales = [64, 128, 256, 384]
        head = MatryoshkaProjectionHead(scales=scales, hidden_dim=128, bottleneck_dim=32)
        head.eval()

        rep_a = torch.randn(4, 384)
        rep_b = rep_a.clone()
        rep_b[:, 64:] += 10.0  # perturb only dimensions beyond Scale 64

        out_a = head(rep_a)
        out_b = head(rep_b)

        self.assertEqual(len(out_a), len(scales))
        # Scale 64 must be bit-for-bit identical; larger scales must differ
        self.assertTrue(torch.equal(out_a[0], out_b[0]))
        for idx in range(1, len(scales)):
            self.assertFalse(torch.allclose(out_a[idx], out_b[idx]))

        # All Embeddings must be unit L2-normalized
        for emb in out_a:
            norms = emb.norm(dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_end_to_end_two_view_and_multicrop_step(self):
        torch.manual_seed(0)
        scales = [64, 128, 256, 384]
        memory_sizes = [16, 32, 64, 128]
        partition_sizes = [4, 8, 16, 32]
        bottleneck_dim = 32
        batch_size = 4

        for local_crops in (0, 2):
            ncrops = 2 + local_crops
            student_backbone = models.vit_small(
                patch_size=16,
                drop_path_rate=0.1,
                return_all_tokens=False,
                masked_im_modeling=False,
                use_mean_pooling=False,
            )
            teacher_backbone = models.vit_small(
                patch_size=16,
                drop_path_rate=0.0,
                return_all_tokens=False,
                masked_im_modeling=False,
                use_mean_pooling=False,
            )

            student = utils.MultiCropWrapper(
                student_backbone,
                MatryoshkaProjectionHead(
                    scales=scales,
                    use_bn=False,
                    hidden_dim=128,
                    bottleneck_dim=bottleneck_dim,
                ),
            )
            teacher = utils.MultiCropWrapper(
                teacher_backbone,
                MatryoshkaProjectionHead(
                    scales=scales,
                    use_bn=False,
                    hidden_dim=128,
                    bottleneck_dim=bottleneck_dim,
                ),
            )
            teacher.load_state_dict(student.state_dict())
            for p in teacher.parameters():
                p.requires_grad = False

            memory_banks = nn.ModuleList(
                [MemoryBank(ncrops, K=k, out_dim=bottleneck_dim) for k in memory_sizes]
            )
            random_partitionings = nn.ModuleList(
                [RandomPartition(ncrops, n_prototypes=k) for k in memory_sizes]
            )
            criterion = Criterion()

            images = [torch.randn(batch_size, 3, 224, 224) for _ in range(2)]
            images += [torch.randn(batch_size, 3, 96, 96) for _ in range(local_crops)]

            s_embs = student(images)
            with torch.no_grad():
                t_embs = teacher(images[:2])

            ce_per_scale = []
            for idx, part_size in enumerate(partition_sizes):
                self.assertEqual(s_embs[idx].shape, (ncrops * batch_size, bottleneck_dim))
                self.assertEqual(t_embs[idx].shape, (2 * batch_size, bottleneck_dim))

                s_logits = memory_banks[idx](s_embs[idx]) / 0.1
                t_logits = memory_banks[idx](t_embs[idx], update=True) / 0.04
                s_blocks, t_blocks = random_partitionings[idx](
                    s_logits, t_logits, part_size
                )
                ce_per_scale.append(criterion(s_blocks, t_blocks))

            loss = sum(ce_per_scale) / len(ce_per_scale)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()

            # Every trainable parameter in student (backbone + all 4 heads) must get gradients
            missing_grads = [
                name
                for name, p in student.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            # mask_token is only used when masked_im_modeling=True
            missing_grads = [n for n in missing_grads if "mask_token" not in n]
            self.assertEqual(missing_grads, [], f"Missing gradients for: {missing_grads}")

            # Every Memory Bank FIFO pointer must advance by batch_size
            for bank, k in zip(memory_banks, memory_sizes):
                self.assertEqual(int(bank.queue_ptr.item()), batch_size % k)

            # Checkpoint round-trip on memory_banks
            saved = memory_banks.state_dict()
            restored = nn.ModuleList(
                [MemoryBank(ncrops, K=k, out_dim=bottleneck_dim) for k in memory_sizes]
            )
            restored.load_state_dict(saved, strict=True)
            for orig, loaded in zip(memory_banks, restored):
                self.assertTrue(torch.equal(orig.queue, loaded.queue))
                self.assertTrue(torch.equal(orig.queue_ptr, loaded.queue_ptr))

            # EMA update matches parameter list cleanly
            with torch.no_grad():
                s_params = list(student.parameters())
                t_params = list(teacher.parameters())
                self.assertEqual(len(s_params), len(t_params))
                for ps, pt in zip(s_params, t_params):
                    self.assertEqual(ps.shape, pt.shape)
                    pt.data.mul_(0.992).add_(0.008 * ps.detach().data)

    def test_evaluate_scales_knn(self):
        torch.manual_seed(0)
        num_classes = 5
        # Construct 20 train and 10 val samples with clear class clusters in the first 64 dims
        centers = torch.randn(num_classes, 384)
        train_labels = torch.arange(num_classes).repeat_interleave(4)
        test_labels = torch.arange(num_classes).repeat_interleave(2)
        train_feats = centers[train_labels] + 0.05 * torch.randn(len(train_labels), 384)
        test_feats = centers[test_labels] + 0.05 * torch.randn(len(test_labels), 384)

        results = evaluate_scales_knn(
            train_feats,
            train_labels,
            test_feats,
            test_labels,
            scales=[64, 128, 256, 384],
            nb_knn=[1, 3],
            temperature=0.07,
            num_classes=num_classes,
        )
        self.assertEqual(sorted(results.keys()), [64, 128, 256, 384])
        for scale in [64, 128, 256, 384]:
            top1, top5 = results[scale][3]
            self.assertEqual(top1, 100.0)
            self.assertEqual(top5, 100.0)

        with self.assertRaises(ValueError):
            evaluate_scales_knn(
                train_feats, train_labels, test_feats, test_labels, scales=[512], nb_knn=[1], temperature=0.07, num_classes=num_classes
            )


if __name__ == "__main__":
    unittest.main()
