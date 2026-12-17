import unittest
import torch
import torch.nn as nn

from criterion import Criterion
from cross_memory import (
    CrossMemoryCriterion,
    map_slots_between_banks,
    recency_aligned_slot_ids,
)
from eval_knn import evaluate_scales_knn
from eval_linear import MatryoshkaLinearProbes
from head import MatryoshkaProjectionHead
from main_matryoshka import resolve_scale_configs, validate_train_dataset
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

    def test_validate_train_dataset_blocks_split_leakage(self):
        class DummyDataset:
            def __init__(self, classes):
                self.classes = classes

        # Normal ImageNet class folders pass
        validate_train_dataset(DummyDataset(["n01440764", "n01443537"]), "/data/IN2012/train")
        # Accidentally passing dataset root with train/ and val/ raises immediately
        with self.assertRaises(ValueError):
            validate_train_dataset(DummyDataset(["train", "val"]), "/data/IN2012")
        with self.assertRaises(ValueError):
            validate_train_dataset(DummyDataset(["train", "test"]), "/data/IN2012")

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

    def test_recency_aligned_slot_ids_across_wraparound(self):
        # Two Memory Banks of different sizes updated in lockstep across multiple wrap-arounds
        bank_small = MemoryBank(ncrops=2, K=16, out_dim=8)
        bank_large = MemoryBank(ncrops=2, K=64, out_dim=8)
        batch_size = 4
        offsets = torch.arange(16)

        for step in range(25):
            # Unique deterministic vector per historical image
            ids = torch.arange(step * batch_size, (step + 1) * batch_size, dtype=torch.float32)
            keys = ids.unsqueeze(1).repeat(1, 8)
            bank_small.update_queue(keys)
            bank_large.update_queue(keys)

            if step >= 3:  # bank_small is completely filled with shared images
                ptr_s = int(bank_small.queue_ptr.item())
                ptr_l = int(bank_large.queue_ptr.item())
                slots_s = recency_aligned_slot_ids(ptr_s, 16, offsets)
                slots_l = recency_aligned_slot_ids(ptr_l, 64, offsets)
                self.assertTrue(
                    torch.equal(bank_small.queue[:, slots_s], bank_large.queue[:, slots_l]),
                    f"Misalignment at step={step} (ptr_s={ptr_s}, ptr_l={ptr_l})",
                )
                # Direct slot-to-slot mapping (used by Coarse-to-Fine Memory Routing)
                query_slots = torch.tensor([[0, 3, 7, 15], [1, 5, 9, 12]])
                mapped_slots = map_slots_between_banks(query_slots, ptr_s, 16, ptr_l, 64)
                self.assertTrue(
                    torch.equal(
                        bank_small.queue[:, query_slots],
                        bank_large.queue[:, mapped_slots],
                    ),
                    f"Slot mapping mismatch at step={step}",
                )

    def test_cross_memory_all_modes_and_gradients(self):
        torch.manual_seed(0)
        memory_sizes = [16, 32, 64, 128]
        partition_sizes = [4, 8, 16, 32]
        ptrs_before = [4, 12, 20, 36]
        batch_size = 4

        for ncrops in (2, 4):
            for mode in ("none", "consensus", "fine_to_coarse", "bidirectional", "routed"):
                crit = CrossMemoryCriterion(
                    ncrops=ncrops,
                    memory_sizes=memory_sizes,
                    partition_sizes=partition_sizes,
                    mode=mode,
                    routed_topk=8,
                )
                s_logits = [
                    torch.randn(ncrops * batch_size, k, requires_grad=True)
                    for k in memory_sizes
                ]
                t_logits = [
                    torch.randn(2 * batch_size, k, requires_grad=True)
                    for k in memory_sizes
                ]

                loss, per_scale = crit(s_logits, t_logits, ptrs_before)
                self.assertEqual(len(per_scale), len(memory_sizes))
                self.assertTrue(torch.isfinite(loss).item())

                if mode == "none":
                    self.assertEqual(loss.item(), 0.0)
                    continue

                loss.backward()
                # Teacher logits must never receive gradients
                for t in t_logits:
                    self.assertIsNone(t.grad)

                if mode in ("consensus", "bidirectional"):
                    for s in s_logits:
                        self.assertIsNotNone(s.grad)
                        self.assertGreater(s.grad.abs().sum().item(), 0.0)
                elif mode == "fine_to_coarse":
                    for idx, s in enumerate(s_logits):
                        if idx < len(s_logits) - 1:
                            self.assertIsNotNone(s.grad)
                            self.assertGreater(s.grad.abs().sum().item(), 0.0)
                        else:
                            self.assertIsNone(s.grad)
                elif mode == "routed":
                    for idx, s in enumerate(s_logits):
                        if idx == 0:
                            self.assertIsNone(s.grad)
                        else:
                            self.assertIsNotNone(s.grad)
                            self.assertGreater(s.grad.abs().sum().item(), 0.0)

    def test_routed_mode_selects_exact_coarse_neighbors(self):
        # Verify routed loss computes cross-entropy strictly over the mapped top-R coarse slots
        crit = CrossMemoryCriterion(
            ncrops=2,
            memory_sizes=[8, 16],
            partition_sizes=[4, 8],
            mode="routed",
            routed_topk=3,
        )
        ptrs_before = [4, 12]
        # Sample 0 prefers coarse slots {0, 1, 2}; sample 1 prefers {5, 6, 7}
        t0 = torch.full((4, 8), -10.0)
        t0[0, [0, 1, 2]] = 5.0
        t0[2, [0, 1, 2]] = 5.0
        t0[1, [5, 6, 7]] = 5.0
        t0[3, [5, 6, 7]] = 5.0
        s0 = torch.zeros(4, 8, requires_grad=True)

        torch.manual_seed(42)
        s1 = torch.randn(4, 16, requires_grad=True)
        t1 = torch.randn(4, 16)

        loss, per_scale = crit([s0, s1], [t0, t1], ptrs_before)
        self.assertEqual(per_scale[0].item(), 0.0)
        loss.backward()

        # Gradients on s1 must be strictly non-zero ONLY on the mapped top-3 slots for each sample
        expected_s0 = set(map_slots_between_banks(torch.tensor([0, 1, 2]), 4, 8, 12, 16).tolist())
        expected_s1 = set(map_slots_between_banks(torch.tensor([5, 6, 7]), 4, 8, 12, 16).tolist())
        nonzero_row0 = set(torch.nonzero(s1.grad[0].abs() > 0).squeeze(-1).tolist())
        nonzero_row1 = set(torch.nonzero(s1.grad[1].abs() > 0).squeeze(-1).tolist())
        self.assertEqual(nonzero_row0, expected_s0)
        self.assertEqual(nonzero_row1, expected_s1)

    def test_routed_progressive_topks(self):
        torch.manual_seed(0)
        memory_sizes = [16, 32, 64, 128]
        partition_sizes = [4, 8, 16, 32]
        crit = CrossMemoryCriterion(
            ncrops=2,
            memory_sizes=memory_sizes,
            partition_sizes=partition_sizes,
            mode="routed",
            routed_topk=[8, 4, 2],
        )
        self.assertEqual(crit.routed_topks, [8, 4, 2])
        s_logits = [torch.randn(8, k, requires_grad=True) for k in memory_sizes]
        t_logits = [torch.randn(8, k) for k in memory_sizes]
        loss, per_scale = crit(s_logits, t_logits, [4, 8, 16, 32])
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(per_scale[0].item(), 0.0)
        loss.backward()
        self.assertIsNone(s_logits[0].grad)
        for s in s_logits[1:]:
            self.assertIsNotNone(s.grad)

        with self.assertRaises(ValueError):
            CrossMemoryCriterion(
                ncrops=2,
                memory_sizes=memory_sizes,
                partition_sizes=partition_sizes,
                mode="routed",
                routed_topk=[8, 4],
            )

    def test_teacher_diffusion_identity_and_raw_enqueue(self):
        torch.manual_seed(0)
        bank = MemoryBank(ncrops=2, K=32, out_dim=16)
        x = nn.functional.normalize(torch.randn(8, 16), dim=-1)  # 2 views * bs=4

        # alpha=0.0 must be bit-for-bit identical to forward()
        raw = bank(x, update=False)
        zero_diff = bank.diffuse_and_forward(x, alpha=0.0, topk=8, temp=0.07, update=False)
        self.assertTrue(torch.equal(raw, zero_diff))

        # alpha>0 produces valid cosine similarities in [-1, 1] and differs from raw
        ptr_before = int(bank.queue_ptr.item())
        diff_logits = bank.diffuse_and_forward(x, alpha=0.25, topk=4, temp=0.07, update=True)
        self.assertEqual(diff_logits.shape, raw.shape)
        self.assertTrue(torch.isfinite(diff_logits).all().item())
        self.assertLessEqual(diff_logits.abs().max().item(), 1.0 + 1e-5)
        self.assertFalse(torch.allclose(raw, diff_logits))

        # FIFO enqueue must strictly store the RAW undiffused second teacher view
        expected_enqueued = x.chunk(2)[1].T
        actual_enqueued = bank.queue[:, ptr_before : ptr_before + 4]
        self.assertTrue(torch.allclose(actual_enqueued, expected_enqueued, atol=1e-6))

    def test_matryoshka_linear_probes_and_scaled_lrs(self):
        probes = MatryoshkaLinearProbes(
            scales=[64, 128, 256, 384],
            embed_dim=384,
            n_last_blocks=4,
            num_labels=10,
            include_multi_block=True,
        )
        last_cls = torch.randn(4, 384)
        concat_cls = torch.randn(4, 384 * 4)
        outputs = probes(last_cls, concat_cls)
        self.assertEqual(
            set(outputs.keys()),
            {"scale_64", "scale_128", "scale_256", "scale_384", "dino_4blk"},
        )
        for logits in outputs.values():
            self.assertEqual(logits.shape, (4, 10))

        groups = {g["head_name"]: g["lr"] for g in probes.param_groups_with_scaled_lr(0.001, ref_dim=1536)}
        self.assertAlmostEqual(groups["dino_4blk"], 0.001)
        self.assertAlmostEqual(groups["scale_384"], 0.004)
        self.assertAlmostEqual(groups["scale_64"], 0.024)


if __name__ == "__main__":
    unittest.main()
