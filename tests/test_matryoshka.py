import io
import os
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from criterion import Criterion
from cross_memory import (
    CrossMemoryCriterion,
    map_slots_between_banks,
    recency_aligned_slot_ids,
)
from eval_davis import (
    compute_video_mean_jaccard,
    label_propagation_from_reps,
    restrict_neighborhood,
)
from eval_knn import evaluate_scales_knn
from eval_linear import MatryoshkaLinearProbes
from eval_ood_and_norms import (
    TarWnidDataset,
    compute_effective_rank,
    masked_topk_accuracy,
)
from eval_retrieval import compute_map, rank_single_scale, rank_two_stage
from franca_mrl import MRLDINOHead, MRLDINOLoss
from head import MatryoshkaProjectionHead
from main_matryoshka import resolve_scale_configs, validate_train_dataset
from masking import MaskingGenerator, sample_batch_patch_masks
from memory_bank import MemoryBank
from patch_memory import (
    PatchMemoryCriterion,
    build_patch_memory_banks,
    resolve_patch_memory_configs,
    select_patch_indices_for_enqueue,
)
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

    def test_retrieval_map_and_two_stage_rerank(self):
        # 1. Exact mAP with junk ignored
        ranks = np.array([[2, 0], [0, 2], [1, 1], [3, 3]])  # 4 db, 2 queries
        gnd = [
            {"ok": [0], "junk": [2]},  # junk at rank 0 is skipped -> ok is effectively rank 0 -> AP=1.0
            {"ok": [0, 2], "junk": []},  # ok at ranks 0 and 1 -> AP=1.0
        ]
        mean_ap, mean_prs = compute_map(ranks, gnd, kappas=(1, 5))
        self.assertAlmostEqual(mean_ap, 1.0, places=4)
        self.assertAlmostEqual(float(mean_prs[0]), 1.0, places=4)

        # 2. Two-stage coarse-to-fine rerank matches full fine when M = N_db
        torch.manual_seed(7)
        q = torch.randn(5, 32)
        db = torch.randn(20, 32)
        full_fine = rank_single_scale(q, db, scale=32)
        two_stage_all = rank_two_stage(q, db, coarse_scale=8, fine_scale=32, shortlist_size=20)
        self.assertTrue(np.array_equal(full_fine, two_stage_all))

        # 3. Two-stage rerank fixes coarse tie inside shortlist using fine coordinates
        q_toy = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        db_toy = torch.tensor([
            [1.0, 0.0, -1.0, 0.0],  # tied on coarse [:2], opposite on fine [:4]
            [1.0, 0.0,  1.0, 0.0],  # tied on coarse [:2], identical on fine [:4]
            [-1.0, 0.0, 0.0, 0.0],  # far negative
        ])
        reranked = rank_two_stage(q_toy, db_toy, coarse_scale=2, fine_scale=4, shortlist_size=2)
        self.assertEqual(int(reranked[0, 0]), 1)
        self.assertEqual(int(reranked[1, 0]), 0)

    def test_masked_ood_topk_accuracy(self):
        # 10-class full space; valid subset is {2, 5, 8}
        valid = torch.tensor([2, 5, 8], dtype=torch.long)
        logits = torch.zeros(2, 10)
        # Sample 0: true class=5, huge distractor at invalid class 0 must be ignored
        logits[0, 0] = 100.0
        logits[0, 5] = 2.0
        logits[0, 2] = 1.0
        # Sample 1: true class=8, valid class 2 beats 8 (wrong top1, right top2)
        logits[1, 1] = 50.0
        logits[1, 2] = 3.0
        logits[1, 8] = 1.5
        targets = torch.tensor([5, 8], dtype=torch.long)
        c1, c2 = masked_topk_accuracy(logits, targets, valid, topk=(1, 2))
        self.assertEqual(c1, 1.0)
        self.assertEqual(c2, 2.0)

    def test_tar_wnid_dataset_loading(self):
        wnid_map = {"n00000001": 10, "n00000002": 42}
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = os.path.join(tmpdir, "toy_ood.tar")
            with tarfile.open(tar_path, "w") as tf:
                for wnid, fname in [("n00000001", "a.jpg"), ("n00000002", "b.png"), ("ignored", "c.jpg")]:
                    buf = io.BytesIO()
                    Image.new("RGB", (16, 16), color=(128, 64, 32)).save(buf, format="JPEG")
                    raw = buf.getvalue()
                    info = tarfile.TarInfo(name=f"root/{wnid}/{fname}")
                    info.size = len(raw)
                    tf.addfile(info, io.BytesIO(raw))

            ds = TarWnidDataset(tar_path, wnid_map)
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds.valid_in1k_indices, [10, 42])
            self.assertIsInstance(ds.samples[0][0], tarfile.TarInfo)
            img0, lbl0 = ds[0]
            img1, lbl1 = ds[1]
            ds.close()
            self.assertEqual(img0.size, (16, 16))
            self.assertEqual((lbl0, lbl1), (10, 42))

    def test_compute_effective_rank_bounds(self):
        torch.manual_seed(0)
        iso = torch.randn(512, 32)
        res_iso = compute_effective_rank(iso)
        self.assertGreater(res_iso["effective_rank"], 25.0)
        self.assertLessEqual(res_iso["effective_rank"], 32.0)

        # Rank-1 features must have effective rank ~ 1.0
        v = torch.randn(1, 32)
        scalars = torch.randn(128, 1)
        collapsed = scalars @ v
        res_col = compute_effective_rank(collapsed)
        self.assertAlmostEqual(res_col["effective_rank"], 1.0, places=2)

    def test_franca_mrl_head_and_sinkhorn_loss(self):
        torch.manual_seed(0)
        scales = [48, 96, 192, 384, 768]
        head = MRLDINOHead(
            in_dim=768,
            out_dim=256,
            hidden_dim=64,
            bottleneck_dim=32,
            nesting_list=scales,
        )
        self.assertEqual(head.prototype_counts, [16, 32, 64, 128, 256])
        # Verify trunc_normal_(std=0.02) initialized weight_norm's actual original1 parameter
        orig1_std = head.last_layers[-1].parametrizations.weight.original1.std().item()
        self.assertLess(orig1_std, 0.03)

        x_s = torch.randn(12, 768, requires_grad=True)  # 3 crops * bs=4
        x_t = torch.randn(8, 768)  # 2 global crops * bs=4
        s_out = head(x_s)
        with torch.no_grad():
            t_out = head(x_t)

        loss_fn = MRLDINOLoss(student_temp=0.1, sinkhorn_iterations=3)
        t_probs = loss_fn.sinkhorn_knopp_teacher(t_out, teacher_temp=0.07)
        for p, n_proto in zip(t_probs, head.prototype_counts):
            self.assertEqual(p.shape, (8, n_proto))
            self.assertTrue(torch.allclose(p.sum(dim=-1), torch.ones(8), atol=1e-4))

        loss, per_scale = loss_fn(s_out, t_out, teacher_temp=0.07, n_student_crops=3, n_teacher_crops=2)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(len(per_scale), 5)
        loss.backward()
        self.assertIsNotNone(x_s.grad)
        self.assertTrue(torch.isfinite(x_s.grad).all().item())

    def test_vitb_five_scale_active_memory_config(self):
        scales, mems, parts = resolve_scale_configs(
            [48, 96, 192, 384, 768],
            [4096, 8192, 16384, 32768, 65536],
            [1024, 2048, 4096, 8192, 16384],
            embed_dim=768,
            global_batch_size=1024,
        )
        self.assertEqual(scales, [48, 96, 192, 384, 768])
        crit = CrossMemoryCriterion(
            ncrops=2,
            memory_sizes=[16, 32, 64, 128, 256],
            partition_sizes=[4, 8, 16, 32, 64],
            mode="routed",
            routed_topk=[8, 8, 4, 2],
        )
        s_logits = [torch.randn(4, k, requires_grad=True) for k in [16, 32, 64, 128, 256]]
        t_logits = [torch.randn(4, k) for k in [16, 32, 64, 128, 256]]
        loss, per_scale = crit(s_logits, t_logits, [4, 8, 16, 32, 64])
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(len(per_scale), 5)
        self.assertEqual(per_scale[0].item(), 0.0)

    def test_cyclic_mask_and_batch_sampling(self):
        gen = MaskingGenerator(input_size=(14, 14), use_block_masking=True, use_inverse_block=True, roll=True)
        m = gen(50)
        self.assertEqual(m.shape, (14, 14))
        self.assertEqual(int(m.sum()), 50)

        batch_masks = sample_batch_patch_masks(batch_size=8, mask_generator=gen, mask_prob=0.5, mask_ratio_min=0.1, mask_ratio_max=0.5)
        self.assertEqual(tuple(batch_masks.shape), (8, 14, 14))
        self.assertEqual(batch_masks.dtype, torch.bool)
        masked_imgs = (batch_masks.flatten(1).sum(dim=1) > 0).sum().item()
        self.assertEqual(masked_imgs, 4)

    def test_patch_memory_configs_and_enqueue_selection(self):
        mems, parts = resolve_patch_memory_configs(
            [64, 128, 256, 384],
            [1024, 2048, 4096, 8192],
            [256, 512, 1024, 2048],
            enqueue_global_batch=1024,
        )
        self.assertEqual(mems, [1024, 2048, 4096, 8192])
        self.assertEqual(parts, [256, 512, 1024, 2048])

        with self.assertRaises(ValueError):
            resolve_patch_memory_configs([64, 128], [1500, 2048], [256, 512], enqueue_global_batch=1024)

        # attn_salient must strictly pick from top-attended patches
        cls_attn = torch.full((4, 16), 1e-4)
        cls_attn[:, [3, 7, 11, 15]] = 10.0  # top 25% = 4 patches
        chosen = select_patch_indices_for_enqueue(
            batch_size=4,
            num_patches=16,
            patches_per_image=2,
            mode="attn_salient",
            cls_attn=cls_attn,
            salient_top_frac=0.25,
        )
        self.assertEqual(tuple(chosen.shape), (4, 2))
        for row in chosen.tolist():
            self.assertEqual(len(set(row)), 2)
            self.assertTrue(set(row).issubset({3, 7, 11, 15}))

    def test_patch_memory_equal_lifespan_enqueue(self):
        from patch_memory import resolve_patch_enqueue_sizes

        scales = [64, 128, 256, 384]
        mems = [4096, 8192, 16384, 32768]
        parts = [1024, 2048, 4096, 8192]

        # Default 64-step lifespan on 4 GPUs (global_bs=1024) -> [64, 128, 256, 512]
        enq_g, enq_l = resolve_patch_enqueue_sizes(
            scales, mems, enqueue_global_batch=1024, world_size=4, target_lifespan=64, cross_mode="none"
        )
        self.assertEqual(enq_g, [64, 128, 256, 512])
        self.assertEqual(enq_l, [16, 32, 64, 128])
        self.assertEqual([k // e for k, e in zip(mems, enq_g)], [64, 64, 64, 64])

        resolved_mems, resolved_parts = resolve_patch_memory_configs(
            scales, mems, parts, enqueue_global_batch=1024, patch_enqueue_sizes=enq_g
        )
        self.assertEqual(resolved_mems, mems)
        self.assertEqual(resolved_parts, parts)

        # Routed mode with omitted patch_enqueue_sizes falls back to uniform lockstep enqueue
        r_g, r_l = resolve_patch_enqueue_sizes(
            scales, mems, enqueue_global_batch=1024, world_size=4, target_lifespan=64, cross_mode="routed"
        )
        self.assertEqual(r_g, [1024, 1024, 1024, 1024])
        self.assertEqual(r_l, [256, 256, 256, 256])

        # Routed mode rejects unequal explicit enqueue sizes
        with self.assertRaises(ValueError):
            resolve_patch_enqueue_sizes(
                scales, mems, enqueue_global_batch=1024, world_size=4, patch_enqueue_sizes=[64, 128, 256, 512], cross_mode="routed"
            )

        # Rejects non-divisible world_size or enq > enqueue_global_batch
        with self.assertRaises(ValueError):
            resolve_patch_enqueue_sizes(
                scales, mems, enqueue_global_batch=1024, world_size=4, patch_enqueue_sizes=[65, 128, 256, 512]
            )
        with self.assertRaises(ValueError):
            resolve_patch_enqueue_sizes(
                scales, mems, enqueue_global_batch=256, world_size=4, patch_enqueue_sizes=[64, 128, 256, 512]
            )

        # All 4 banks wrap around simultaneously at step 64
        banks = build_patch_memory_banks(mems, out_dim=16)
        for step in range(64):
            for bank, e in zip(banks, enq_g):
                bank.update_queue(torch.nn.functional.normalize(torch.randn(e, 16), dim=-1))
            if step < 63:
                for bank in banks:
                    self.assertNotEqual(int(bank.queue_ptr.item()), 0)
        for bank in banks:
            self.assertEqual(int(bank.queue_ptr.item()), 0)

    def test_cls_memory_lifespan_matched_enqueue(self):
        from memory_bank import resolve_cls_enqueue_sizes

        scales = [64, 128, 256, 384]
        # Uniform 32k banks + 64-step lifespan -> 512 global / 128 per GPU on 4 GPUs
        enq_g, enq_l = resolve_cls_enqueue_sizes(
            scales, [32768] * 4, micro_global_batch_size=1024, world_size=4, target_lifespan=64, cross_mode="routed"
        )
        self.assertEqual(enq_g, [512, 512, 512, 512])
        self.assertEqual(enq_l, [128, 128, 128, 128])

        # Uniform 65k banks + 64-step lifespan -> full 1024 single-view batch
        enq_65g, enq_65l = resolve_cls_enqueue_sizes(
            scales, [65536] * 4, micro_global_batch_size=1024, world_size=4, target_lifespan=64, cross_mode="routed"
        )
        self.assertEqual(enq_65g, [1024, 1024, 1024, 1024])
        self.assertEqual(enq_65l, [256, 256, 256, 256])

        # Routed mode rejects unequal [CLS] enqueue sizes (tapered K + fixed lifespan)
        with self.assertRaises(ValueError):
            resolve_cls_enqueue_sizes(
                scales, [8192, 16384, 32768, 65536], micro_global_batch_size=1024, world_size=4, target_lifespan=64, cross_mode="routed"
            )

        # Single-view subsampled enqueue advances pointer by enqueue_local_size and wraps at step 64
        bank = MemoryBank(ncrops=2, K=64 * 16, out_dim=8)
        for step in range(64):
            two_views = torch.nn.functional.normalize(torch.randn(64, 8), dim=-1)  # 32 per view
            bank.diffuse_and_forward(two_views, alpha=0.0, update=True, enqueue_local_size=16)
            if step < 63:
                self.assertEqual(int(bank.queue_ptr.item()), (step + 1) * 16)
        self.assertEqual(int(bank.queue_ptr.item()), 0)

    def test_patch_memory_criterion_within_and_routed_gradients(self):
        torch.manual_seed(0)
        crit = PatchMemoryCriterion(
            memory_sizes=[8, 16],
            partition_sizes=[4, 8],
            cross_mode="routed",
            routed_topk=[3],
        )
        ptrs_before = [4, 12]
        # Construct deterministic top-3 coarse teacher patch neighbors
        t0 = torch.full((2, 8), -10.0)
        t0[0, [0, 1, 2]] = 5.0
        t0[1, [5, 6, 7]] = 5.0
        s0 = torch.randn(2, 8, requires_grad=True)
        s1 = torch.randn(2, 16, requires_grad=True)
        t1 = torch.randn(2, 16)

        within, within_per, routed, routed_per = crit([s0, s1], [t0, t1], ptrs_before)
        self.assertTrue(torch.isfinite(within).item())
        self.assertTrue(torch.isfinite(routed).item())
        self.assertEqual(routed_per[0].item(), 0.0)

        # Verify routed loss gradients touch ONLY the exact mapped coarse-to-fine slots on s1
        routed.backward()
        self.assertIsNone(s0.grad)
        expected_r0 = set(map_slots_between_banks(torch.tensor([0, 1, 2]), 4, 8, 12, 16).tolist())
        expected_r1 = set(map_slots_between_banks(torch.tensor([5, 6, 7]), 4, 8, 12, 16).tolist())
        nz0 = set(torch.nonzero(s1.grad[0].abs() > 0).squeeze(-1).tolist())
        nz1 = set(torch.nonzero(s1.grad[1].abs() > 0).squeeze(-1).tolist())
        self.assertEqual(nz0, expected_r0)
        self.assertEqual(nz1, expected_r1)

    def test_end_to_end_patch_memory_multicrop_step(self):
        torch.manual_seed(0)
        scales = [64, 128, 256, 384]
        student_bb = models.vit_small(patch_size=16, masked_im_modeling=True)
        teacher_bb = models.vit_small(patch_size=16, masked_im_modeling=True)
        s_head = MatryoshkaProjectionHead(scales=scales, bottleneck_dim=32, hidden_dim=64)
        t_head = MatryoshkaProjectionHead(scales=scales, bottleneck_dim=32, hidden_dim=64)
        student = utils.MultiCropWrapper(student_bb, s_head)
        teacher = utils.MultiCropWrapper(teacher_bb, t_head)
        teacher.load_state_dict(student.state_dict())

        # 2 global (224x224) + 1 local (96x96) for batch_size=2
        images = [torch.randn(2, 3, 224, 224), torch.randn(2, 3, 224, 224), torch.randn(2, 3, 96, 96)]
        gen = MaskingGenerator(input_size=(14, 14), use_block_masking=True, use_inverse_block=True, roll=True)
        patch_masks = sample_batch_patch_masks(4, gen, mask_prob=0.5, mask_ratio_min=0.1, mask_ratio_max=0.3)
        flat_mask = patch_masks.flatten(1)

        s_cls, s_p_masked, _ = student(images, masks=patch_masks, patch_mask=flat_mask)
        with torch.no_grad():
            t_cls, t_p_masked, t_p_enq = teacher(
                images[:2], patch_mask=flat_mask, enqueue_mode="attn_salient", patches_per_image=1
            )

        n_masked = int(flat_mask.sum().item())
        self.assertEqual(len(s_cls), 4)
        self.assertEqual(s_p_masked[0].shape, (n_masked, 32))
        self.assertEqual(t_p_enq[0].shape, (2, 32))

        p_banks = build_patch_memory_banks([8, 16, 32, 64], out_dim=32)
        p_crit = PatchMemoryCriterion([8, 16, 32, 64], [4, 8, 16, 32], cross_mode="routed", routed_topk=[4, 4, 4])
        ptrs = [int(b.queue_ptr.item()) for b in p_banks]
        s_logits = [p_banks[i](s_p_masked[i], update=False) / 0.1 for i in range(4)]
        t_logits = [p_banks[i](t_p_masked[i], update=False) / 0.07 for i in range(4)]
        for i in range(4):
            p_banks[i].update_queue(t_p_enq[i].detach())
            self.assertEqual(int(p_banks[i].queue_ptr.item()), 2)

        within, _, routed, _ = p_crit(s_logits, t_logits, ptrs)
        total = within + 0.5 * routed + sum(c.mean() for c in s_cls) * 0.01
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        self.assertIsNotNone(student.backbone.masked_embed.grad)
        self.assertGreater(student.backbone.masked_embed.grad.abs().sum().item(), 0.0)

    def test_davis_label_propagation_and_jaccard(self):
        # Identical patch Representations across frames must propagate segmentation perfectly
        h, w, dim = 4, 4, 16
        torch.manual_seed(0)
        reps = nn.functional.normalize(torch.randn(h * w, dim), dim=-1)
        seg = torch.zeros(1, 2, h, w)
        seg[0, 0] = 1.0
        seg[0, 0, 1:3, 1:3] = 0.0
        seg[0, 1, 1:3, 1:3] = 1.0

        nb = restrict_neighborhood(h, w, size_mask_neighborhood=1, device=torch.device("cpu"))
        self.assertEqual(tuple(nb.shape), (1, h * w, h * w))
        prop = label_propagation_from_reps(
            reps, [reps.T], [seg], h=h, w=w, topk=1, temperature=0.1, mask_neighborhood=nb
        )
        self.assertTrue(torch.equal(prop.argmax(dim=1), seg.argmax(dim=1)))

        gt = [np.zeros((8, 8), dtype=np.uint8) for _ in range(4)]
        for g in gt:
            g[2:6, 2:6] = 1
        scores = compute_video_mean_jaccard(gt, gt, num_objects=1)
        self.assertEqual(len(scores), 1)
        self.assertAlmostEqual(scores[0], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
