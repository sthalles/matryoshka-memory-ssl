"""Unit tests for the DINOv3 + FSDP2 Matryoshka FIFO Memory SSL port (`dinov3_mrl`)."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf
from PIL import Image

from dinov3_mrl.data.collate import collate_data_and_cast
from dinov3_mrl.data.datasets.image_folder import ImageFolderSplit
from dinov3_mrl.data.masking import MaskingGenerator
from dinov3_mrl.data.transforms import GaussianBlur
from dinov3_mrl.eval.knn import knn_classifier_single_scale
from dinov3_mrl.layers.fifo_memory import (
    FIFOMemoryBank,
    MultiScaleGlobalMemory,
    MultiScalePatchMemory,
    map_slots_between_banks,
)
from dinov3_mrl.layers.matryoshka_head import MatryoshkaProjectionHead
from dinov3_mrl.train.matryoshka_meta_arch import MatryoshkaMetaArch
from dinov3_mrl.train.param_groups import get_params_groups_with_decay_fsdp


class TestDinov3Matryoshka(unittest.TestCase):
    def test_matryoshka_head_init_clears_nans_and_normalizes(self):
        scales = [16, 32, 64]
        head = MatryoshkaProjectionHead(scales=scales, bottleneck_dim=32, hidden_dim=64, nlayers=3)
        head._apply(lambda t: torch.full_like(t, math.nan))
        head.init_weights()
        for name, p in head.named_parameters():
            self.assertFalse(torch.isnan(p).any(), f"NaN left in {name}")

        x = torch.randn(8, 64, requires_grad=True)
        outs = head(x)
        self.assertEqual(len(outs), len(scales))
        for out in outs:
            self.assertEqual(out.shape, (8, 32))
            norms = out.norm(dim=-1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))
        sum(o.sum() for o in outs).backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_fifo_bank_wraparound_and_cross_scale_slot_mapping(self):
        bank_small = FIFOMemoryBank(K=12, out_dim=8)
        bank_large = FIFOMemoryBank(K=24, out_dim=8)
        bank_small._apply(lambda t: torch.full_like(t, math.nan))
        bank_large._apply(lambda t: torch.full_like(t, math.nan))
        bank_small.init_weights()
        bank_large.init_weights()

        self.assertEqual(bank_small.ptr, 0)
        self.assertEqual(bank_large.ptr, 0)

        for _ in range(5):
            keys = torch.randn(5, 8)
            bank_small.update_queue(keys)
            bank_large.update_queue(keys)

        all_small_slots = torch.arange(bank_small.K)
        mapped = map_slots_between_banks(
            all_small_slots, bank_small.ptr, bank_small.K, bank_large.ptr, bank_large.K
        )
        self.assertTrue(
            torch.allclose(bank_small.queue[:, all_small_slots], bank_large.queue[:, mapped], atol=1e-6)
        )
        self.assertGreater(bank_large.effective_rank(), 1.0)

    def test_global_memory_within_and_routed_gradients(self):
        mem = MultiScaleGlobalMemory(
            scales=[16, 32, 64],
            memory_sizes=[16, 32, 64],
            block_sizes=[8, 16, 32],
            out_dim=16,
            student_temp=0.1,
            cross_memory_mode="routed",
            routed_topk=[8, 8],
        )
        mem.init_weights()
        B = 4
        n_student = 4
        n_teacher = 2
        s_embs = [torch.nn.functional.normalize(torch.randn(n_student * B, 16), dim=-1).requires_grad_(True) for _ in range(3)]
        t_embs = [torch.nn.functional.normalize(torch.randn(n_teacher * B, 16), dim=-1) for _ in range(3)]

        within, within_s, cross, cross_s = mem(
            s_embs, t_embs, n_student_crops=n_student, n_teacher_crops=n_teacher, teacher_temp=0.04, update_memory=True
        )
        self.assertTrue(torch.isfinite(within))
        self.assertTrue(torch.isfinite(cross))
        self.assertGreater(cross.item(), 0.0)
        self.assertEqual(len(within_s), 3)
        self.assertEqual(len(cross_s), 3)
        (within + 0.75 * cross).backward()
        for emb in s_embs:
            self.assertIsNotNone(emb.grad)
            self.assertTrue(torch.isfinite(emb.grad).all())
            self.assertGreater(emb.grad.abs().sum().item(), 0.0)
        for b in mem.banks:
            self.assertEqual(b.ptr, B)

    def test_patch_memory_within_and_routed(self):
        for mode in ("none", "routed"):
            pmem = MultiScalePatchMemory(
                scales=[16, 32, 64],
                memory_sizes=[16, 16, 32],
                block_sizes=[8, 8, 16],
                out_dim=16,
                cross_memory_mode=mode,
                routed_topk=[8, 8],
            )
            pmem.init_weights()
            s_m = [torch.nn.functional.normalize(torch.randn(10, 16), dim=-1).requires_grad_(True) for _ in range(3)]
            t_m = [torch.nn.functional.normalize(torch.randn(10, 16), dim=-1) for _ in range(3)]
            t_enq = [torch.nn.functional.normalize(torch.randn(4, 16), dim=-1) for _ in range(3)]

            w_loss, _, r_loss, _ = pmem(s_m, t_m, t_enq, teacher_temp=0.04, update_memory=True)
            self.assertTrue(torch.isfinite(w_loss))
            if mode == "routed":
                self.assertGreater(r_loss.item(), 0.0)
            else:
                self.assertEqual(r_loss.item(), 0.0)
            (w_loss + 0.5 * r_loss).backward()
            for emb in s_m:
                self.assertIsNotNone(emb.grad)
                self.assertGreater(emb.grad.abs().sum().item(), 0.0)
            for b in pmem.banks:
                self.assertEqual(b.ptr, 4)

    def test_cyclic_mask_and_collate_zero_local_crops(self):
        mg = MaskingGenerator(input_size=(4, 4), use_inverse_block=True, roll=True)
        m = mg(6)
        self.assertEqual(m.shape, (4, 4))
        self.assertEqual(int(m.sum()), 6)

        # Collate with 0 local crops must not crash and must guarantee >=1 masked token
        samples = [({"global_crops": [torch.randn(3, 64, 64), torch.randn(3, 64, 64)], "local_crops": []}, 0) for _ in range(2)]
        batch = collate_data_and_cast(
            samples,
            mask_ratio_tuple=(0.1, 0.5),
            mask_probability=0.5,
            dtype=torch.float32,
            n_tokens=16,
            mask_generator=mg,
        )
        self.assertIsNone(batch["collated_local_crops"])
        self.assertGreater(batch["mask_indices_list"].numel(), 0)

    def test_meta_arch_meta_nan_init_and_forward_backward_cpu(self):
        cfg = OmegaConf.create(
            {
                "MODEL": {"META_ARCHITECTURE": "MatryoshkaMetaArch", "DEVICE": "cpu", "DTYPE": "float32"},
                "compute_precision": {"param_dtype": "fp32", "reduce_dtype": "fp32", "sharding_strategy": "SHARD_GRAD_OP"},
                "matryoshka": {
                    "scales": [64, 128, 256, 384],
                    "memory_sizes": [16, 32, 64, 64],
                    "block_sizes": [8, 16, 32, 32],
                    "head_bottleneck_dim": 32,
                    "head_hidden_dim": 64,
                    "head_nlayers": 2,
                    "head_use_bn": False,
                    "student_temp": 0.1,
                    "cross_memory_mode": "routed",
                    "routed_topk": [8, 8, 8],
                    "cross_memory_weight": 0.75,
                    "cross_memory_warmup_epochs": 2,
                },
                "patch_memory": {
                    "loss_weight": 1.0,
                    "separate_head": False,
                    "memory_sizes": [16, 16, 32, 32],
                    "block_sizes": [8, 8, 16, 16],
                    "enqueue_per_image": 1,
                    "cross_memory_mode": "routed",
                    "routed_topk": [8, 8, 8],
                    "cross_memory_weight": 0.5,
                    "cross_memory_warmup_epochs": 2,
                },
                "dino": {
                    "loss_weight": 1.0,
                    "global_ignore_diagonal": True,
                    "koleo_loss_weight": 0.1,
                    "koleo_loss_distributed": False,
                    "koleo_topk": 1,
                    "koleo_distributed_loss_group_size": None,
                },
                "train": {"OFFICIAL_EPOCH_LENGTH": 4},
                "optim": {"epochs": 5, "layerwise_decay": 0.9, "patch_embed_lr_mult": 0.2, "multi_tensor_optim": False},
                "crops": {"global_crops_size": 64, "local_crops_size": 32, "local_crops_number": 2},
                "student": {
                    "arch": "vit_small",
                    "patch_size": 16,
                    "drop_path_rate": 0.0,
                    "layerscale": 1e-5,
                    "ffn_layer": "mlp",
                    "ffn_ratio": 4.0,
                    "qkv_bias": True,
                    "proj_bias": True,
                    "ffn_bias": True,
                    "norm_layer": "layernorm",
                    "n_storage_tokens": 0,
                    "mask_k_bias": False,
                    "untie_cls_and_patch_norms": False,
                    "untie_global_and_local_cls_norm": False,
                    "in_chans": 3,
                    "pos_embed_type": "rope",
                    "pos_embed_rope_base": 100.0,
                    "pos_embed_rope_min_period": None,
                    "pos_embed_rope_max_period": None,
                    "pos_embed_rope_normalize_coords": "separate",
                    "pos_embed_rope_shift_coords": None,
                    "pos_embed_rope_jitter_coords": None,
                    "pos_embed_rope_rescale_coords": None,
                    "pos_embed_rope_dtype": "fp32",
                },
            }
        )
        with torch.device("meta"):
            model = MatryoshkaMetaArch(cfg)
        model._apply(
            lambda t: torch.full_like(t, math.nan if t.dtype.is_floating_point else 123, device="cpu"),
            recurse=True,
        )
        model.init_weights()
        for name, buf in model.named_buffers():
            if buf.dtype.is_floating_point:
                self.assertFalse(torch.isnan(buf).any(), f"NaN in buffer {name}")
        for name, param in model.named_parameters():
            self.assertFalse(torch.isnan(param).any(), f"NaN in param {name}")

        # Verify zero weight decay on cls_token and mask_token
        pgs = get_params_groups_with_decay_fsdp(model.student["backbone"], lr_decay_rate=0.9, patch_embed_lr_mult=0.2)
        wd_by_name = {g["name"]: g["wd_multiplier"] for g in pgs}
        self.assertEqual(wd_by_name["cls_token"], 0.0)
        self.assertEqual(wd_by_name["mask_token"], 0.0)

        # Verify no duplicate teacher.* / model_ema.* keys in state_dict
        sd_keys = set(model.state_dict().keys())
        self.assertTrue(any(k.startswith("model_ema.") for k in sd_keys))
        self.assertFalse(any(k.startswith("teacher.") for k in sd_keys))

        B = 2
        g_crops = torch.randn(2, B, 3, 64, 64)
        l_crops = torch.randn(2, B, 3, 32, 32)
        n_patches = (64 // 16) ** 2
        masks = torch.zeros(2 * B, n_patches, dtype=torch.bool)
        masks[:, :4] = True
        mask_idx = masks.flatten().nonzero().flatten()

        t_out = model.get_teacher_output(g_crops, mask_indices_list=mask_idx)
        s_out = model.get_student_output(global_crops=g_crops, local_crops=l_crops, masks=masks, mask_indices_list=mask_idx)
        loss, loss_dict = model.compute_losses(teacher_out=t_out, student_out=s_out, teacher_temp=0.04, iteration=10)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss_dict["cls_cross_weight"], 0.0)
        self.assertGreater(loss_dict["patch_cross_weight"], 0.0)
        # Per-scale KoLeo defaults to True and logs each Scale prefix
        per_scale_koleo = []
        for s in (64, 128, 256, 384):
            self.assertIn(f"koleo_s{s}", loss_dict)
            self.assertTrue(torch.isfinite(loss_dict[f"koleo_s{s}"]))
            per_scale_koleo.append(loss_dict[f"koleo_s{s}"].item())
        self.assertAlmostEqual(
            loss_dict["koleo_loss"].item(),
            sum(per_scale_koleo) / len(per_scale_koleo),
            places=5,
        )
        # Deferred enqueue: FIFO pointers stay 0 until commit_memory_updates()
        self.assertTrue(all(b.ptr == 0 for b in model.global_memory.banks))
        self.assertTrue(all(b.ptr == 0 for b in model.patch_memory.banks))
        loss.backward()
        model.commit_memory_updates()
        self.assertTrue(all(b.ptr == B for b in model.global_memory.banks))
        self.assertTrue(all(b.ptr == B for b in model.patch_memory.banks))

        for sub_name in ("backbone", "cls_head"):
            grad_sum = sum(p.grad.abs().sum().item() for p in model.student[sub_name].parameters() if p.grad is not None)
            self.assertGreater(grad_sum, 0.0, f"No gradient reached student.{sub_name}")

        model.update_ema(0.99)

    def test_gaussian_blur_probability_not_inverted(self):
        img = torch.zeros(3, 32, 32)
        img[:, 16, 16] = 1.0
        blur_always = GaussianBlur(p=1.0, radius_min=1.5, radius_max=1.5)
        blur_never = GaussianBlur(p=0.0, radius_min=1.5, radius_max=1.5)
        self.assertTrue(torch.equal(blur_never(img), img))
        self.assertFalse(torch.equal(blur_always(img), img))

    def test_image_folder_split_leakage_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls_dir = root / "train" / "n01440764"
            cls_dir.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(cls_dir / "img0.jpg")
            ds = ImageFolderSplit(split=ImageFolderSplit.Split.TRAIN, root=str(root))
            self.assertEqual(len(ds), 1)
            self.assertEqual(int(ds.get_targets()[0]), 0)

            leaked_dir = root / "train" / "val"
            leaked_dir.mkdir(parents=True)
            Image.new("RGB", (16, 16)).save(leaked_dir / "img1.jpg")
            with self.assertRaises(ValueError):
                ImageFolderSplit(split=ImageFolderSplit.Split.TRAIN, root=str(root))

    def test_multiscale_knn_exact_accuracy(self):
        torch.manual_seed(0)
        centers = torch.eye(4, 16)
        train_x = torch.cat([centers[c].unsqueeze(0).repeat(5, 1) + 0.05 * torch.randn(5, 16) for c in range(4)], dim=0)
        train_x = torch.nn.functional.normalize(train_x, dim=-1)
        train_y = torch.tensor([c for c in range(4) for _ in range(5)], dtype=torch.long)
        test_x = torch.nn.functional.normalize(centers + 0.05 * torch.randn(4, 16), dim=-1)
        test_y = torch.arange(4, dtype=torch.long)

        scores = knn_classifier_single_scale(train_x, train_y, test_x, test_y, ks=(1, 3), T=0.07, num_classes=4)
        self.assertEqual(scores[1][0], 100.0)
        self.assertEqual(scores[3][0], 100.0)

    def test_per_scale_koleo_vs_full_dim_koleo(self):
        from dinov3_mrl.train.matryoshka_meta_arch import StudentOutputs, TeacherOutputs

        def _make_cfg(per_scale: bool):
            return OmegaConf.create(
                {
                    "MODEL": {"META_ARCHITECTURE": "MatryoshkaMetaArch", "DEVICE": "cpu", "DTYPE": "float32"},
                    "compute_precision": {"param_dtype": "fp32", "reduce_dtype": "fp32", "sharding_strategy": "SHARD_GRAD_OP"},
                    "matryoshka": {
                        "scales": [64, 128, 256, 384],
                        "memory_sizes": [16, 32, 64, 64],
                        "block_sizes": [8, 16, 32, 32],
                        "head_bottleneck_dim": 32,
                        "head_hidden_dim": 64,
                        "head_nlayers": 2,
                        "head_use_bn": False,
                        "student_temp": 0.1,
                        "cross_memory_mode": "none",
                        "routed_topk": [8, 8, 8],
                        "cross_memory_weight": 0.0,
                        "cross_memory_warmup_epochs": 0,
                    },
                    "patch_memory": {
                        "loss_weight": 0.0,
                        "separate_head": False,
                        "memory_sizes": [16, 16, 32, 32],
                        "block_sizes": [8, 8, 16, 16],
                        "enqueue_per_image": 1,
                        "cross_memory_mode": "none",
                        "routed_topk": [8, 8, 8],
                        "cross_memory_weight": 0.0,
                        "cross_memory_warmup_epochs": 0,
                    },
                    "dino": {
                        "loss_weight": 0.0,
                        "global_ignore_diagonal": True,
                        "koleo_loss_weight": 0.1,
                        "koleo_per_scale": per_scale,
                        "koleo_loss_distributed": False,
                        "koleo_topk": 1,
                        "koleo_distributed_loss_group_size": None,
                    },
                    "train": {"OFFICIAL_EPOCH_LENGTH": 2},
                    "optim": {"epochs": 1, "layerwise_decay": 0.9, "patch_embed_lr_mult": 0.2, "multi_tensor_optim": False},
                    "crops": {"global_crops_size": 64, "local_crops_size": 32, "local_crops_number": 0},
                    "student": {
                        "arch": "vit_small",
                        "patch_size": 16,
                        "drop_path_rate": 0.0,
                        "layerscale": 1e-5,
                        "ffn_layer": "mlp",
                        "ffn_ratio": 4.0,
                        "qkv_bias": True,
                        "proj_bias": True,
                        "ffn_bias": True,
                        "norm_layer": "layernorm",
                        "n_storage_tokens": 0,
                        "mask_k_bias": False,
                        "untie_cls_and_patch_norms": False,
                        "untie_global_and_local_cls_norm": False,
                        "in_chans": 3,
                        "pos_embed_type": "rope",
                        "pos_embed_rope_base": 100.0,
                        "pos_embed_rope_min_period": None,
                        "pos_embed_rope_max_period": None,
                        "pos_embed_rope_normalize_coords": "separate",
                        "pos_embed_rope_shift_coords": None,
                        "pos_embed_rope_jitter_coords": None,
                        "pos_embed_rope_rescale_coords": None,
                        "pos_embed_rope_dtype": "fp32",
                    },
                }
            )

        torch.manual_seed(0)
        base_g = torch.randn(2, 6, 384)
        dummy_embs = [torch.nn.functional.normalize(torch.randn(12, 32), dim=-1) for _ in range(4)]

        for per_scale in (True, False):
            m = MatryoshkaMetaArch(_make_cfg(per_scale))
            m.init_weights()
            g_pre = base_g.clone().detach().requires_grad_(True)
            s_out = StudentOutputs(cls_pre_head_global=g_pre, cls_embs=dummy_embs, n_student_crops=2, masked_patch_embs=None)
            t_out = TeacherOutputs(cls_embs=dummy_embs, n_teacher_crops=2, masked_patch_embs=None, enq_patch_embs=None)
            loss, loss_dict = m.compute_losses(teacher_out=t_out, student_out=s_out, teacher_temp=0.04, iteration=0)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(g_pre.grad)
            self.assertTrue(torch.isfinite(g_pre.grad).all())
            for a, b in ((0, 64), (64, 128), (128, 256), (256, 384)):
                self.assertGreater(g_pre.grad[..., a:b].abs().sum().item(), 0.0)
            if per_scale:
                for s in (64, 128, 256, 384):
                    self.assertIn(f"koleo_s{s}", loss_dict)
            else:
                for s in (64, 128, 256, 384):
                    self.assertNotIn(f"koleo_s{s}", loss_dict)

    def test_schedule_warmup_exceeds_total_and_quix_lustre_retry(self):
        from dinov3_mrl.data.datasets.image_net_quix import ImageNetQuix
        from dinov3_mrl.train.cosine_lr_scheduler import linear_warmup_cosine_decay

        sched = linear_warmup_cosine_decay(start=0.0, peak=0.75, end=0.75, warmup_iterations=40, total_iterations=4)
        self.assertEqual(len(sched), 4)
        self.assertTrue(all(math.isfinite(float(v)) for v in sched))

        # Transient OSError (e.g., Lustre Errno 22) retries and recovers
        class _FlakyQuix:
            def __init__(self):
                self.calls = 0

            def __getitem__(self, idx):
                self.calls += 1
                if self.calls < 3:
                    raise OSError(22, "Invalid argument")
                return ("img", 7)

        ds = object.__new__(ImageNetQuix)
        ds.quix = _FlakyQuix()
        ds.transforms = None
        img, target = ds[0]
        self.assertEqual((img, target), ("img", 7))
        self.assertEqual(ds.quix.calls, 3)


if __name__ == "__main__":
    unittest.main()
