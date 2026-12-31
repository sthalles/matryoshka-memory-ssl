"""Matryoshka Memory-Augmented SSL Meta-Architecture on DINOv3 + FSDP2.

Combines:
- DINOv3 ViT backbone (RoPE 2D, LayerScale, optional register/storage tokens, FSDP2 bf16)
- Independent per-Scale Matryoshka projection heads (zero trainable prototype matrices)
- Per-Scale circular FIFO Memory Banks for global `[CLS]` Representations with
  Within-Memory stochastic Memory Blocks + Coarse-to-Fine Memory Routing
- Compact per-Scale circular FIFO Patch Memory Banks (`K_patch <= 8192`) for masked
  global-crop patches (CyclicMask) with Within-Memory Blocks + optional Patch Routing
- Optional DINOv3 KoLeo regularizer on pre-head student global `[CLS]` Representations
"""

import gc
import logging
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor, nn

import dinov3_mrl.distributed as distributed
from dinov3_mrl.data import DataAugmentationDINO
from dinov3_mrl.fsdp.ac_compile_parallelize import ac_compile_parallelize
from dinov3_mrl.layers import (
    MatryoshkaProjectionHead,
    MultiScaleGlobalMemory,
    MultiScalePatchMemory,
    select_random_patch_indices,
)
from dinov3_mrl.loss import KoLeoLoss, KoLeoLossDistributed
from dinov3_mrl.models import build_model_from_cfg
from dinov3_mrl.train.cosine_lr_scheduler import linear_warmup_cosine_decay
from dinov3_mrl.train.param_groups import fuse_params_groups, get_params_groups_with_decay_fsdp
from dinov3_mrl.utils import count_parameters

logger = logging.getLogger("dinov3_mrl")


@dataclass
class TeacherOutputs:
    cls_embs: list[Tensor]
    n_teacher_crops: int
    masked_patch_embs: list[Tensor] | None = None
    enq_patch_embs: list[Tensor] | None = None


@dataclass
class StudentOutputs:
    cls_pre_head_global: Tensor
    cls_embs: list[Tensor]
    n_student_crops: int
    masked_patch_embs: list[Tensor] | None = None


class MatryoshkaMetaArch(nn.Module):
    """DINOv3 FSDP2 meta-architecture for Matryoshka FIFO Memory SSL."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.crops.local_crops_number >= 0
        assert cfg.compute_precision.sharding_strategy in ("SHARD_GRAD_OP", "FULL_SHARD")

        self.cfg = cfg

        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info(
            "Backbone architecture: %s | embed_dim=%d | params=%d",
            cfg.student.arch,
            embed_dim,
            count_parameters(student_backbone),
        )

        self.embed_dim = int(embed_dim)
        mrl_cfg = cfg.matryoshka
        self.scales = [int(s) for s in mrl_cfg.scales]
        if not self.scales or any(s <= 0 or s > self.embed_dim for s in self.scales):
            raise ValueError(f"Invalid matryoshka.scales={self.scales} for embed_dim={self.embed_dim}")

        head_factory = partial(
            MatryoshkaProjectionHead,
            scales=self.scales,
            bottleneck_dim=mrl_cfg.head_bottleneck_dim,
            hidden_dim=mrl_cfg.head_hidden_dim,
            nlayers=mrl_cfg.head_nlayers,
            use_bn=mrl_cfg.head_use_bn,
        )

        student_dict: dict[str, nn.Module] = {
            "backbone": student_backbone,
            "cls_head": head_factory(),
        }
        teacher_dict: dict[str, nn.Module] = {
            "backbone": teacher_backbone,
            "cls_head": head_factory(),
        }

        self.global_memory = MultiScaleGlobalMemory(
            scales=self.scales,
            memory_sizes=mrl_cfg.memory_sizes,
            block_sizes=mrl_cfg.block_sizes,
            out_dim=mrl_cfg.head_bottleneck_dim,
            student_temp=mrl_cfg.student_temp,
            cross_memory_mode=mrl_cfg.cross_memory_mode,
            routed_topk=mrl_cfg.routed_topk,
            ignore_diagonal=cfg.dino.global_ignore_diagonal,
        )

        patch_cfg = cfg.patch_memory
        self.use_patch_memory = float(patch_cfg.loss_weight) > 0.0
        self.patch_loss_weight = float(patch_cfg.loss_weight)
        self.patch_enqueue_per_image = int(patch_cfg.enqueue_per_image)
        if self.use_patch_memory:
            self.separate_patch_head = bool(patch_cfg.separate_head)
            if self.separate_patch_head:
                student_dict["patch_head"] = head_factory()
                teacher_dict["patch_head"] = head_factory()
            self.patch_memory: MultiScalePatchMemory | None = MultiScalePatchMemory(
                scales=self.scales,
                memory_sizes=patch_cfg.memory_sizes,
                block_sizes=patch_cfg.block_sizes,
                out_dim=mrl_cfg.head_bottleneck_dim,
                student_temp=mrl_cfg.student_temp,
                cross_memory_mode=patch_cfg.cross_memory_mode,
                routed_topk=patch_cfg.routed_topk,
            )
        else:
            self.separate_patch_head = False
            self.patch_memory = None

        self.student = nn.ModuleDict(student_dict)
        # Register EMA teacher once as `model_ema` (avoiding duplicate `teacher.*` keys in DCP checkpoints).
        self.model_ema = nn.ModuleDict(teacher_dict)
        self.model_ema.requires_grad_(False)
        self.ema_params_lists = None
        self._pending_cls_enq: list[Tensor] | None = None
        self._pending_patch_enq: list[Tensor] | None = None

        self.koleo_loss_weight = float(cfg.dino.koleo_loss_weight)
        self.koleo_per_scale = bool(getattr(cfg.dino, "koleo_per_scale", True))
        if self.koleo_loss_weight > 0.0:
            if cfg.dino.koleo_loss_distributed:
                self.koleo_loss: nn.Module | None = KoLeoLossDistributed(
                    topk=cfg.dino.koleo_topk,
                    loss_group_size=cfg.dino.koleo_distributed_loss_group_size,
                )
            else:
                self.koleo_loss = KoLeoLoss()
        else:
            self.koleo_loss = None

        self.n_local_crops = int(cfg.crops.local_crops_number)
        self.dino_loss_weight = float(cfg.dino.loss_weight)

        iter_per_epoch = int(cfg.train.OFFICIAL_EPOCH_LENGTH)
        total_iterations = max(1, iter_per_epoch * int(cfg.optim.epochs))

        cross_w = float(mrl_cfg.cross_memory_weight) if mrl_cfg.cross_memory_mode != "none" else 0.0
        self.cross_weight_schedule = linear_warmup_cosine_decay(
            start=0.0,
            peak=cross_w,
            end=cross_w,
            warmup_iterations=iter_per_epoch * int(mrl_cfg.cross_memory_warmup_epochs) if cross_w > 0 else 0,
            total_iterations=total_iterations,
        )

        patch_cross_w = (
            float(patch_cfg.cross_memory_weight)
            if (self.use_patch_memory and patch_cfg.cross_memory_mode != "none")
            else 0.0
        )
        self.patch_cross_weight_schedule = linear_warmup_cosine_decay(
            start=0.0,
            peak=patch_cross_w,
            end=patch_cross_w,
            warmup_iterations=iter_per_epoch * int(patch_cfg.cross_memory_warmup_epochs) if patch_cross_w > 0 else 0,
            total_iterations=total_iterations,
        )

        logger.info(
            "MatryoshkaMetaArch ready | scales=%s | cls_mem=%s | cls_blocks=%s | cls_routing=%s (topk=%s, w=%.2f) | "
            "patch_mem=%s (w=%.2f, sep_head=%s, routing=%s, topk=%s) | koleo_w=%.3f",
            self.scales,
            list(mrl_cfg.memory_sizes),
            list(mrl_cfg.block_sizes),
            mrl_cfg.cross_memory_mode,
            list(mrl_cfg.routed_topk),
            cross_w,
            list(patch_cfg.memory_sizes) if self.use_patch_memory else "OFF",
            self.patch_loss_weight,
            self.separate_patch_head,
            patch_cfg.cross_memory_mode if self.use_patch_memory else "OFF",
            list(patch_cfg.routed_topk) if self.use_patch_memory else [],
            self.koleo_loss_weight,
        )

    @property
    def teacher(self) -> nn.ModuleDict:
        return self.model_ema

    def _get_patch_head(self, branch: nn.ModuleDict) -> nn.Module:
        return branch["patch_head"] if self.separate_patch_head else branch["cls_head"]

    def init_weights(self) -> None:
        self.student["backbone"].init_weights()
        self.student["cls_head"].init_weights()
        if self.use_patch_memory and self.separate_patch_head:
            self.student["patch_head"].init_weights()

        self.global_memory.init_weights()
        if self.patch_memory is not None:
            self.patch_memory.init_weights()

        self.model_ema.load_state_dict(self.student.state_dict())

    def forward_backward(
        self,
        data: dict[str, Tensor | None],
        *,
        teacher_temp: float,
        iteration: int = 0,
    ) -> tuple[Tensor, dict[str, float | Tensor]]:
        n_global_crops = 2
        n_local_crops = self.n_local_crops
        global_crops = data["collated_global_crops"].cuda(non_blocking=True)
        B = global_crops.shape[0] // n_global_crops

        raw_local = data["collated_local_crops"]
        local_crops = raw_local.cuda(non_blocking=True) if (n_local_crops > 0 and raw_local is not None) else None
        masks = data["collated_masks"].cuda(non_blocking=True) if self.use_patch_memory else None
        mask_indices_list = data["mask_indices_list"].cuda(non_blocking=True) if self.use_patch_memory else None

        teacher_out = self.get_teacher_output(
            global_crops.unflatten(0, (n_global_crops, B)),
            mask_indices_list=mask_indices_list,
        )
        student_out = self.get_student_output(
            global_crops=global_crops.unflatten(0, (n_global_crops, B)),
            local_crops=local_crops.unflatten(0, (n_local_crops, B)) if local_crops is not None else None,
            masks=masks,
            mask_indices_list=mask_indices_list,
        )

        total_loss, loss_dict = self.compute_losses(
            teacher_out=teacher_out,
            student_out=student_out,
            teacher_temp=teacher_temp,
            iteration=iteration,
        )
        self.backprop_loss(total_loss)

        metrics_dict: dict[str, float | Tensor] = {
            "local_batch_size": float(B),
            "global_batch_size": float(data["global_batch_size"]),
        }
        return total_loss, metrics_dict | loss_dict

    @torch.no_grad()
    def get_teacher_output(
        self,
        global_crops: Tensor,
        *,
        mask_indices_list: Tensor | None,
    ) -> TeacherOutputs:
        n_crops, B, _c, _h, _w = global_crops.shape
        backbone_out = self.teacher["backbone"](global_crops.flatten(0, 1), is_training=True)
        cls_tokens = backbone_out["x_norm_clstoken"]

        masked_patch_embs = None
        enq_patch_embs = None
        if self.use_patch_memory:
            assert mask_indices_list is not None
            patch_tokens = backbone_out["x_norm_patchtokens"]
            masked_patches = torch.index_select(patch_tokens.flatten(0, 1), dim=0, index=mask_indices_list)

            # Lockstep per-image patch curation from Teacher global view 1 (matches [CLS] view-1 enqueue)
            view1_patches = patch_tokens.unflatten(0, (n_crops, B))[1]
            enq_idx = select_random_patch_indices(
                batch_size=B,
                num_patches=view1_patches.shape[1],
                patches_per_image=self.patch_enqueue_per_image,
                device=view1_patches.device,
            )
            enq_patches = torch.gather(
                view1_patches,
                dim=1,
                index=enq_idx.unsqueeze(-1).expand(-1, -1, view1_patches.shape[-1]),
            ).flatten(0, 1)

            if self.separate_patch_head:
                cls_embs = self.teacher["cls_head"](cls_tokens)
                n_m, n_e = masked_patches.shape[0], enq_patches.shape[0]
                both = self.teacher["patch_head"](torch.cat([masked_patches, enq_patches], dim=0))
                masked_patch_embs = [t[:n_m] for t in both]
                enq_patch_embs = [t[n_m : n_m + n_e] for t in both]
            else:
                # Single FSDP2 call on shared cls_head (avoids 3x reshard/AllGather per step)
                n_c, n_m, n_e = cls_tokens.shape[0], masked_patches.shape[0], enq_patches.shape[0]
                all_embs = self.teacher["cls_head"](torch.cat([cls_tokens, masked_patches, enq_patches], dim=0))
                cls_embs = [t[:n_c] for t in all_embs]
                masked_patch_embs = [t[n_c : n_c + n_m] for t in all_embs]
                enq_patch_embs = [t[n_c + n_m : n_c + n_m + n_e] for t in all_embs]
        else:
            cls_embs = self.teacher["cls_head"](cls_tokens)

        return TeacherOutputs(
            cls_embs=cls_embs,
            n_teacher_crops=n_crops,
            masked_patch_embs=masked_patch_embs,
            enq_patch_embs=enq_patch_embs,
        )

    def get_student_output(
        self,
        *,
        global_crops: Tensor,
        local_crops: Tensor | None,
        masks: Tensor | None,
        mask_indices_list: Tensor | None,
    ) -> StudentOutputs:
        n_global, B, _c, _h, _w = global_crops.shape
        g_flat = global_crops.flatten(0, 1)

        if local_crops is not None:
            n_local = local_crops.shape[0]
            global_out, local_out = self.student["backbone"](
                [g_flat, local_crops.flatten(0, 1)],
                masks=[masks, None],
                is_training=True,
            )
            g_cls = global_out["x_norm_clstoken"]
            l_cls = local_out["x_norm_clstoken"]
            all_cls = torch.cat([g_cls, l_cls], dim=0)
            n_student_crops = n_global + n_local
        else:
            global_out = self.student["backbone"](g_flat, masks=masks, is_training=True)
            g_cls = global_out["x_norm_clstoken"]
            all_cls = g_cls
            n_student_crops = n_global

        masked_patch_embs = None
        if self.use_patch_memory:
            assert mask_indices_list is not None
            g_patch = global_out["x_norm_patchtokens"]
            masked_patches = torch.index_select(g_patch.flatten(0, 1), dim=0, index=mask_indices_list)
            if self.separate_patch_head:
                cls_embs = self.student["cls_head"](all_cls)
                masked_patch_embs = self.student["patch_head"](masked_patches)
            else:
                # Single FSDP2 call on shared cls_head (safe for FSDP2 hooks & single AllGather)
                n_c = all_cls.shape[0]
                all_embs = self.student["cls_head"](torch.cat([all_cls, masked_patches], dim=0))
                cls_embs = [t[:n_c] for t in all_embs]
                masked_patch_embs = [t[n_c:] for t in all_embs]
        else:
            cls_embs = self.student["cls_head"](all_cls)

        return StudentOutputs(
            cls_pre_head_global=g_cls.unflatten(0, (n_global, B)),
            cls_embs=cls_embs,
            n_student_crops=n_student_crops,
            masked_patch_embs=masked_patch_embs,
        )

    def compute_losses(
        self,
        *,
        teacher_out: TeacherOutputs,
        student_out: StudentOutputs,
        teacher_temp: float,
        iteration: int,
        update_memory: bool = False,
    ) -> tuple[Tensor, dict[str, float | Tensor]]:
        loss_dict: dict[str, float | Tensor] = {}

        within_loss, within_per_scale, cross_loss, _cross_per_scale = self.global_memory(
            student_out.cls_embs,
            teacher_out.cls_embs,
            n_student_crops=student_out.n_student_crops,
            n_teacher_crops=teacher_out.n_teacher_crops,
            teacher_temp=teacher_temp,
            update_memory=update_memory,
        )
        if not update_memory:
            self._pending_cls_enq = [
                t_emb.detach().chunk(teacher_out.n_teacher_crops)[1] for t_emb in teacher_out.cls_embs
            ]

        idx = min(int(iteration), len(self.cross_weight_schedule) - 1)
        cross_weight = float(self.cross_weight_schedule[idx])

        loss_dict["cls_within_loss"] = within_loss
        loss_dict["cls_cross_loss"] = cross_loss
        loss_dict["cls_cross_weight"] = cross_weight
        for s, w_s in zip(self.scales, within_per_scale):
            loss_dict[f"cls_within_s{s}"] = w_s.detach()

        total_loss = self.dino_loss_weight * (within_loss + cross_weight * cross_loss)

        if self.koleo_loss is not None and self.koleo_loss_weight > 0.0:
            g_pre = student_out.cls_pre_head_global
            n_g = float(g_pre.shape[0])
            if self.koleo_per_scale:
                koleo_vals = []
                for s in self.scales:
                    k_s = sum(self.koleo_loss(x[:, :s].float()) for x in g_pre) / n_g
                    loss_dict[f"koleo_s{s}"] = k_s.detach()
                    koleo_vals.append(k_s)
                koleo_val = sum(koleo_vals) / float(len(self.scales))
            else:
                koleo_val = sum(self.koleo_loss(x.float()) for x in g_pre) / n_g
            loss_dict["koleo_loss"] = koleo_val
            total_loss = total_loss + self.koleo_loss_weight * n_g * koleo_val

        if self.use_patch_memory and self.patch_memory is not None:
            assert student_out.masked_patch_embs is not None
            assert teacher_out.masked_patch_embs is not None and teacher_out.enq_patch_embs is not None
            p_within, p_within_per_scale, p_routed, _p_routed_per_scale = self.patch_memory(
                student_out.masked_patch_embs,
                teacher_out.masked_patch_embs,
                teacher_out.enq_patch_embs,
                teacher_temp=teacher_temp,
                update_memory=update_memory,
            )
            if not update_memory:
                self._pending_patch_enq = [t_enq.detach() for t_enq in teacher_out.enq_patch_embs]
            p_idx = min(int(iteration), len(self.patch_cross_weight_schedule) - 1)
            patch_cross_weight = float(self.patch_cross_weight_schedule[p_idx])

            loss_dict["patch_within_loss"] = p_within
            loss_dict["patch_routed_loss"] = p_routed
            loss_dict["patch_cross_weight"] = patch_cross_weight
            for s, pw_s in zip(self.scales, p_within_per_scale):
                loss_dict[f"patch_within_s{s}"] = pw_s.detach()

            total_loss = total_loss + self.patch_loss_weight * (p_within + patch_cross_weight * p_routed)

        return total_loss, loss_dict

    @torch.no_grad()
    def commit_memory_updates(self) -> None:
        """Enqueue buffered Teacher Embeddings after finite-loss verification (prevents NaN bank poisoning)."""
        if self._pending_cls_enq is not None:
            for bank, keys in zip(self.global_memory.banks, self._pending_cls_enq):
                bank.update_queue(keys)
            self._pending_cls_enq = None
        if self._pending_patch_enq is not None and self.patch_memory is not None:
            for bank, keys in zip(self.patch_memory.banks, self._pending_patch_enq):
                bank.update_queue(keys)
            self._pending_patch_enq = None

    def discard_memory_updates(self) -> None:
        """Discard buffered Teacher Embeddings on a skipped non-finite step."""
        self._pending_cls_enq = None
        self._pending_patch_enq = None

    @torch.no_grad()
    def log_memory_health(self, iteration: int) -> None:
        if not distributed.is_main_process():
            return
        cls_ranks = " / ".join(f"{b.effective_rank():.1f}" for b in self.global_memory.banks)
        if self.patch_memory is not None:
            patch_ranks = " / ".join(f"{b.effective_rank():.1f}" for b in self.patch_memory.banks)
            logger.info("[Iter %d] Bank Eff. Rank (/256) | CLS: [%s] | Patch: [%s]", iteration, cls_ranks, patch_ranks)
        else:
            logger.info("[Iter %d] Bank Eff. Rank (/256) | CLS: [%s]", iteration, cls_ranks)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, inputs):
        raise NotImplementedError("Use forward_backward() during training.")

    def backprop_loss(self, loss: Tensor) -> None:
        loss.backward()

    def update_ema(self, m: float) -> None:
        if self.ema_params_lists is None:
            student_param_list = []
            teacher_param_list = []
            for k in self.student.keys():
                for ms, mt in zip(self.student[k].parameters(), self.model_ema[k].parameters()):
                    student_param_list.append(ms)
                    teacher_param_list.append(mt)
            self.ema_params_lists = (student_param_list, teacher_param_list)
        else:
            student_param_list, teacher_param_list = self.ema_params_lists
        with torch.no_grad():
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1.0 - m)

    def build_data_augmentation_dino(self, cfg):
        return DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
            horizontal_flips=cfg.crops.horizontal_flips,
            mean=cfg.crops.rgb_mean,
            std=cfg.crops.rgb_std,
        )

    def get_maybe_fused_params_for_submodel(self, m: nn.Module):
        params_groups = get_params_groups_with_decay_fsdp(
            model=m,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
        )
        if self.cfg.optim.multi_tensor_optim:
            fused_params_groups = fuse_params_groups(params_groups)
            for g in fused_params_groups:
                g["foreach"] = True
                g["fused"] = True
            return fused_params_groups
        return params_groups

    def get_params_groups(self):
        all_params_groups = []
        for name, m in self.student.items():
            logger.info("Getting parameter groups for %s", name)
            all_params_groups += self.get_maybe_fused_params_for_submodel(m)
        return all_params_groups

    def prepare_for_distributed_training(self) -> None:
        process_subgroup = distributed.get_process_subgroup()
        ac_compile_parallelize(
            trained_model=self.student,
            inference_only_models=[self.model_ema],
            cfg=self.cfg,
            trained_model_process_group=process_subgroup,
            inference_only_models_process_groups=[process_subgroup],
        )
