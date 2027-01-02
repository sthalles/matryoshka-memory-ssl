import torch.nn as nn
import torch


def resolve_cls_enqueue_sizes(
    scales,
    memory_sizes,
    micro_global_batch_size,
    world_size=1,
    cls_enqueue_size=None,
    target_lifespan=0,
    cross_mode="none",
):
    """Resolve per-Scale global and per-rank `[CLS]` Memory Bank enqueue counts.

    Default (`cls_enqueue_size=None, target_lifespan=0`) enqueues the full
    single-view batch (`micro_global_batch_size`). When `target_lifespan > 0`,
    computes `enq_s = K_s // target_lifespan` (e.g., 65k->1024, 32k->512, 16k->256
    for 64-step lifespan). Enforces identical per-Scale enqueue counts whenever
    `cross_mode != "none"` to preserve 1-to-1 cross-Scale FIFO lockstep.
    """
    n_scales = len(scales)
    mems = [int(x) for x in memory_sizes]
    if len(mems) == 1:
        mems = mems * n_scales
    if len(mems) != n_scales:
        raise ValueError(
            f"--memory_sizes length ({len(mems)}) must be 1 or match --scales ({n_scales})."
        )
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")

    if cls_enqueue_size is not None:
        enqs = [int(cls_enqueue_size)] * n_scales
    elif target_lifespan and int(target_lifespan) > 0:
        lifespan = int(target_lifespan)
        enqs = []
        for scale, k in zip(scales, mems):
            if k % lifespan != 0:
                raise ValueError(
                    f"Memory Bank size {k} for Scale {scale} must be divisible by "
                    f"--cls_memory_lifespan {lifespan}."
                )
            enqs.append(k // lifespan)
    else:
        enqs = [int(micro_global_batch_size)] * n_scales

    if cross_mode != "none" and len(set(enqs)) > 1:
        raise ValueError(
            f"Cross-Memory mode '{cross_mode}' requires identical per-Scale [CLS] enqueue "
            f"counts for 1-to-1 FIFO lockstep; got {enqs} for memory_sizes={mems}."
        )

    local_enqs = []
    for scale, k, enq in zip(scales, mems, enqs):
        if enq <= 0 or enq > micro_global_batch_size:
            raise ValueError(
                f"[CLS] enqueue size {enq} for Scale {scale} must be in [1, {micro_global_batch_size}]."
            )
        if enq % world_size != 0:
            raise ValueError(
                f"[CLS] enqueue size {enq} for Scale {scale} must be divisible by world_size={world_size}."
            )
        if k <= 0 or k % enq != 0:
            raise ValueError(
                f"Memory Bank size {k} for Scale {scale} must be a positive multiple of "
                f"[CLS] enqueue size {enq}."
            )
        local_enqs.append(enq // world_size)

    return enqs, local_enqs


class MemoryBank(nn.Module):

    def __init__(self, ncrops, K=65536, out_dim=256):
        # create the queue
        super().__init__()
        self.K = K
        self.ncrops = ncrops
        self.register_buffer("queue", torch.randn(out_dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    # utils
    @staticmethod
    @torch.no_grad()
    def concat_all_gather(tensor):
        """
        Performs all_gather operation on the provided tensors.
        *** Warning ***: torch.distributed.all_gather has no gradient.
        """
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return tensor
        tensors_gather = [
            torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

        output = torch.cat(tensors_gather, dim=0)
        return output

    @torch.no_grad()
    def update_queue(self, keys):
        # gather keys before updating queue
        keys = self.concat_all_gather(keys)

        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0, f"{self.K} % {batch_size}"  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.queue[:, ptr : ptr + batch_size] = keys.to(self.queue.dtype).T
        ptr = (ptr + batch_size) % self.K  # move pointer

        self.queue_ptr[0] = ptr

    def get_features(self):
        return self.queue.clone().detach()

    def forward(self, x, update=False, enqueue_local_size=None):
        logits = x @ self.queue.clone().detach().to(x.dtype)
        if update:
            # assume the queue is only updated with the teacher embeddings and there are only two views
            x2 = x.detach().chunk(2)[1]
            if enqueue_local_size is not None and enqueue_local_size < x2.shape[0]:
                x2 = x2[:enqueue_local_size]
            self.update_queue(x2)
        return logits

    @torch.no_grad()
    def diffuse_and_forward(
        self, x, alpha=0.0, topk=8, temp=0.07, update=False, enqueue_local_size=None
    ):
        """Compute teacher logits with optional 1-step Memory-Graph Teacher Diffusion.

        FIFO enqueue always stores the raw undiffused Embedding `x` so repeated
        diffusion never recursively smooths or collapses the Memory Bank.
        """
        queue = self.queue.clone().detach()
        raw_logits = x @ queue.to(x.dtype)
        if alpha > 0.0 and topk > 0:
            k = min(int(topk), self.K)
            top_sim, top_idx = raw_logits.float().topk(k, dim=-1, largest=True, sorted=False)
            weights = torch.softmax(top_sim / temp, dim=-1)  # [N, k]
            neighbors = queue.T[top_idx]  # [N, k, D]
            centroid = torch.sum(weights.unsqueeze(-1) * neighbors, dim=1)
            centroid = nn.functional.normalize(centroid, dim=-1, eps=1e-6)
            diffused = nn.functional.normalize(
                (1.0 - alpha) * x.float() + alpha * centroid, dim=-1, eps=1e-6
            ).to(x.dtype)
            logits = diffused @ queue.to(x.dtype)
        else:
            logits = raw_logits

        if update:
            x2 = x.detach().chunk(2)[1]
            if enqueue_local_size is not None and enqueue_local_size < x2.shape[0]:
                x2 = x2[:enqueue_local_size]
            self.update_queue(x2)
        return logits
