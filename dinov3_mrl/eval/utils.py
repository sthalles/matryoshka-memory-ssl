"""Minimal Representation extraction utilities for DINOv3 multi-Scale evaluation."""

import logging

import torch

import dinov3_mrl.distributed as distributed
from dinov3_mrl.data import DatasetWithEnumeratedTargets, SamplerType, make_data_loader
from dinov3_mrl.logging import MetricLogger

logger = logging.getLogger("dinov3_mrl")


def all_gather_and_flatten(tensor_rank: torch.Tensor) -> torch.Tensor:
    tensor_all_ranks = torch.empty(
        distributed.get_world_size(),
        *tensor_rank.shape,
        dtype=tensor_rank.dtype,
        device=tensor_rank.device,
    )
    tensor_list = list(tensor_all_ranks.unbind(0))
    torch.distributed.all_gather(tensor_list, tensor_rank.contiguous())
    return tensor_all_ranks.flatten(end_dim=1)


def extract_representations(model, dataset, batch_size: int, num_workers: int, gather_on_cpu: bool = True):
    dataset_with_enumerated_targets = DatasetWithEnumeratedTargets(dataset)
    sample_count = len(dataset_with_enumerated_targets)
    data_loader = make_data_loader(
        dataset=dataset_with_enumerated_targets,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler_type=SamplerType.DISTRIBUTED,
        drop_last=False,
        shuffle=False,
    )
    return extract_representations_with_dataloader(model, data_loader, sample_count, gather_on_cpu)


@torch.inference_mode()
def extract_representations_with_dataloader(model, data_loader, sample_count: int, gather_on_cpu: bool = True):
    gather_device = torch.device("cpu") if gather_on_cpu else torch.device("cuda")
    metric_logger = MetricLogger(delimiter="  ")
    reps, all_labels = None, None
    for samples, (index, labels_rank) in metric_logger.log_every(data_loader, 25):
        samples = samples.cuda(non_blocking=True)
        labels_rank = labels_rank.cuda(non_blocking=True)
        index = index.cuda(non_blocking=True)
        reps_rank = model(samples).float()

        if reps is None:
            reps = torch.zeros(sample_count, reps_rank.shape[-1], device=gather_device)
            labels_shape = list(labels_rank.shape)
            labels_shape[0] = sample_count
            all_labels = torch.full(labels_shape, fill_value=-1, device=gather_device)
            logger.info("Storing Representations into tensor of shape %s", tuple(reps.shape))

        index_all = all_gather_and_flatten(index).to(gather_device)
        reps_all = all_gather_and_flatten(reps_rank).to(gather_device)
        labels_all = all_gather_and_flatten(labels_rank).to(gather_device)

        if len(index_all) > 0:
            reps.index_copy_(0, index_all, reps_all)
            all_labels.index_copy_(0, index_all, labels_all)

    return reps, all_labels
