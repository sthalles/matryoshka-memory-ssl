# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .classification import (
    SHOT_SPLIT_SUFFIX,
    AveragingMethod,
    ClassGroupTop1Accuracy,
    ClassificationMetricType,
    MacroAveragedMeanReciprocalRank,
    MeanAveragePrecisionVOC2007,
    accuracy,
    attach_shot_split_metrics,
    build_classification_metric,
    build_shot_class_groups,
    build_shot_split_metrics,
    build_topk_accuracy_metric,
    load_class_groups,
)
