from typing import Optional, Any, Sequence

import torchmetrics
from mmengine import METRICS

from typing_extensions import Literal

from metrics.BaseMetricWrapper import BaseMetricWrapper


@METRICS.register_module()
class Precision(BaseMetricWrapper):
    METRIC_NAME = "precision"

    def __init__(self, task: Literal["binary", "multiclass", "multilabel"],
                 num_classes: Optional[int] = None,
                 average: Optional[Literal["micro", "macro", "weighted", "none"]] = "micro",
                 top_k: Optional[int] = 1,
                 **kwargs: Any):
        super().__init__()
        self.tm_precision = torchmetrics.Precision(task=task,
                                                   num_classes=num_classes,
                                                   average=average,
                                                   top_k=top_k,
                                                   **kwargs)

    @staticmethod
    def metric_name():
        return Precision.METRIC_NAME

    def process(self, data_batch: Any, data_samples: Sequence[dict]):
        preds, labels  = data_samples
        self.tm_precision.update(preds, labels)

    def compute_metrics(self, results: list):
        precision = self.tm_precision.compute()
        self.tm_precision.reset()
        return {Precision.METRIC_NAME: precision.item()}