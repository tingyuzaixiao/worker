from typing import Optional

import torchmetrics
from mmengine import METRICS
from mmengine.evaluator import BaseMetric
from typing_extensions import Literal


@METRICS.register_module()
class Precision(BaseMetric):
    def __init__(self, task: Literal["binary", "multiclass", "multilabel"],
                 num_classes: Optional[int] = None,
                 average: Optional[Literal["micro", "macro", "weighted", "none"]] = "micro"):
        super().__init__()
        self.tm_precision = torchmetrics.Precision(task=task, num_classes=num_classes, average=average)
        self.results = []

    def process(self, data_batch, data_samples):
        self.results.append(data_samples)

        preds, labels  = data_samples
        self.tm_precision.update(preds, labels)

    def compute_metrics(self, results):
        precision = self.tm_precision.compute()
        return {'precision': 100 * precision.item()}