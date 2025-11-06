from typing import Optional, Literal, Any

import torchmetrics
from mmengine import METRICS

from metrics.BaseMetricWrapper import BaseMetricWrapper


@METRICS.register_module()
class Accuracy(BaseMetricWrapper):
    METRIC_NAME = "accuracy"

    def __init__(self, task: Literal["binary", "multiclass", "multilabel"],
                 num_classes: Optional[int] = None,
                 average: Optional[Literal["micro", "macro", "weighted", "none"]] = "micro",
                 top_k: Optional[int] = 1,
                 **kwargs: Any):
        super().__init__()
        self.tm_accuracy = torchmetrics.Accuracy(task=task,
                                                  num_classes=num_classes,
                                                  average=average,
                                                  top_k=top_k,
                                                  **kwargs)

    @staticmethod
    def metric_name():
        return Accuracy.METRIC_NAME

    def process(self, data_batch, data_samples):
        preds, labels = data_samples
        self.tm_accuracy.update(preds, labels)

    def compute_metrics(self, results):
        accuracy = self.tm_accuracy.compute()
        self.tm_accuracy.reset()
        return {Accuracy.METRIC_NAME: accuracy.item()}