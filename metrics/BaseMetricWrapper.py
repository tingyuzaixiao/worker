from abc import abstractmethod
from typing import Optional

from mmengine.evaluator import BaseMetric


class BaseMetricWrapper(BaseMetric):
    def __init__(self,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 collect_dir: Optional[str] = None):
        super().__init__(collect_device=collect_device, prefix=prefix, collect_dir=collect_dir)

    @staticmethod
    @abstractmethod
    def metric_name():
        pass