from abc import ABC, abstractmethod
from argparse import Namespace

from mmengine import Config


class DatasetBase(ABC):
    def __init__(self, args: Namespace, cfg: Config):
        self.args = args
        self.cfg = cfg

    @property
    @abstractmethod
    def train_dataloader(self):
        return None

    @property
    @abstractmethod
    def val_dataloader(self):
        return None