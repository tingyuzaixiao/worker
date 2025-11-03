from argparse import Namespace

import torchvision
from flask import Config
from torchvision.transforms import ToTensor

from datasets.datasetBase import DatasetBase


class FashionMNIST(DatasetBase):
    def __init__(self, args: Namespace, cfg: Config):
        super().__init__(args, cfg)
        self._train_dataloader = (dict(batch_size=32,
                                       sampler=dict(type='DefaultSampler',  shuffle=True),
                                       dataset=torchvision.datasets.FashionMNIST(
                                           'data',
                                           train=True,
                                           download=True,
                                           transform=ToTensor()),
                                       collate_fn=dict(type='default_collate')))

        self._val_dataloader = dict(batch_size=32,
                                    sampler=dict(
                                        type='DefaultSampler',
                                        shuffle=True),
                                    dataset=torchvision.datasets.FashionMNIST(
                                        'data',
                                        train=False,
                                        download=True,
                                        transform=ToTensor()),
                                    collate_fn=dict(type='default_collate'))

    @property
    def train_dataloader(self):
        return self._train_dataloader

    @property
    def val_dataloader(self):
        return self._val_dataloader