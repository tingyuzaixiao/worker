import torchvision
from torchvision.transforms import ToTensor

train_dataloader = dict(batch_size=32,
                        sampler=dict(
                            type='DefaultSampler',
                            shuffle=True),
                        dataset=torchvision.datasets.FashionMNIST(
                                  'data',
                                  train=True,
                                  download=True,
                                  transform=ToTensor()
                        ),
                        collate_fn=dict(type='default_collate'))

val_dataloader = dict(batch_size=32,
                      sampler=dict(
                          type='DefaultSampler',
                          shuffle=True),
                        dataset=torchvision.datasets.FashionMNIST(
                                  'data',
                                  train=False,
                                  download=True,
                                  transform=ToTensor()
                        ),
                      collate_fn=dict(type='default_collate'))