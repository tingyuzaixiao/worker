from typing import Optional, Union

from mmengine import MODELS
from mmengine.model import BaseModel
from torch import nn
import torch.nn.functional as F


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 24 * 24, 10),
        )

    def forward(self, x):
        return self.model(x)

@MODELS.register_module()
class MyImageClassifier(BaseModel):
    """我的图像分类"""
    def __init__(self,
                 data_preprocessor: Optional[Union[dict, nn.Module]] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.image_classifier = ImageClassifier()

    def forward(self, imgs, labels, mode):
        x = self.image_classifier(imgs)
        if mode == 'loss':
            return {'loss': F.cross_entropy(x, labels)}
        elif mode == 'predict':
            return x, labels