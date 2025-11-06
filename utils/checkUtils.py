import inspect
from typing import Callable

import torch
from mmengine.device.utils import IS_NPU_AVAILABLE, IS_MLU_AVAILABLE


class CheckUtils:
    @staticmethod
    def check_init_param(cls: Callable, param_name: str):
        init_method = cls.__init__

        try:
            sig = inspect.signature(init_method)
        except ValueError:
            return False

        return param_name in sig.parameters

    @staticmethod
    def amp_optim_wrapper_available() -> bool:
        return torch.cuda.is_available() or IS_MLU_AVAILABLE or IS_NPU_AVAILABLE
