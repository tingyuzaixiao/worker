import inspect
from typing import Callable


class CheckUtils:
    def check_init_param(cls: Callable, param_name: str):
        init_method = cls.__init__

        try:
            sig = inspect.signature(init_method)
        except ValueError:
            return False

        return param_name in sig.parameters