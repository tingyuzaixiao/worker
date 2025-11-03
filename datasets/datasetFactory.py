import importlib
from argparse import Namespace

from mmengine import Config

from datasets.datasetBase import DatasetBase


class DatasetFactory:
    def __init__(self, args: Namespace, cfg: Config):
        self._args = args
        self._cfg = cfg

    def load_class_from_module(self, dataset_module_name: str, dataset_class_name: str) -> DatasetBase:
        try:
            module = importlib.import_module(dataset_module_name)
        except ModuleNotFoundError:
            print(f"错误：找不到模块 '{dataset_module_name}'")
            raise SystemExit(1)

        try:
            dynamic_class = getattr(module, dataset_class_name)
        except AttributeError:
            print(f"错误：在模块 '{dataset_module_name}' 中找不到类 '{dataset_class_name}'")
            raise SystemExit(1)

        return dynamic_class(self._args, self._cfg)