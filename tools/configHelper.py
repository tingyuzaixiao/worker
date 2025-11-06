import json
import os
from pathlib import Path

from mmengine import MODELS, METRICS, Config

from datasets.datasetBase import DatasetBase
from utils.checkUtils import CheckUtils
from utils.pathUtils import PathUtils


class ConfigHelper:
    MODELS = "models"
    DATASETS = "datasets"
    METRICS = "metrics"

    MODEL_REQUIRED_PARAM = "init_cfg"

    OPTIM_WRAPPER_CLASSES = ["OptimWrapper", "AmpOptimWrapper", "ApexOptimWrapper"]
    CLIP_GRAD_TYPES = ["norm", "value"]

    @staticmethod
    def is_model(cls_name: str, cls_obj) -> bool:
        if not CheckUtils.check_init_param(cls_obj, ConfigHelper.MODEL_REQUIRED_PARAM):
            raise SystemExit(f"'{ConfigHelper.MODEL_REQUIRED_PARAM}' must exist in '__init__' params of model class")
        return MODELS.get(cls_name) is not None
    @staticmethod
    def is_dataset(cls_name: str, cls_obj) -> bool:
        return issubclass(cls_obj, DatasetBase) and cls_obj != DatasetBase
    @staticmethod
    def is_metric(cls_name: str, cls_obj) -> bool:
        return METRICS.get(cls_name) is not None

    SCAN_DIRS = {
        MODELS: is_model,
        DATASETS: is_dataset,
        METRICS: is_metric
    }

    @staticmethod
    def check_and_repair(config_file: str) -> str:
        config_path = Path(config_file).absolute().as_posix()
        cfg = Config.fromfile(config_path)

        cur_dir = Path.cwd().as_posix()
        config_dict = cfg.to_dict()
        ConfigHelper.process_cfg(cur_dir, config_dict)

        root, ext = os.path.splitext(config_path)
        new_config_path = root + "_gained" + ext
        with open(new_config_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4)
        return new_config_path

    @staticmethod
    def process_model(imports: list[str], cur_dir: str, cfg_dict: dict):
        if "model" not in cfg_dict:
            raise SystemExit(f"dict: 'model' not exist")
        if "type" not in cfg_dict["model"]:
            raise SystemExit("'model' must config 'type'")

        model_name = cfg_dict["model"]["type"]
        result = PathUtils.find_modules_for_classes([model_name], cur_dir,
                                                    ConfigHelper.MODELS,
                                                    ConfigHelper.SCAN_DIRS[ConfigHelper.MODELS])
        if model_name not in result:
            raise SystemExit(f"can't find model: {model_name}")
        model_module = result[model_name]
        if not model_module:
            raise SystemExit(f"can't find model: {model_name}")
        imports.append(model_module)

        if "init_cfg" in cfg_dict["model"]:
            if "checkpoint" not in cfg_dict["model"]["init_cfg"]:
                del cfg_dict["model"]["init_cfg"]
            else:
                checkpoint = cfg_dict["model"]["init_cfg"]["checkpoint"].strip()
                if not checkpoint or "{" in checkpoint:
                    del cfg_dict["model"]["init_cfg"]
                else:
                    if "prefix" in cfg_dict["model"]["init_cfg"]:
                        prefix = cfg_dict["model"]["init_cfg"]["prefix"].strip()
                        if not prefix or "{" in prefix:
                            del cfg_dict["model"]["init_cfg"]["prefix"]
        if "data_preprocessor" in cfg_dict["model"]:
            data_preprocessor = cfg_dict["model"]["data_preprocessor"]
            if not data_preprocessor:
                del cfg_dict["model"]["data_preprocessor"]


    @staticmethod
    def process_metrics(imports: list[str], cur_dir: str, cfg_dict: dict):
        if "val_evaluator" not in cfg_dict:
            raise SystemExit(f"list: 'val_evaluator' not exist")

        metrics = cfg_dict["val_evaluator"]
        if not metrics:
            raise SystemExit(f"list: 'val_evaluator' has no metrics")

        metric_names = []
        for metric in metrics:
            if "type" not in metric or "{" in metric["type"]:
                raise SystemExit("'val_evaluator' must config 'type'")
            metric_names.append(metric["type"])

        result = PathUtils.find_modules_for_classes(metric_names, cur_dir,
                                                    ConfigHelper.METRICS,
                                                    ConfigHelper.SCAN_DIRS[ConfigHelper.METRICS])
        metric_modules = result.values()
        if metric_modules is None or len(metric_modules) != len(metric_names):
            raise SystemExit(f"can't find metrics: {metric_names}")
        imports.extend(metric_modules)

    @staticmethod
    def process_cfg_datasets(cur_dir: str, cfg_dict: dict):
        if "dataset" not in cfg_dict:
            raise SystemExit(f"dict: 'dataset' not exist")
        if "type" not in cfg_dict["dataset"]:
            raise SystemExit("'dataset' must config 'type'")
        dataset_name = cfg_dict["dataset"]["type"]
        if not dataset_name or "{" in dataset_name:
            raise SystemExit("'dataset' must config 'type'")

        result = PathUtils.find_modules_for_classes([dataset_name], cur_dir,
                                                    ConfigHelper.DATASETS,
                                                    ConfigHelper.SCAN_DIRS[ConfigHelper.DATASETS])
        if dataset_name not in result:
            raise SystemExit(f"can't find dataset: {dataset_name}")
        module_name = result[dataset_name]
        if not module_name:
            raise SystemExit(f"can't find dataset: {dataset_name}")
        cfg_dict["dataset"]["module_name"] = module_name

    @staticmethod
    def process_cfg_imports(cur_dir: str, cfg_dict: dict):
        imports = []
        ConfigHelper.process_model(imports, cur_dir, cfg_dict)
        ConfigHelper.process_metrics(imports, cur_dir, cfg_dict)

        if "custom_imports" not in cfg_dict:
            cfg_dict["custom_imports"] = {"imports": [], "allow_failed_imports": False}
        if "imports" not in cfg_dict["custom_imports"]:
            cfg_dict["custom_imports"]["imports"] = []
        if "allow_failed_imports" not in cfg_dict["custom_imports"]:
            cfg_dict["custom_imports"]["allow_failed_imports"] = False

        if len(cfg_dict["custom_imports"]["imports"]) > 0:
            cfg_imports = set(cfg_dict["custom_imports"]["imports"])
            for import_name in imports:
                if import_name not in cfg_imports:
                    cfg_dict["custom_imports"]["imports"].append(import_name)
        else:
            cfg_dict["custom_imports"]["imports"] = imports

    @staticmethod
    def process_cfg_optim(cfg_dict: dict):
        if "optim_wrapper" not in cfg_dict:
            raise SystemExit(f"dict: 'optim_wrapper' not exist")
        if "type" not in cfg_dict["optim_wrapper"]:
            cfg_dict["optim_wrapper"]["type"] = "OptimWrapper"
        else:
            if cfg_dict["optim_wrapper"]["type"] not in ConfigHelper.OPTIM_WRAPPER_CLASSES:
                raise SystemExit(f"'type' of 'optim_wrapper' must be one of {ConfigHelper.OPTIM_WRAPPER_CLASSES}")
            elif cfg_dict["optim_wrapper"]["type"] == "AmpOptimWrapper":
                if not CheckUtils.amp_optim_wrapper_available():
                    raise SystemExit(f"'AmpOptimWrapper' can only used in [gpu, npu, mlu]")
        if "accumulative_counts" not in cfg_dict["optim_wrapper"]:
            cfg_dict["optim_wrapper"]["accumulative_counts"] = 1
        if "clip_grad" in cfg_dict["optim_wrapper"]:
            if ("type" in cfg_dict["optim_wrapper"]["clip_grad"]
                    and cfg_dict["optim_wrapper"]["clip_grad"]["type"] not in ConfigHelper.CLIP_GRAD_TYPES):
                del cfg_dict["optim_wrapper"]["clip_grad"]

    @staticmethod
    def process_cfg_scheduler(cfg_dict: dict):
        if "param_scheduler" not in cfg_dict:
            return
        schedulers: list[dict]
        schedulers = cfg_dict["param_scheduler"]
        if not schedulers:
            return
        for i in range(len(schedulers) - 1, -1, -1):
            scheduler = schedulers[i]
            if "type" not in scheduler or "{" in scheduler["type"]:
                del schedulers[i]
            if (("begin" in scheduler and scheduler["begin"] <= 0)
                    or ("end" in scheduler and scheduler["end"] <= 0)):
                del schedulers[i]
        if not schedulers:
            del cfg_dict["param_scheduler"]

    @staticmethod
    def process_cfg_default_hooks(cfg_dict: dict):
        if "default_hooks" not in cfg_dict:
            cfg_dict["default_hooks"] = {
                "checkpoint": {
                    "type": "CheckpointHook",
                    "interval": 1,
                    "save_best": "auto",
                    "max_keep_ckpts": 10
                },
                "logger": {
                    "type": "LoggerHook",
                    "interval": 10
                }
            }

    @staticmethod
    def process_train_cfg(cfg_dict: dict):
        if "train_cfg" not in cfg_dict:
            raise SystemExit(f"dict: 'train_cfg' not exist")
        if "by_epoch" not in cfg_dict["train_cfg"]:
            cfg_dict["train_cfg"]["by_epoch"] = True
        if cfg_dict["train_cfg"]["by_epoch"]:
            if "max_epochs" not in cfg_dict["train_cfg"]:
                raise SystemExit(f"int: 'max_epochs' not exist in 'train_cfg' when 'by_epoch' is True")
        else:
            if "max_iters" not in cfg_dict["train_cfg"]:
                raise SystemExit(f"int: 'max_iters' not exist in 'train_cfg' when 'by_epoch' is False")

    @staticmethod
    def process_val_cfg(cfg_dict: dict):
        if "val_cfg" not in cfg_dict:
            cfg_dict["val_cfg"] = {}

    @staticmethod
    def process_others(cfg_dict: dict):
        if "tracking_uri" not in cfg_dict:
            raise SystemExit(f"'tracking_uri' not exist")
        if "resume" not in cfg_dict:
            cfg_dict["resume"] = False

    @staticmethod
    def process_cfg(cur_dir: str, cfg_dict: dict):
        ConfigHelper.process_cfg_datasets(cur_dir, cfg_dict)
        ConfigHelper.process_cfg_imports(cur_dir, cfg_dict)
        ConfigHelper.process_cfg_optim(cfg_dict)
        ConfigHelper.process_cfg_scheduler(cfg_dict)
        ConfigHelper.process_cfg_default_hooks(cfg_dict)
        ConfigHelper.process_train_cfg(cfg_dict)
        ConfigHelper.process_val_cfg(cfg_dict)
        ConfigHelper.process_others(cfg_dict)

if __name__ == '__main__':
    config_file = "configs/config_min.json"
    config_path = Path(config_file).absolute().as_posix()
    cfg = Config.fromfile(config_path)

    cur_dir = Path.cwd().as_posix()
    config_dict = cfg.to_dict()
    ConfigHelper.process_cfg(cur_dir, config_dict)

    root, ext = os.path.splitext(config_path)
    new_config_path = root + "_gained" + ext
    with open(new_config_path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=4)
