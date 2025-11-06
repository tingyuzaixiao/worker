import argparse
import ast

from mmengine import Config
from mmengine.runner import Runner

from datasets.datasetFactory import DatasetFactory
from tools.configHelper import ConfigHelper


def add_signal_handle_hook(cfg: Config, inner_config: Config):
    if 'custom_hooks' not in cfg:
        cfg.custom_hooks = []
    cfg.custom_hooks.append(inner_config.signal_handler_hook)

def fill_vis_backends(args, cfg: Config, inner_config: Config):
    visualizer = inner_config.visualizer
    vis_backends = visualizer['vis_backends']
    vis_backend = vis_backends[0]
    vis_backend['exp_name'] = args.experiment_name
    vis_backend['run_name'] = args.run_name
    vis_backend['tags'] = args.tags
    vis_backend['tracking_uri'] = cfg.tracking_uri


def dict_type(string):
    """自定义类型转换函数，将字符串转换为字典"""
    try:
        value = ast.literal_eval(string)
        if isinstance(value, dict):
            return value
        else:
            raise argparse.ArgumentTypeError("输入不是有效的字典")
    except (SyntaxError, ValueError):
        raise argparse.ArgumentTypeError("输入格式不正确，应为有效的字典格式")

def parse_arguments():
    parser = argparse.ArgumentParser(description='train with mmengine')
    parser.add_argument('-w', '--work_dir', help='工作路径', required=True)
    parser.add_argument('-d', '--dataset_file', help='数据文件权路径', required=True)
    parser.add_argument('-c', '--config_file', help='配置文件权路径', required=True)
    parser.add_argument('-e', '--experiment_name', help='实验名称', required=True)
    parser.add_argument('-r', '--run_name', help='运行名称', required=True)
    parser.add_argument('--tags', type=dict_type, help='运行名称', required=True)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_arguments()
    print(args)
    args.config_file = ConfigHelper.check_and_repair(args.config_file)
    print(f"new config file: {args.config_file}")

    cfg = Config.fromfile(args.config_file)
    cfg.work_dir = args.work_dir

    inner_config = Config.fromfile('configs/innerConfig.py')
    fill_vis_backends(args, cfg, inner_config)

    Config.fromfile('configs/innerImport.json')
    add_signal_handle_hook(cfg, inner_config)

    datasetFactory = DatasetFactory(args, cfg)
    dataset_class = datasetFactory.load_class_from_module(
        cfg.dataset["module_name"], cfg.dataset["type"])

    runner = Runner(
        model=cfg.model,
        work_dir=cfg.work_dir,
        train_dataloader=dataset_class.train_dataloader,
        optim_wrapper=cfg.optim_wrapper,
        train_cfg=cfg.train_cfg,
        val_dataloader=dataset_class.val_dataloader,
        val_cfg=cfg.val_cfg,
        val_evaluator=cfg.val_evaluator,
        default_hooks=cfg.default_hooks,
        custom_hooks=cfg.custom_hooks,
        cfg=cfg,
        visualizer=inner_config.visualizer,
        resume=True
    )

    runner.train()