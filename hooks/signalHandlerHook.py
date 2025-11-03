import signal
import sys
from typing import Optional

from mmengine.hooks.hook import DATA_BATCH
from mmengine.registry import HOOKS
from mmengine.hooks import Hook
from mmengine.runner import Runner


@HOOKS.register_module()
class SignalHandlerHook(Hook):
    """处理停止信号的Hook"""
    def __init__(self):
        self.should_stop = False
        signal.signal(signal.SIGTERM, self._signal_handler)  # 优雅停止信号
        signal.signal(signal.SIGINT, self._signal_handler)  # Ctrl+C

    def _signal_handler(self, signum, frame):
        if signum == signal.SIGTERM:
            print("收到停止信号，正在保存检查点并停止训练")
            self.should_stop = True
        else:
            print("收到强制停止信号，立刻停止训练")
            sys.exit(0)

    def after_train_iter(self,
                         runner: Runner,
                         batch_idx: int,
                         data_batch: DATA_BATCH = None,
                         outputs: Optional[dict] = None) -> None:
        if self.should_stop:
            if not runner.train_loop.stop_training:
                runner.train_loop.stop_training = True
                runner.logger.info("收到停止信号，正在保存检查点并停止训练...")