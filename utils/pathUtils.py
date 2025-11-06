import importlib
import inspect
import os
from typing import Callable, Any


class PathUtils:
    @staticmethod
    def find_modules_for_classes(cls_names: list[str],
                                 path: str,
                                 scan_dir: str,
                                 condition_func: Callable[[Any, Any], bool]):
        results = {}
        start_path = os.path.join(path, scan_dir)
        for root, dirs, files in os.walk(start_path):
            for file in files:
                if not file.endswith('.py') or file == '__init__.py':
                    continue

                file_path = os.path.join(root, file)
                module_name = os.path.relpath(
                    os.path.splitext(file_path)[0],
                    start=path
                ).replace(os.path.sep, '.')

                if not module_name:
                    continue

                try:
                    module = importlib.import_module(module_name)
                except ModuleNotFoundError:
                    raise SystemExit(f"错误：找不到模块 '{module_name}'")

                class_dict = vars(module)
                for cls_name in cls_names:
                    if cls_name in class_dict:
                        cls_obj = class_dict[cls_name]
                        if (inspect.isclass(cls_obj) and
                                getattr(cls_obj, '__module__', None) == module_name and
                                condition_func(cls_name, cls_obj)):
                            if results.get(cls_name) is not None:
                                raise SystemExit(f"repeat key: {cls_name}")
                            results[cls_name] = module_name
                            if len(results) == len(cls_names):
                                return results
        return results

    @staticmethod
    def scan_modules_and_classes(parent_path: str,
                                 scan_dir: str,
                                 condition_func: Callable,
                                 get_key: Callable = None):
        results = {}
        start_path = os.path.join(parent_path, scan_dir)
        for root, dirs, files in os.walk(start_path):
            for file in files:
                if not file.endswith('.py') or file == '__init__.py':
                    continue

                file_path = os.path.join(root, file)
                module_name = os.path.relpath(
                    os.path.splitext(file_path)[0],
                    start=parent_path
                ).replace(os.path.sep, '.')

                if not module_name:
                    continue

                try:
                    module = importlib.import_module(module_name)
                except ModuleNotFoundError:
                    raise SystemExit(f"错误：找不到模块 '{module_name}'")

                # classes_in_module = inspect.getmembers(module, inspect.isclass)
                classes_in_module = []
                for name, obj in vars(module).items():
                    if inspect.isclass(obj) and getattr(obj, '__module__', None) == module_name:
                        classes_in_module.append((name, obj))

                for cls_name, cls_obj in classes_in_module:
                    # if cls_obj.__module__ == module_name and condition_func(cls_name, cls_obj):
                    if condition_func(cls_name, cls_obj):
                        key = cls_name if get_key is None else get_key(cls_obj, cls_obj)
                        if results.get(key) is not None:
                            raise SystemExit(f"repeat key: {key}")
                        results[key] = module_name
        return results