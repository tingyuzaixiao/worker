import ast
import importlib
import inspect
import os
from typing import Callable, Any, List, Tuple, Dict, Optional, Set

from typing_extensions import deprecated


class PathUtils:
    @staticmethod
    def find_with_decorator_by_ast(parent_path: str, scan_dir: str,
                                   registry_name: str,
                                   registry_method_name: str,
                                   class_names: List[str]) -> Optional[Dict[str, str]]:
        if not class_names:
            return None

        class_name_set = set(class_names)
        start_path = os.path.join(parent_path, scan_dir)
        class_module_dict = {}
        for root, _, files in os.walk(start_path):
            for file in files:
                if not file.endswith('.py') or file == '__init__.py':
                    continue

                file_path = os.path.join(root, file)

                # 使用AST解析，不执行代码
                results = PathUtils._find_classes_by_decorator(file_path, registry_name,
                                                               registry_method_name,
                                                               class_name_set)
                if results:
                    module_name = (os.path.relpath(
                        os.path.splitext(file_path)[0],
                        start=parent_path).replace(os.path.sep, '.'))
                    for result in results:
                        class_module_dict[result] = module_name
                    if len(class_module_dict) == len(class_names):
                        return class_module_dict
        return class_module_dict

    @staticmethod
    def _find_classes_by_decorator(file_path: str, registry_name: str, registry_method_name: str,
                                   class_name_set: Set[str]) -> List[str]:
        """
        从文件中解析所有被@registry_name.register_module()装饰的类
        """
        with open(file_path, 'r') as f:
            source = f.read()

        tree = ast.parse(source, filename=file_path)

        results = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # 检查是否有@registry_name.register_module()装饰器
                if (node.name in class_name_set and
                        PathUtils._has_register_decorator(node, registry_name, registry_method_name)):
                    results.append(node.name)

        return results

    @staticmethod
    def find_with_base_by_ast(parent_path: str, scan_dir: str,
                              base_class_name: str,
                              class_name: str) -> Optional[str]:
        start_path = os.path.join(parent_path, scan_dir)
        for root, _, files in os.walk(start_path):
            for file in files:
                if not file.endswith('.py') or file == '__init__.py':
                    continue

                file_path = os.path.join(root, file)

                # 使用AST解析，不执行代码
                if PathUtils._has_class_by_base(file_path, base_class_name, class_name):
                    return os.path.relpath(
                        os.path.splitext(file_path)[0],
                        start=parent_path
                    ).replace(os.path.sep, '.')

        return None

    @staticmethod
    def _has_class_by_decorator(file_path: str, registry_name: str, registry_method_name: str,
                                class_name: str) -> bool:
        """
        从文件中解析所有被@registry_name.register_module()装饰的类
        """
        with open(file_path, 'r') as f:
            source = f.read()

        tree = ast.parse(source, filename=file_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # 检查是否有@registry_name.register_module()装饰器
                if (node.name == class_name and
                        PathUtils._has_register_decorator(node, registry_name, registry_method_name)):
                    return True

        return False

    @staticmethod
    def _has_class_by_base(file_path: str, base_class_name: str, class_name: str) -> bool:
        with open(file_path, 'r') as f:
            source = f.read()

        tree = ast.parse(source, filename=file_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # 检查是否有@registry_name.register_module()装饰器
                if (node.name == class_name and
                        PathUtils._has_base(node, base_class_name)):
                    return True

        return False

    @staticmethod
    def _has_base(node: ast.ClassDef, base_class_name: str) -> bool:
        for base in node.bases:
            if isinstance(base, ast.Name):
                if base.id == base_class_name:
                    return True
            elif isinstance(base, ast.Attribute):
                if base.attr == base_class_name:
                    return True
        return False

    @staticmethod
    def scan_with_ast(
            parent_path: str,
            scan_dir: str,
            registry_name: str,
            registry_method_name: str) -> List[Tuple[str, str]]:
        results = []

        start_path = os.path.join(parent_path, scan_dir)
        for root, _, files in os.walk(start_path):
            for file in files:
                if not file.endswith('.py') or file == '__init__.py':
                    continue

                file_path = os.path.join(root, file)
                # 使用AST解析，不执行代码
                ret = PathUtils._find_registered_classes(file_path,
                                                         registry_name,
                                                         registry_method_name)
                if ret:
                    results.append(ret)
        return results



    @staticmethod
    def _find_registered_classes(file_path: str, registry_name: str,
                                 registry_method_name: str) -> Optional[List[Tuple[str, str]]]:
        """
        从文件中解析所有被@registry_name.register_module()装饰的类
        """
        with open(file_path, 'r') as f:
            source = f.read()

        tree = ast.parse(source, filename=file_path)
        registered_classes = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                # 检查是否有@registry_name.register_module()装饰器
                if PathUtils._has_register_decorator(node, registry_name, registry_method_name):
                    class_name = node.name
                    docstring = PathUtils._get_class_docstring(node)
                    registered_classes.append((class_name, docstring))

        return registered_classes

    @staticmethod
    def _has_register_decorator(node: ast.ClassDef, registry_name: str, registry_method_name: str) -> bool:
        """
        检查类是否被 @<registry_name>.register_module() 装饰
        仅处理标准形式：@XXX.register_module()
        """
        for decorator in node.decorator_list:
            # 只处理 @XXX.register_module() 形式（带括号调用）
            if (isinstance(decorator, ast.Call) and
                isinstance(decorator.func, ast.Attribute) and
                decorator.func.attr == registry_method_name and
                isinstance(decorator.func.value, ast.Name) and
                decorator.func.value.id == registry_name):
                return True
        return False

    @staticmethod
    def _get_class_docstring(node: ast.ClassDef) -> str:
        return ast.get_docstring(node)

    @deprecated("性能太差，被弃用")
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

    @deprecated("性能太差，被弃用")
    @staticmethod
    def scan_modules_and_classes(parent_path: str,
                                 scan_dir: str,
                                 condition_func: Callable,
                                 get_key: Callable = None) -> dict:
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

if __name__ == '__main__':
    parent_path = "/Users/zhangjiang/PycharmProjects/worker/"
    results = PathUtils.scan_with_ast(parent_path, "models",
                                      "MODELS",
                                      "register_module")

    result = PathUtils.find_with_base_by_ast(parent_path, "datasets",
                                             "DatasetBase",
                                             "FashionMNIST")
    print(results)
    print(result)