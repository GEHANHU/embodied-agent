import ast
from typing import Any, Callable
import importlib.util
import os
from RHEP.BaseModules.BaseFunction import BaseFunction

class APIProcesser:
    """
    用于从指定 Python 文件中提取函数并封装为 BaseFunction 对象的处理器。

    Attributes:
        api_file_path (str): 包含 API 函数的 Python 文件路径。
        function_filter_list (list[str]): 需要过滤的函数名列表（即不被提取的函数）。
        api_module (Any): 动态加载的模块对象。
        function_name_list (list[str]): 提取的函数名列表。
        function_list (list[Callable]): 提取的函数对象列表。
        basefunction_list (list[BaseFunction]): 封装后的 BaseFunction 对象列表。
    """

    def __init__(
        self,
        api_file_path: str,
        function_filter_list: list[str] = None
    ) -> None:
        """
        初始化 APIProcesser 实例。

        Args:
            api_file_path (str): 包含 API 函数的 Python 文件路径。
            function_filter_list (list[str], optional): 需要过滤的函数名列表。默认为 None。

        Raises:
            ImportError: 如果无法从指定路径加载模块。
        """
        self.api_file_path = api_file_path
        self.function_filter_list = function_filter_list
        self.api_module = self.__import_api_module()
        self.function_name_list = self.__get_functions_name_from_file(api_file_path)
        self.function_list = self.__get_all_callable()
        self.basefunction_list = [BaseFunction(func) for func in self.function_list]

    def get_base_fn_list(self) -> list:
        """
        获取封装后的 BaseFunction 对象列表。

        Returns:
            list[BaseFunction]: BaseFunction 对象列表。
        """
        return self.basefunction_list

    def __get_api_description_list(self) -> list[dict]:
        """
        获取所有 BaseFunction 的函数信息字典列表。

        Returns:
            list[dict]: 每个元素是 BaseFunction 的函数信息字典。
        """
        return [function.get_function_infos() for function in self.basefunction_list]

    def get_api_description(self) -> list[dict]:
        """
        获取 API 描述信息列表。

        Returns:
            list[dict]: 每个元素是 API 函数的描述信息。
        """
        action_list = self.__get_api_description_list()
        
        action_str_list = []
        
        for action in action_list:
            if 'params' in action:
                action_str_list.append(f"{action['function_expression']}:\n\t- {action['description']}\n\t- params: {action['params']}")
            else:
                action_str_list.append(f"{action['function_expression']}:\n\t- {action['description']}")
                
        
        actions = "\n\n".join(action_str_list)
        
        return actions

    def __get_functions_name_from_file(self, filename: str) -> list:
        """
        从指定 Python 文件中提取函数名。

        Args:
            filename (str): Python 文件路径。

        Returns:
            list[str]: 提取的函数名列表。
        """
        with open(filename, "r") as fp:
            tree = ast.parse(fp.read())
        functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        if isinstance(self.function_filter_list, list):
            functions = [fn for fn in functions if fn not in self.function_filter_list]
        return functions

    def __get_all_callable(self) -> list:
        """
        从模块中获取所有可调用函数对象。

        Returns:
            list[Callable]: 可调用函数对象列表。
        """
        return [self.__get_callable_from_module(name) for name in self.function_name_list]

    def __get_callable_from_module(self, callable_name: str) -> Callable[..., Any]:
        """
        从已加载的模块中获取指定名称的可调用函数。

        Args:
            callable_name (str): 函数名。

        Returns:
            Callable[..., Any]: 可调用函数对象。

        Raises:
            AttributeError: 如果模块中不存在该函数。
            ValueError: 如果该名称存在但不是可调用对象。
        """
        try:
            callable_obj = getattr(self.api_module, callable_name)
            if callable(callable_obj):
                return callable_obj
            else:
                raise ValueError(f"{callable_name} is not callable")
        except AttributeError as e:
            raise AttributeError(f"Function {callable_name} not found in module {self.api_module}") from e

    def __import_api_module(self) -> Any:
        """
        动态加载指定路径的 Python 模块。

        Returns:
            Any: 加载的模块对象。

        Raises:
            ImportError: 如果无法从指定路径加载模块。
        """
        module_name = os.path.splitext(os.path.basename(self.api_file_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, self.api_file_path)
        if spec is None:
            raise ImportError(f"Cannot load module from {self.api_file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module