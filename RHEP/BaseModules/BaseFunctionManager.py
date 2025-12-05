import os
import ast
import importlib.util
import types
from typing import Callable, Union, List, Set, Tuple
from collections import deque, defaultdict

'''
这里利用了一个非常抽象的操作。python 的 namespace 是可以自己设定的。我们通过维护一个全局 name_space

self.namespace = {} # 一个dictionary

然后其中装的是 {"func_name": <function_object>}

namespace 内部可以相互调用

exec(func, namespace) 就是将 function 定义到 namespace 里面

通过维护一个全局 namespace，我们就可以调用所有函数了

'''
class BaseFunctionManager:
    def __init__(self, function_path: str, class_name: str = 'FunctionCollector'):
        """
        初始化函数管理器
        
        Args:
            function_path: 存放函数文件的目录路径
            class_name: 保留参数，暂未使用
        """
        self.function_path = function_path  # 函数文件存储路径
        self.class_name = class_name        # 类名（保留参数）
        os.makedirs(self.function_path, exist_ok=True)  # 确保目录存在
        self.function_name_list: List[str] = []  # 当前存储的函数名列表
        self.namespace = {}  # 函数命名空间（存储加载的函数对象）
        self._update_function_list()  # 初始化时更新函数列表
        self._reload_namespace()      # 初始化时加载所有函数

    def _update_function_list(self) -> None:
        """
        扫描函数目录，更新当前可用的函数名列表
        """
        self.function_name_list = []
        for filename in os.listdir(self.function_path):
            # 收集所有.py文件（排除__init__.py）
            if filename.endswith('.py') and filename != '__init__.py':
                func_name = filename[:-3]  # 去掉.py后缀
                self.function_name_list.append(func_name)

    def _validate_function_str(self, func_str: str) -> Tuple[bool, str]:
        """
        验证函数字符串的合法性
        
        Args:
            func_str: 函数代码字符串
            
        Returns:
            (是否有效, 错误信息)
        """
        try:
            tree = ast.parse(func_str)  # 使用AST解析
        except SyntaxError as e:
            return False, f"语法错误: {e}"
        
        function_defs = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                function_defs.append(node)  # 收集函数定义
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                continue  # 允许导入语句
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Str):
                continue  # 允许文档字符串
            else:
                return False, "包含非法顶层语句"
        
        # 必须且只能包含一个函数定义
        if len(function_defs) != 1:
            return False, "必须且只能包含一个函数定义"
        return True, ""

    def _collect_dependent_functions(self, func_names: List[str]) -> Set[str]:
        """
        收集依赖目标函数的所有函数（反向依赖分析）
        
        Args:
            func_names: 目标函数名列表
            
        Returns:
            所有依赖这些函数的函数集合（包括自身）
        """
        reverse_deps = defaultdict(list)  # 反向依赖图
        for func_name in self.function_name_list:
            file_path = os.path.join(self.function_path, f"{func_name}.py")
            if not os.path.exists(file_path):
                continue
            with open(file_path, 'r', encoding='utf-8') as f:
                code = f.read()
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            
            # 分析函数调用关系
            called_funcs = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    called_funcs.add(node.func.id)
            
            # 构建反向依赖图
            for called in called_funcs:
                reverse_deps[called].append(func_name)
        
        # BFS遍历所有依赖函数
        visited = set()
        queue = deque(func_names)
        while queue:
            current = queue.popleft()
            if current not in visited:
                visited.add(current)
                for dependent in reverse_deps.get(current, []):
                    if dependent not in visited:
                        queue.append(dependent)
        return visited

    def _reload_namespace(self) -> None:
        """
        按依赖拓扑顺序重新加载所有函数到命名空间
        """
        
        self.namespace.clear()  # 清空当前命名空间
        dep_graph = defaultdict(list)  # 依赖关系图
        func_names = self.function_name_list.copy()
        
        # 构建依赖图
        for func_name in func_names:
            file_path = os.path.join(self.function_path, f"{func_name}.py")
            if not os.path.exists(file_path):
                continue
            with open(file_path, 'r', encoding='utf-8') as f:
                code = f.read()
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            
            # 分析函数调用关系
            called_funcs = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    called = node.func.id
                    if called in func_names:  # 只关心我们管理的函数
                        called_funcs.add(called)
            dep_graph[func_name] = list(called_funcs)
        
        # 拓扑排序
        visited = set()
        result = []
        def visit(node):
            """
            递归访问节点实现拓扑排序
            """
            
            if node in visited:
                return
            visited.add(node)
            for neighbor in dep_graph[node]:
                visit(neighbor)
            result.append(node)
        
        for node in func_names:
            if node not in visited:
                visit(node)
        
        # 按拓扑顺序加载函数
        for func_name in result:
            file_path = os.path.join(self.function_path, f"{func_name}.py")
            if not os.path.exists(file_path):
                continue
            with open(file_path, 'r', encoding='utf-8') as f:
                code = f.read()
            try:
                exec(code, self.namespace)  # 执行代码加载函数
            except Exception as e:
                raise RuntimeError(f"加载函数 {func_name} 失败: {e}")

    def add_function(self, function_strs: Union[str, List[str]]) -> Union[bool, List[bool]]:
        """
        添加一个或多个函数
        
        Args:
            function_strs: 函数代码字符串或列表
            
        Returns:
            添加成功与否（单个或列表）
        """
        if isinstance(function_strs, str):
            function_strs = [function_strs]
        results = []
        for func_str in function_strs:
            # 验证函数代码
            valid, msg = self._validate_function_str(func_str)
            if not valid:
                results.append(False)
                continue
            
            try:
                # 提取函数名
                tree = ast.parse(func_str)
                func_def = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
                func_name = func_def.name
            except:
                results.append(False)
                continue
            
            # 写入文件
            file_path = os.path.join(self.function_path, f"{func_name}.py")
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(func_str)
            except:
                results.append(False)
                continue
            
            # 加载到命名空间
            try:
                exec(func_str, self.namespace)
                results.append(True)
            except Exception as e:
                os.remove(file_path)  # 加载失败则删除文件
                results.append(False)
        
        self._update_function_list()  # 更新函数列表
        return results if len(results) > 1 else results[0]

    def del_function(self, function_names: Union[List[str], str]) -> None:
        """
        删除一个或多个函数（包括依赖它们的函数）
        
        Args:
            function_names: 函数名或列表
        """
        if isinstance(function_names, str):
            function_names = [function_names]
        
        # 获取所有需要删除的函数（包括依赖项）
        to_delete = self._collect_dependent_functions(function_names)
        
        # 删除文件和命名空间中的引用
        for func_name in to_delete:
            file_path = os.path.join(self.function_path, f"{func_name}.py")
            if os.path.exists(file_path):
                os.remove(file_path)
            if func_name in self.namespace:
                del self.namespace[func_name]
        
        self._update_function_list()  # 更新函数列表

    def get_function(self, function_names: Union[List[str], str]) -> Union[Callable, List[Callable]]:
        """
        获取函数对象
        
        Args:
            function_names: 函数名或列表
            
        Returns:
            函数对象或列表
        """
        if isinstance(function_names, str):
            function_names = [function_names]
        
        funcs = []
        for name in function_names:
            if name not in self.namespace:
                raise ValueError(f"函数 {name} 不存在")
            funcs.append(self.namespace[name])
        
        return funcs[0] if len(funcs) == 1 else funcs

    def check_function_exist(self, function_names: Union[List[str], str]) -> Union[bool, List[bool]]:
        """检查函数是否存在
        
        Args:
            function_names: 函数名或列表
            
        Returns:
            是否存在（单个或列表）
        """
        if isinstance(function_names, str):
            return function_names in self.function_name_list
        return [name in self.function_name_list for name in function_names]