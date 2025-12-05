class GlobalVariableManager:
    """
    管理模拟系统中的全局信息。
    基类提供统一接口，子类在自身初始化中定义具体成员变量。

    使用示例:
        class MySimulator(GlobalVariableManager):
            def __init__(self):
                super().__init__()
                # 在子类中声明全局变量
                self.speed = 0
                self.position = (0, 0)

        sim = MySimulator()
        # 读取或设置成员变量
        sim.set_variable('speed', 10)
        print(sim.get_variable('speed'))      # 10
        sim['position'] = (5, 5)
        print(sim.to_dict())                  # {'speed': 10, 'position': (5, 5)}

    特性:
    - 子类自行声明成员变量，无需动态注入。
    - 方法层面保证接口一致性并校验变量存在性。
    - 支持单个或批量更新、删除、导出为字典。
    """

    def __set_variable(self, name: str, value):
        """
        设置已存在的成员变量。

        :param name: 变量名（必须在子类中声明）
        :param value: 要设置的值
        :raises AttributeError: 当变量未声明时
        """
        if not hasattr(self, name):
            raise AttributeError(f"Variable '{name}' is not declared.")
        setattr(self, name, value)

    def __get_variable(self, name: str, default=None):
        """
        获取成员变量的值。

        :param name: 变量名
        :param default: 若变量未声明，返回该默认值（若为 None，将抛出异常）
        :return: 变量值或 default
        :raises AttributeError: 当变量未声明且 default 为 None 时
        """
        if hasattr(self, name):
            return getattr(self, name)
        if default is not None:
            return default
        raise AttributeError(f"Variable '{name}' is not declared.")

    def update_variables(self, **kwargs):
        """
        批量更新多个已声明的成员变量。

        :param kwargs: 变量名与新值的键值对
        :raises AttributeError: 当其中任何一个变量未声明时
        """
        for name, value in kwargs.items():
            self.__set_variable(name, value)

    def delete_variable(self, name: str):
        """
        删除一个成员变量。

        :param name: 变量名
        :raises AttributeError: 当变量未声明时
        """
        if not hasattr(self, name):
            raise AttributeError(f"Variable '{name}' is not declared.")
        delattr(self, name)

    def to_dict(self) -> dict:
        """
        导出当前已声明成员变量及其值到字典。
        忽略私有属性和方法。

        :return: 变量字典
        """
        result = {}
        for name, value in self.__dict__.items():
            if not name.startswith('_') and not callable(value):
                result[name] = value
        return result

    # 别名与魔术方法，提供更多接口一致性
    
    
    def __getitem__(self, key): 
        '''
        用于 sim['speed'] -> 像字典一样获取变量
        '''
        return self.__get_variable(key)
    
    """
    def __setitem__(self, key, val):
        '''
        用于 sim['speed'] = 10 -> 像字典一样改变变量
        不安全，请用统一更新接口！
        '''
        self.__set_variable(key, val)
    """
    
    
    def __delitem__(self, key): 
        '''
        用于 del sim['speed'] -> 像字典一样删除变量
        '''
        self.delete_variable(key)
    
    def __contains__(self, key): 
        '''
        用于 'speed' in sim 检测是否存在
        '''
        return hasattr(self, key)
    
    def __repr__(self):
        return f"<{type(self).__name__} vars={self.to_dict()}>"