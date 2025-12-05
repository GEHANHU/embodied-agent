import os
import csv

class EmbodiedBenchEvaluator:
    
    def __init__(
            self,
            eval_csv_dir : str
        ):
        '''
        负责统计并记录任务成功，长度，最高进展，用时等数据
        '''
        self.eval_csv_dir = eval_csv_dir
        # task 相关
        self.env_type = None # alfred 还是 habitat
        self.task_type = None # 0-5一共5种
        self.task_name = None # task 名称
        self.task_id = None #  task 对应 id
        
        # 性能相关
        self.total_iteration = None
        self.total_time = None
        
        # 结果相关
        self.success = None
        self.max_progress = None
        self.error_message = "correct"
        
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
        
    def record_data(self, **kwargs):
        """
        批量更新多个已声明的成员变量。

        :param kwargs: 变量名与新值的键值对
        :raises AttributeError: 当其中任何一个变量未声明时
        """
        for name, value in kwargs.items():
            self.__set_variable(name, value)
        
    def save(self):
        '''
        将所有 self 的成员记录成csv的一行
        '''
        # 自动识别所有成员变量，排除 eval_csv_dir
        fieldnames = [k for k in self.__dict__.keys() if k != 'eval_csv_dir']

        # 构造 CSV 文件路径
        file_path = os.path.join(self.eval_csv_dir, 'results.csv')

        # 确保目录存在
        os.makedirs(self.eval_csv_dir, exist_ok=True)

        # 构造要写入的数据行
        row_data = {k: v for k, v in self.__dict__.items() if k != 'eval_csv_dir'}

        # 判断是否需要写入 header
        write_header = not os.path.exists(file_path)

        # 写入 CSV
        with open(file_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row_data)