'''
每个模块的 Log。独立打log
'''
import os

class ModuleLogger():
    def __init__(self,
            ckpt_path = "./ckpt",
            record_name = "TASK",
            
        ):
        '''
        record name: 就是你的模块名称 
        '''
        self.ckpt_path = ckpt_path
        self.record_name = record_name
        
        os.makedirs(ckpt_path, exist_ok=True) # 创建 Log
        
        self.log_file = os.path.join(self.ckpt_path, f"{self.record_name}.txt")
        self.step = 0 
        self.local_step = 0
        
    def log(self, info: str, module_step: int = -1):
        """
        写入日志信息

        Args:
            global_step (int): 全局训练/运行步数
            info (str): 要记录的信息（可能很长）
        """

        # 构建日志内容
        # 以下格式是python多行字符串格式。多个字符串用括号括起自动拼接（中间不能有逗号。有的话就变成
        log_entry = (
            f"##### module_step={module_step} | log_step={self.local_step}\n"
            f'{info}\n'
            f"#####\n"
        )

        # 追加写入日志文件
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(log_entry)
            
        # 更新本地步数
        self.local_step += 1
            