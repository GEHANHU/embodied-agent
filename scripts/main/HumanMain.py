'''
为人类操作定制
'''




import asyncio
from RHEP.Envs.ALFREDEnv import ALFREDEnv
from RHEP.Envs.HbitateEnv import HabitatEnv
from RHEP.VariableManager.EBVariableManagers import ALFERDVariableManager
from BaseMain import BaseMain
from RHEP.Datas.DataCollectLogger import DataLogger
from datetime import datetime
from RHEP.agent_utils import save_image_from_base64
import yaml
import os


class HumanAgent(BaseMain):
    def __init__(
            self,
            
            # function 定义
            function_filter_list = [],
            selected_indexes = 0,
            train_set = "base",
            
            # ckpt
            ckpt_path: str = "./human_ckpt", 
            record_name: str = "TASK", 
            image_dir_name: str = "img", 
            image_type: str = "jpeg",
            
            # optional setings:
            max_step: int =  9999
        ):
        super().__init__()
        
        
        self.env = ALFREDEnv(selected_indexes, train_set, function_filter_list = function_filter_list)
        
        self.init_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.chkpt_path = ckpt_path
        
        self.logger = DataLogger(
            ckpt_path = f"{ckpt_path}/{self.init_time}", 
            record_name = record_name, 
            image_dir_name = image_dir_name, 
            image_type = image_type
        )
        
        self.api_descriptions = self.env.api_processor.get_api_description()
        
        self.image_type = image_type
        
        self.step = 0
        
        self.max_step = max_step
        
        self.global_var = ALFERDVariableManager()
        
    async def run(self):
        '''
        1. 生成 query （第一步时略过）
        2. query出当前的 Belief （由所有 Memory 构成）
        3. 开始执行 Plan/critic 且开始更新 Memory
        4. Plan 第一步并不会被 Critic
        5. 从第二步开始每一步都会被 Critic
        6. Critic失败后会开始plan（此时Memory不会更新）
        7. 考虑 “思考记忆”。即将思考过程也加入Memory里面
        '''
        
        img, score, done, info = self.env.reset()
        
        save_image_from_base64(img, f"{self.chkpt_path}/{self.init_time}")
        
        # 更新全局 variable
        self.global_var.update_variables(
            global_step = self.step,
            current_img = img,
            score = score,
            done = done,
            current_info = info,
            env_feedback_info = f"Your task is: {self.env.task}" # 初始化
        )
        
        print(f"Your task is: {self.env.task}" )
        
        del img, score, done, info
        
        while not (self.global_var.done or self.global_var.truncated):
            
            print(f"possible objects: {sorted(self.env.objects)}")
            print(f"Please enter your action ('stop' for stop and start new task):")
            
            action = input()
            
            # 急停
            if action == "stop":
                break
            
            self.global_var.update_variables(
                current_action = action
            )
            
            img, score, done, truncated, info = self.env.step(self.global_var.current_action) # first action
            
            save_image_from_base64(img, f"{self.chkpt_path}/{self.init_time}")
            
            current_action = self.global_var.current_action
            
            self.step += 1
            
            self.global_var.update_variables(
                global_step = self.step,
                current_img = img,
                score = score,
                done = done,
                truncated = truncated,
                current_info = info,
                current_action = current_action,
            )
            
            # log 一下执行了动作
            
            action_str = action_str = (
                f"Task success: {self.global_var.task_success:.2f}\\{info['task_success']:.2f}\n"
                f"Task prograss: {self.global_var.task_progress:.2f}\\{info['task_progress']:.2f}\n"
                f"Task done: {self.global_var.done}\\{done}\n"
                f"Execute Action: {self.global_var.current_action}\n"
                f"Env Feedback:\n{self.global_var.env_feedback_info}" # log 的中间产物
            )
            
            self.logger.console_log(global_step = self.step, returns = action_str)
            
            del img, score, done, truncated, info, current_action, action_str
            
            if self.step > self.max_step:
                truncated = True
            
            
        
        
if __name__ == "__main__":
    import logging
    # 配置 log
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别为INFO
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        filemode='a'  # 追加模式
    )
    
    type_indexes = [0]
    task_indexes = [48] # 1, 2, 5

    for type in type_indexes:
        for task in task_indexes:
    
            agent = HumanAgent(
                # 定义 env
                function_filter_list = [],
                selected_indexes = task,
                train_set = type
            )
            
            asyncio.run(agent.run())
            
            agent.env.close()
    
    
        
    
    