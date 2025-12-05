from turtle import reset
from matplotlib.pylab import byte
from sqlalchemy import REAL
import logging
from RHEP.BaseModules.BaseEnv import BaseEnv
from RHEP.Envs.MockBackend import MockBackend
from RHEP.APIs import RealAPI
from RHEP.APIs.APIprocesser import APIProcesser # API processor 换到 Env 里面，这样好控制
from RHEP.Envs.EmbodiedBenchClient import EmbodiedEnvClient
from typing import Literal
from RHEP.agent_utils import save_image_from_base64, extract_function_name
from RHEP.env_utils import get_objects, ALFRED_ACTION_TYPES, ALFREDValidEvalSets, COMPLETESIGNAL, REAL_TASKS_LIST, REAL_NAVIGATION_POINTS, REAL_OBJECTS
from RHEP.VariableManager.EBVariableManagers import ALFERDVariableManager
from RHEP.Modules.InfoProcessor.QuestionAnswer import QuestionAnswer
import asyncio

class RealEnv(BaseEnv):
    
    def __init__(
            self, 
            task : str,
            base64_image = True, 
            image_save_path = None,
            
            file_type : Literal['jpg', 'mp4'] = 'mp4', # 视频文件类型
            
            # API Processor 专用
            function_filter_list = [],
            
            global_var : ALFERDVariableManager = None,
            
            QAer : QuestionAnswer = None,
            
            image_type = None
        ):
        super().__init__(base64_image, image_save_path)
        
        self.action_types = ALFRED_ACTION_TYPES

        self.actions : dict = None # 提升查询性能, key 是名称，value 是对应的值
        
        self.global_var = global_var
        
        self.use_ask = True
        
        self.QAer : QuestionAnswer = QAer
        
        if global_var == None or QAer == None:
            
            logging.warning("if you don't pass global_var, you can not use the ask function!")
            
            self.use_ask = False
        
        self.obs = None # observation, image (path or base64)
        
        self.image_type = image_type
        
        self.api_processor = APIProcesser(api_file_path= RealAPI.__file__, function_filter_list = function_filter_list)
        
        self.file_type = file_type
        
        self.task : str = task #一个环境只能执行一个任务
        
        self.navigation_points = REAL_NAVIGATION_POINTS # 所有可能的导航点
        
        self.objects = REAL_OBJECTS # 所有可能的物体
        
        
        
    def __preprocess_image(self, image_base64):
        '''
        preprocess and save image
        '''
        if self.base64_image:
            self.obs_img = image_base64 # save for do not call description redundently
            return image_base64
        else:
            if self.image_save_path == None:
               raise ValueError("If you need to save image, you have to provide image saving path!!!")
            image_name = save_image_from_base64(image_base64, self.image_save_path, file_type=self.file_type)
            self.obs_img = image_name

            return image_name

    def render(self) -> bytes|str:
        
        image_base64 = self.obs
        
        return self.__preprocess_image(image_base64)
    
    
    def ask(self, question : str) -> str:
        '''
        实现 Ask 函数。
        '''
        parameters = {
            "task": self.task,
            "objects": self.objects,
            "last_action": self.global_var.last_action,
            "navigation_points": self.navigation_points,
            "question": question
        }
        
        return self.QAer.ask(parameters, image_paths=self.obs, base64_image=self.base64_image, image_type=self.image_type)
    
        

    def step(self, fn_call : str) -> tuple:
        
        score = 0
        done = False 
        error_message = "action done (may not success)"
        feedback = {
            "env_feedback" : error_message, 
            'task_success': 0.0, 
            'task_progress': 0.0
        }
        
        try:
             
            
            if self.use_ask and extract_function_name(fn_call) == "ask":
                '''
                RealAPI 里面只是提供一个 instruction
                '''
                question = eval(f"RealAPI.{fn_call}")
                
                env_feedback = self.ask(question)
                
                feedback['env_feedback'] = env_feedback
                
                truncated = False
                
                return self.obs, score, done, truncated, feedback
                
                
                
            else:
                obs, env_feedback = eval(f"RealAPI.{fn_call}")
            
            # 如果complete
            if obs == COMPLETESIGNAL:
                done = True
                feedback['env_feedback'] = "Task end by agent."
                return self.render(), score, done, True, feedback
            
            # 如果失败
            if obs.startswith("Failed") or obs.startswith("Command"):
                raise ValueError(obs)
            
            if env_feedback != "": # 如果feedback 不为空
                feedback['env_feedback'] = env_feedback
            
            
            # instruction_string = instruction_string.casefold() # to lower case
            # instruction_string = 'find a Cart' # mock a action
            
            image = self.__preprocess_image(obs)
            
            self.obs = image # update observation
            
        except Exception as e:
            # handle error
            
           # raise e
            
            error_message = "function is invalid, check the usage of api and check if the object or navigation point exists."
            print(error_message)
            feedback = {
                "env_feedback" : error_message, 
                'task_success': 0.0, 
                'task_progress': 0.0
            }
            image = self.render() # in most of cases!
            
            score = 0
            done =False
            
        truncated = done
            
        return image, score, done, truncated, feedback
    
    
    def reset(self) -> tuple:
        '''
        return: feedback, observation
        feedback: string, your task
        observation: image (path or base64)
        '''
        self.obs = self.__preprocess_image(RealAPI.reset(video_duration=5)) # reset the environment
        
        score = 0
        done = False
        info = {
            "env_feedback": "Environment reset successfully.",
            "task_success": 0.0,
            "task_progress": 0.0,
            "instruction": self.task
        }
        
        return self.obs, score, done, info


