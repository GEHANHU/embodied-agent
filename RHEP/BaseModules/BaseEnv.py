import gymnasium as gym
from RHEP.APIs.APIprocesser import APIProcesser # API processor 换到 Env 里面，这样好控制

class BaseEnv(gym.Env):
    '''
    This env is a bridge from Robotic to our Agent
    '''
    def __init__(
            self,
            base64_image : bool = True,
            image_save_path : str = None, 
        ) -> None:
        super().__init__()
        self.base64_image = base64_image
        self.image_save_path = image_save_path
        self.obs_img = None # store the newest observation image (in base64) 
        self.api_processor : APIProcesser = None
        self.task : str = ""
    

    def render(self, subgoal : str = None) -> str:
        '''
        get the observation
        '''
        raise NotImplementedError("Please implement get observation (render) method!")

    def step(self, **kwargs) -> tuple:
        '''
        input: action and additional information
        output: image/video & information
        '''
        raise NotImplementedError("Please implement step method!")
    
    def reset(self) -> tuple:
        '''
        return: feedback, observation
        feedback: string, your task
        observation: image (path or base64)
        '''
        raise NotImplementedError("Please implement reset method")
        
            