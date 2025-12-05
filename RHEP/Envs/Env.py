from RHEP.BaseModules.BaseEnv import BaseEnv
from RHEP.Envs.MockBackend import MockBackend
from RHEP.APIs import API
from RHEP.agent_utils import save_image_from_base64, merge_images_horizontally
class BridgeEnv(BaseEnv):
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
        self.backend = MockBackend()
        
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
            image_name = save_image_from_base64(image_base64, self.image_save_path)
            self.obs_img = image_name

            return image_name

    def render(self) -> bytes|str:
        
        image_base64 = self.backend.render()
        
        return self.__preprocess_image(image_base64)

    def step(self, fn_call : str, subgoal : str = None) -> tuple:
        '''
        return: feedback, observation
        feedback: string
        observation: image (path or base64)
        '''
        try:
            feedback = eval(f"API.{fn_call}")
            image = self.render()
        except:
            # handle error
            error_message = "The action is not valid"
            print(error_message)
            feedback = error_message
            image = self.render() # in most of cases!
            
        score = 0
        done =False
        truncated = False
        
        return image, score, done, truncated, {"env_feedback": feedback}
    
    def reset(self) -> tuple:
        '''
        return: feedback, observation
        feedback: string, your task
        observation: image (path or base64)
        '''
        self.backend.reset()
        return self.render(), {"feedback": " "}
        
            


            

            