from os import truncate

from RHEP.BaseModules.BaseEnv import BaseEnv
from RHEP.Envs.MockBackend import MockBackend
from RHEP.APIs import HabitateAPI
from RHEP.APIs.APIprocesser import APIProcesser
from RHEP.Envs.EmbodiedBenchClient import EmbodiedEnvClient
from typing import Literal
from RHEP.env_utils import get_objects, HABITAT_ACTION_TYPES, HabitatValidEvalSets
from RHEP.agent_utils import save_image_from_base64
import logging

class HabitatEnv(BaseEnv):

    def __init__(
            self,
            start_epi_index : int,
            eval_set_index : int,
            base64_image = True,
            image_save_path = None,
            resolution = 500,
            down_sample_ratio = 1.0,
            recording = False,
            base_url="http://192.168.3.101",
            port=12435,
            function_filter_list=[]
        ):
        super().__init__(base64_image, image_save_path)
        
        self.action_types = HABITAT_ACTION_TYPES
        
        self.objects = None

        self.eval_set = HabitatValidEvalSets[eval_set_index]
        
        env_config = {
            "env_type" : "EB-Habitat",
            "eval_set" : self.eval_set,
            "exp_name" : f"{self.eval_set}_{start_epi_index}",
            "down_sample_ratio" : down_sample_ratio,
            "start_epi_index" : start_epi_index,
            "recording" : recording,
            "resolution" : resolution,
        }

        self.client = EmbodiedEnvClient(
            env_config = env_config,
            base_url = base_url,
            port=port,
        )

        self.actions = None
        self.api_processor = APIProcesser(api_file_path= HabitateAPI.__file__, function_filter_list = function_filter_list)


    def __preprocess_image(self, image_base64):
        '''
            save and converter image to base64
        '''
        if self.base64_image:
            self.obs_img = image_base64
            return image_base64
        else:
            if self.image_save_path == None:
                raise ValueError("If you need to save image, you have to provide image saving path!!!")
            image_name = save_image_from_base64(image_base64, self.image_save_path)
            self.obs_img = image_name

            return image_name

    def render(self) -> bytes|str:
        image_base64 = self.client.render()
        return self.__preprocess_image(image_base64)
    
    def __action_to_dict(self, actions : list[str]) -> dict[int]:
        '''
        将 Actions 整理成一个查询 hashmap。key 是名称，value 是对应的值
        '''
        action_dict = {}
        for i, action in enumerate(actions):
            action_dict[action.casefold()] = i # 注意 casefold 处理一下，避免大小写导致的问题
        
        return action_dict

    def step(self, fn_call : str, subgoal : str = None) -> tuple:
        '''
        return: feedback, observation
        feedback: string
        observation: image (path or base64)

        feedback
        {
            'num_steps': int,
            'was_prev_action_invalid': bool,
            'predicate_task_success': bool,
            'lang_goal': 'Moveoneofthepearitemstotheindicatedsofa.',
            'task_progress': 0.25,
            'subgoal_reward': 0.0,
            'num_invalid_actions': int,
            'action': 'pick_pear(robot_0)',
            'env_feedback': 'Lastactionisinvalid.Robotcannotpickanyobjectwhenholdingsomething.Pleaseplacetheobjectbeforepickingsomething.',
            'env_step': int,
            'episode_elapsed_seconds': [
                0.46830248832702637
            ],
            'action_id': a num in from 0 to skill's lenth,
            'action_description': 'pickupthepear',
            'reasoning': '',
            'instruction': 'Moveoneofthepearitemstotheindicatedsofa.',
            'last_action_success': 0.0,
            'task_success': False,
        }
        '''

        try:
            instruction_string : str = eval(f"HabitateAPI.{fn_call}")
            instruction_string = instruction_string.casefold()

            try:
                instruction_id = self.actions[instruction_string]
            except:
                raise ValueError(f"{instruction_string} is not in the list")
            
            obs, score, done, feedback = self.client.step(instruction_id)
            
            image = self.__preprocess_image(obs)
            
        except:
            # handle error
            error_message = "The action is not valid"
            print(error_message)
            feedback = feedback = {
                "env_feedback" : error_message, 
                'task_success': 0.0, 
                'task_progress': 0.0
            }
            image = self.render() # in most of cases!
            image = self.__preprocess_image(obs) # 也要处理！

            score = 0
            done = False
        
        truncated = done
        
        return image, score, done, truncated, feedback

    def reset(self) -> tuple:
        '''
        return: feedback, observation
        feedback: string, your task
        observation: image (path or base64)
        '''
        obs, score, done, info = self.client.reset()
        self.actions = self.__action_to_dict(info["skill_set"])
        
        self.objects = get_objects(self.action_types, info["skill_set"])
        
        logging.debug(f"actions: {info}")
        return obs, score, done, info

    def close(self) -> dict[str, bool]:
        '''
        return: ok
        ok: bool, whether the session is closed successfully
        '''
        return self.client.close()
