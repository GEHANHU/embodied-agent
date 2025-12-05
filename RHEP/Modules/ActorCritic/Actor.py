from langchain_openai import ChatOpenAI
import yaml
from RHEP.agent_utils import yaml_decoder, decode_cot
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from typing import Dict, Any, List, Literal
class Actor(GeneralAsyncAgent):
    '''
    Actor is to generate subgoal and movement sequence to achieve it
    '''    
    async def get_plan(
            self, 
            params : Dict[str, Any] = None,
            image_paths : list|str = None,
            base64_image : bool = True,
            image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
        ) -> tuple:
        '''
        return: subgoal, plan, prompt, returned string
        '''
        return_str = await self.async_create_completion(params, image_paths, base64_image, image_type)
        try:
            yaml_str = yaml_decoder(return_str)
            CoT = decode_cot(return_str)
        except:
            yaml_str = return_str # 有可能不听话，直接输出
            CoT = ''
        
        load_dict =  yaml.safe_load(yaml_str)
        
        return load_dict["Subgoal"], list(load_dict["Action Plan"]), params, CoT, return_str