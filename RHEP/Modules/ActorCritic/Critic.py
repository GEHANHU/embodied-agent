from langchain_openai import ChatOpenAI
import yaml
from RHEP import agent_utils
from RHEP.agent_utils import yaml_decoder, decode_cot
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from typing import Dict, Any, List, Literal
import re
import logging

def clean_yaml_text(text):
    """
    清洗YAML文本：
    1. 保留行首（可能带空格）的'Feedback:'和'Action Suitability:'键的冒号
    2. 替换所有其他位置的冒号为分号（;）
    3. 使用正则表达式精确匹配键名，避免误替换
    """
    # 匹配行首的键（允许空格，键名固定）
    pattern = re.compile(
        r'^\s*(Feedback\s*:|Action\s+Suitability\s*:)',
        flags=re.MULTILINE
    )
    
    skip_indices = set()
    # 找到所有键名后的冒号位置（保留这些冒号）
    for match in pattern.finditer(text):
        start, end = match.span()
        # 冒号在匹配字符串的最后一位
        colon_index = end - 1
        skip_indices.add(colon_index)
    
    # 替换其他所有冒号
    cleaned_chars = []
    for i, char in enumerate(text):
        if char == ':':
            cleaned_chars.append(':' if i in skip_indices else ';')
        else:
            cleaned_chars.append(char)
    
    return ''.join(cleaned_chars)
class Critic(GeneralAsyncAgent):
    '''
    critic is used to check if there is some error in execution.
    '''
            
    async def get_feed_back(
            self, 
            params : Dict[str, Any] = None,
            image_paths : list|str = None,
            base64_image : bool = True,
            image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
        ) -> dict:
        '''
        params:
        {
            "goal": Actor's goal
            "history" : You have done
            "relationships" : Spatio memory
            "observation" : what you see
            "possible_actions" : possible actions
            "action": Actor's perposed action
        }
        '''
        return_str = await self.async_create_completion(params, image_paths, base64_image, image_type)
        try:
            yaml_str = yaml_decoder(return_str)
            yaml_str = clean_yaml_text(yaml_str)
            CoT = decode_cot(return_str)
        except:
            yaml_str = return_str # 有可能不听话，直接输出
            yaml_str = clean_yaml_text(yaml_str)
            CoT = ""
        
        load_dict =  yaml.safe_load(yaml_str)
        
        logging.info(f"\n##### \n{yaml_str}\n #####\n")
        
        return bool(load_dict["Action Suitability"]), load_dict["Feedback"], params, CoT, return_str