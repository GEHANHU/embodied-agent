from langchain_openai import ChatOpenAI
import asyncio
import yaml
from RHEP.agent_utils import ModelConfig, image_to_base64
from typing import (
    List,
    Dict,
    Tuple,
    Optional,
    Any,
    Literal
)
from functools import partial

from RHEP.agent_utils import decode_md
SEED = 1024

'''
## 输入的params:
dictionary, eg:
{
    "Memory": ...
}
'''

'''
## Prompt 结构:
<system>
SYSTEM_PROMPT
</system>

<user>
Memory: # 这个会被保留
{{Memory}} # 这个会被替换为 Memory 变量 （如果传入变量名称找不到就会报错）
</user>
'''

'''
Image input
'''

import re
from RHEP.agent_utils import extract_tag_content


    
def replace_match(
        match: re.Match, 
        params: Dict[str, str]
    ) -> str:
    """
    替换匹配到的 {{param}} 占位符为 params 字典中对应的值。

    参数:
    match (re.Match): 正则表达式匹配对象。
    params (Dict[str, str]): 替换值的字典，键对应占位符名称。

    返回:
    str: 替换后的字符串。

    异常:
    KeyError: 如果参数名称在 params 字典中不存在，则抛出错误。
    """
    param_name = match.group(1)  # 提取参数名称
    if param_name in params:
        return str(params[param_name])  # 返回对应的值
    else:
        return "None"  # 如果参数不存在或者为空，返回 "None"
    
'''
利用 partial 可以对函数进行预填充参数，用于在call back function中传参
'''
def template_preprocess(template: str, params: Dict[str, str]) -> str:
    """
    删除不存在的 match position
    """
    # 定义正则表达式模式，用于匹配 {{param}} 占位符
    pattern = re.compile(r'\{\{(\w+)\}\}')
    segments = []
    last_end = 0
    # 先 match 一次，删掉所有没在 params 里面的 template
    for match_pattern in pattern.finditer(template):
        # 如果当前占位符存在且不为空
        replacement = replace_match(match_pattern, params)

        # 如果有有效的替换内容，则保留该部分
        if replacement != "None":
            segments.append(template[last_end:match_pattern.end()])
        else:
            # 如果占位符无效，但已经遇到有效的占位符，则删除该部分
            pass

        last_end = match_pattern.end()

    # 将所有保留的部分拼接起来
    if len(segments) > 0:
        result = ''.join(segments)
    else:
        result = None # 没有合法输出
        
    return result # 返回过滤后的template

def render_template(template: str, params: Dict[str, str]) -> str:
    """
    替换模板中的 {{param}} 占位符为 params 字典中对应的值。

    参数:
    template (str): 包含模板占位符的字符串。
    params (Dict[str, str]): 包含替换值的字典，键对应占位符名称。

    返回:
    str: 替换后的字符串。

    异常:
    KeyError: 如果模板中的占位符在 params 字典中找不到对应的键，则抛出错误。
    """
    # 定义正则表达式模式，用于匹配 {{param}} 占位符
    processed_template = template_preprocess(template, params)
    pattern = re.compile(r'\{\{(\w+)\}\}')

    # 使用 partial 将 params 传递给 replace_match 函数
    replacement_function = partial(replace_match, params=params) # **预填充 params，这是回调函数传参的方法**

    # 使用 re.sub 进行替换
    if processed_template != None:
        result = pattern.sub(replacement_function, processed_template)
    else:
        result = "Please responed based on provided Image/Video." # 如果没有默认只依靠 Image/Vedio 进行处理

    return result

class GeneralAgent:
    
    def __init__(
            self,
            model_config : ModelConfig,
            template_path : str,
        ) -> None:
            with open(template_path, "r")as fp:
                self.template = fp.read()
            
            self.client = ChatOpenAI(
                api_key = model_config.api_key,
                model = model_config.model,
                base_url = model_config.base_url,
                temperature = model_config.temperature,
                top_p = model_config.top_p,
                max_tokens = model_config.max_tokens,
                seed = model_config.seed
            )
            

    def create_completion(
        self,
        params : Dict[str, Any] = None,
        image_paths : List = None,
        base64_image : bool = True,
        image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
    ) -> Tuple:
        """
        Create a completion from messages in text (and potentially also encoded images).
        - If image path is None, then it is a LLM mode Agent
        - If you provide image_path, then it is a VLM mode Agent
        - base64_image is True then the image_path is just the base64 string
        - base64_image is False then the image_path must be a valid path toward were the image save
        """
        
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        
        prompt = self.assemble_prompt(params, image_paths, base64_image, image_type)
        return self.client.invoke(prompt).content
    
    def assemble_prompt(
            self, 
            params: Dict[str, Any] = None,
            image_paths : List = None,
            base64_image : bool = True,
            image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
        ) -> List[Dict[str, Any]]:
        '''
        fill in the prompt
        - image_paths: a list of image path that need to provide to the VLM
        '''
        if image_paths == None:
            system_prompt = extract_tag_content(self.template, "system")
            user_prompt_template = extract_tag_content(self.template, "user")

            user_prompt = render_template(user_prompt_template, params)
            
            input_info = [
                {
                    "role" : "system",
                    "content" : system_prompt
                },
                {
                    "role" : "user",
                    "content" : user_prompt
                }
            ]
            
        else:
            system_prompt = extract_tag_content(self.template, "system")
            user_prompt_template = extract_tag_content(self.template, "user")

            user_prompt = render_template(user_prompt_template, params)
            
            if not base64_image:
                images = [image_to_base64(image_path) for image_path in image_paths] # read images
            else:
                images = image_paths # directly load if path is just base64 string
            
            input_info = [
                {
                    "role" : "system",
                    "content" : system_prompt
                },
                {
                    "role" : "user",
                    "content" : [
                        {"type" : "text", "text" : user_prompt},
                    ]
                }
            ]
            
            # add images
            for image in images:
                if image_type != "mp4": # 不是视频
                    image_formatted = {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{image_type};base64,{image}"
                        }
                    }
                else:
                    image_formatted = {
                        "type": "video_url",
                        "video_url": {
                            "url": f"data:video/{image_type};base64,{image}"
                        }
                    }
                    
                input_info[-1]["content"].append(image_formatted)  # 追加字典而非元组
                    
                
        return input_info

class GeneralAsyncAgent(GeneralAgent):
    
    def __init__(
            self,
            model_config : ModelConfig,
            template_path : str,
        ) -> None:
            super().__init__(model_config, template_path)
            

    async def async_create_completion(
        self,
        params : Dict[str, Any] = None,
        image_paths : list|str = None,
        base64_image : bool = True,
        image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
    ) -> str:
        """
        Create a completion from messages in text (and potentially also encoded images).
        - If image path is None, then it is a LLM mode Agent
        - If you provide image_path, then it is a VLM mode Agent
        - base64_image is True then the image_path is just the base64 string
        - base64_image is False then the image_path must be a valid path toward were the image save
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]
            
        prompt = self.assemble_prompt(params, image_paths, base64_image, image_type)
        contents =  await self.client.ainvoke(prompt)
        return contents.content