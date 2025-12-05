import re
from langchain_openai.embeddings import OpenAIEmbeddings
import os
import matplotlib.pyplot as plt
import networkx as nx
import plotly.graph_objs as go
from plotly.offline import plot
import base64
import hashlib
import logging
from io import BytesIO
from datetime import datetime
from PIL import Image

# Set work dir to root
current_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(current_path)
os.chdir(parent_path)

SEED = 1024

import re

def extract_function_name(func_call):
    """
    从函数调用字符串中提取函数名称
    
    参数:
        func_call (str): 函数调用字符串，如 'ask("abc")' 或 'answer(question_api=100)'
        
    返回:
        str: 提取出的函数名称，如 'ask' 或 'answer'
    """
    # 使用正则表达式匹配函数名
    # 匹配模式说明：
    # 1. (?:.*\.)? 匹配可能的类名前缀（如"self."），但不捕获
    # 2. ([a-zA-Z_][a-zA-Z0-9_]*) 捕获函数名（字母或下划线开头，后跟字母数字下划线）
    # 3. \s* 匹配可能的空格
    # 4. \( 匹配左括号
    match = re.match(r'(?:.*\.)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', func_call)
    
    if match:
        return match.group(1)
    else:
        raise ValueError("Invalid function call format: " + func_call)

# 读取图片方法
def image_to_base64(image_path):
    '''
    Read image to base64 format
    '''
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_tag_content(text: str, label: str) -> str:
    """
    提取第一个 <label> 和 </label> 标签之间的内容，并仅移除 <label> 后和 </label> 前的单个换行符。

    参数:
    text (str): 包含 <label> 和 </label> 标签的字符串。
    label (str): 标签名称，例如 'system'。

    返回:
    str: 标签之间的内容，已移除 <label> 后和 </label> 前的单个换行符。如果未找到标签，则返回空字符串。
    """
    # 构建正则表达式模式，匹配 <label> 后可能的换行符，捕获内容，然后 </label> 前可能的换行符
    pattern = rf'<{label}>\n?(.*?)\n?</{label}>'
    
    # 使用 re.DOTALL 使 . 匹配包括换行符在内的所有字符
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        content = match.group(1)
        # 仅移除开头和结尾的单个换行符
        content = content.lstrip('\n').rstrip('\n')
        return content
    else:
        return ''

def yaml_decoder(output : str) -> tuple:
        '''
        decode output of critic
        '''
        return decode_md(output, "YAML")[-1]
    
def decode_cot(text: str) -> str:
    """
    提取所有非代码块的CoT内容，并删除代码块前的"词语: "格式的行以及代码块本身
    
    Args:
        text: 原始文本内容
    
    Returns:
        合并后的自然语言文本（保留原始段落结构）
    """
    # 保存处理后的文本
    processed_text = text
    
    # 匹配"词语: "格式的行后跟着代码块的模式，并在替换时完全删除这两部分
    pattern = r'(\n|^)([^\n]*?:\s*)\n```.*?```'
    
    # 替换，删除代码块前的"词语: "行和代码块本身
    processed_text = re.sub(
        pattern,
        r'',
        processed_text,
        flags=re.DOTALL
    )
    
    # 匹配所有剩余的孤立代码块
    processed_text = re.sub(
        r'```.*?```',
        r'',
        processed_text,
        flags=re.DOTALL
    )
    
    # 分割并提取有效片段（按照连续空行分割）
    fragments = [
        segment.strip()
        for segment in re.split(
            r'\n\s*\n+',
            processed_text
        )
        if segment.strip()
    ]
    
    # 重新连接并保留换行符
    return '\n\n'.join(fragments)

def decode_md(
        output : str,
        code_type : str
    ) -> list[str]:
        '''
        ### Usage:
        This function is to decode markdown code format: eg: ```json  ``` 
        '''
        # Define a regex pattern to extract code blocks of a specific type
        pattern = rf'```(?:{code_type}\s*)?(.*?)\s*```'
        
        # Find all matches in the text
        matches = re.findall(pattern, output, re.DOTALL| re.IGNORECASE)
        
        # Return a list of all code blocks of the specified type
        return matches

def extract_all_code_blocks(text : str) -> list[str]:
    # Pattern to match text surrounded by triple backticks
    pattern = r'```(.*?)```'
    
    # Extract all non-overlapping matches of the pattern
    code_blocks = re.findall(pattern, text, flags=re.DOTALL)
    
    return code_blocks

def normalize_string(string : str) -> str:
    '''
    String to normalized format
    '''
    return string.strip().casefold()

class ModelConfig:
    def __init__(
        self,
        model : str,
        base_url : str,
        temperature=0.1,
        top_p=0.7,
        max_tokens = 4096,
        seed = SEED,
        api_key : str = " "
    ) -> None:
        '''
        config settings for model
        '''
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.seed = seed

class VectorDBConfig:
    def __init__(
        self,
        collection_name : str = "VectorBatabase",
        persist_directory : str = "./database/vectorDB",
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = persist_directory

def merge_images_horizontally(base64_image1, base64_image2):
    """
    将两个base64编码的图片水平合并成一个新的base64图片（JPEG格式）
    
    参数:
        base64_image1 (str): 第一个base64编码的图片（左侧）
        base64_image2 (str): 第二个base64编码的图片（右侧）
        
    返回:
        str: 合并后的base64编码JPEG图片，或错误信息字符串
    """
    try:
        # 解码base64字符串为图片数据
        img1_data = base64.b64decode(base64_image1)
        img2_data = base64.b64decode(base64_image2)
        
        # 打开图片并转换为RGB模式（兼容不同格式的输入）
        img1 = Image.open(BytesIO(img1_data)).convert('RGB')
        img2 = Image.open(BytesIO(img2_data)).convert('RGB')
        
        # 获取图片尺寸
        width1, height1 = img1.size
        width2, height2 = img2.size
        
        # 创建新画布（宽度求和，高度取最大值，白色背景）
        new_width = width1 + width2
        new_height = max(height1, height2)
        new_img = Image.new('RGB', (new_width, new_height), (255, 255, 255))  # 白色背景
        
        # 粘贴图片（垂直居中布局）
        new_img.paste(img1, (0, (new_height - height1) // 2))  # 左侧图片垂直居中
        new_img.paste(img2, (width1, (new_height - height2) // 2))  # 右侧图片垂直居中
        
        # 转换为JPEG格式并编码为base64
        buffered = BytesIO()
        new_img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode()
        
    except Exception as e:
        return f"Error: {str(e)}"

def generate_image_filename(base64_bytes, file_type : str = 'jpg'):
    # decode b64 image
    image_data = base64.b64decode(base64_bytes)
    
    file_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # jpg file
    file_name_with_extension = file_name + f'.{file_type}'
    
    return file_name_with_extension, image_data

def save_image_from_base64(base64_bytes, save_path, file_type: str = 'jpg') -> str:
    try:
        # Ensure save_path exists
        if not os.path.exists(save_path):
            logging.error(f"Save path does not exist: {save_path}")
            raise ValueError(f"Invalid save path: {save_path}")
        
        # Generate filename and image data
        file_name, image_data = generate_image_filename(base64_bytes, file_type=file_type)
        
        # Combine full file path
        full_path = os.path.join(save_path, file_name)
        
        # Write image to file
        with open(full_path, 'wb') as f:
            f.write(image_data)
        
        logging.info(f"Image saved to {full_path}")
        return full_path
    except Exception as e:
        logging.error(f"Error saving image from base64: {e}")
        raise ValueError(f"Error saving image from base64: {e}")
        

## Optional Model Config


config_72_ali = ModelConfig(
    model = "qwen2.5-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0.2
)

config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0.2
)
