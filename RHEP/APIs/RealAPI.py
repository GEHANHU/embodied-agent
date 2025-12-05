## pip3 install websocket-client
## pip3 install requests
import requests
import time
from websocket import create_connection
import logging
from RHEP.env_utils import COMPLETESIGNAL

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', filename='API.log')
'''
Test Time
'''
athena_url_1 = "http://192.168.1.187:1448" # 186
athena_url_2 = "http://127.0.0.1:8000"
tok4_url = "http://192.168.1.109:5000"

tok4_video_url = f"{tok4_url}/video"
vla_url = f"{tok4_url}/vla"
nav_target_dict = {
    "1": {"x": 0.0, "y": 0.0, "yaw": 0.0},
    "2": {"x": 0.0, "y": 0.0, "yaw": 0.0}

}

def start_recording(): ## need to be filtered
    """
    <Description>
    Start recording video from robot
    </Description>
    <Params>
    robot: operation robot (only dual arm robot support tap operation)
    </Params>
    """
    params = {
        "action": "start"
    }
    response = requests.get(tok4_video_url, json=params)
    if response.status_code != 200:
        logger.error(f"Failed to start video stream: network error {response.status_code}")
        raise ValueError("Failed to start video stream")
        return -1
        
    return 0

def stop_recording() -> str: ## need to be filtered
    """
    <Description>
    Stop recording video from robot
    </Description>
    <Params>
    robot: operation robot (only dual arm robot support tap operation)
    </Params>
    """
    params = {
        "action": "stop"
    }
    response = requests.get(tok4_video_url, json=params)
    if response.status_code != 200:
        logger.error(f"Failed to stop video stream: network error {response.status_code}")
        return -1
    data = response.json()
    if data.get("status") != "success":
        logger.error(f"Failed to stop video stream: {data.get('message', 'Unknown error')}")
        return -1
    return data.get("data") # return video base64 string


def reset(video_duration: float = 3.5) -> str:
    """
    <Description>
    Reset the robot and return the video
    </Description>
    <Params>
    robot: operation robot (only dual arm robot support tap operation)
    video_duration: the duration of the video to be recorded in seconds
    </Params>
    """
    if start_recording() != 0:
        return "Failed to start video recording"
    print("Recording Started")
    time.sleep(video_duration)
    print("Recording Ended")
    return stop_recording()["video_b64"]


def vla_operation(command) -> str:
    """
    <Description>
    Tap operation for robot
    </Description>
    <Params>
    robot: operation robot (only dual arm robot support tap operation)
    </Params>
    """

    params = {
        "cmd": "vla",
        "action": command
    }
    response = requests.get(vla_url, json=params)
    if response.status_code != 200:
        logger.error(f"Failed to send command: network error {response.status_code}")
        return "Failed to send command"
    data = response.json()
    if data.get("status") != "success":
        logger.error(f"Failed to send command: {data.get('message', 'Unknown error')}")
    vla_data = data.get("data")
    return vla_data.get("video_b64", "Command executed successfully"), ""

    


        

def navigate_to(navigation_point) -> str:
    """
    <Description>
    Navigate to a point. e.g., `navigate_to(navigation_point = "infront of refrigerator")`
    </Description>
    <Params>
    navigation_point: A string, the name of the navigate point you want to goto (must be points in the interactive object list!)
    </Params>
    """

    if start_recording() != 0:
        logger.error(f"Failed to start video stream: network error")
        return "Failed to start video recording"
    # parse the navigation point
    
    params = {
        "target_name": navigation_point,
    }
    nav_url = f"{athena_url_2}/api/navigation/navigate"
    response = requests.post(nav_url, json = params)
    
    if not response.json().get('action_id'):
        return reset(5), "navigation action failed: navigate point dose not exist! Please sellect from possible navigation point list!"
    
    nav_url_state = f"{athena_url_2}/api/navigation/status/{response.json().get('action_id')}"
    
    response = requests.get(nav_url_state)
    
    
    if response.status_code == 200:
        j_data = response.json()
        action_id = j_data.get("action_id") 
        
    
        
        get_state_url = f"{athena_url_1}/api/core/motion/v1/actions/{action_id}"
        start_time = time.time()
        while abs(time.time() - start_time) < 10:
            time.sleep(1)
            response = requests.get(get_state_url)
            
            
            #print(response.status_code)
            
            if response.status_code == 200:
                start_time = time.time()
                j_data = response.json()
                state = j_data.get("state")
                if state.get("status") == 4:
                    #if state.get("result") == 1:
                    logger.info(f"navigate to {navigation_point} success")
                    break
                
                elif state.get("status") == 1:
                    logger.info(f"navigating to {navigation_point}")
                else:
                    logger.warn(f"navigate maybe not start")
            else:
                logger.warning(f"Failed to get navigation state: {response.status_code}")

    else:
        logger.error(f"Failed to navigate: {response.status_code}")
    return stop_recording()["video_b64"], ""




def pick_up(object) -> str:
    """
    <Description>
    Pick up the object (in your hand). Only valid if the robot is close to the object, not holding another object.
    - You can only pick up a object that you can directly see!!!!!
    - If you can not see the target object, the pick up action is invalid!
    </Description>
    <Params>
    object: An object you want to pick up. 
    </Params>
    """
    
    return vla_operation(f"pick up the {object}")


def put_down_to(object) -> str:
    """
    <Description>
    put done the object in your hands on the receptacle object.
    Notice:
    To put down object in/on an receptacle object. eg. put_down_to(object = "sink")
    <Params>
    object: A string, the name of the receptacle object you want to put down to.
    </Params>
    """
    return vla_operation(f"put down the object in hand to {object}")


def open(object) -> str:
    """
    <Description>
    Open a closed receptacle. Only valid if the receptacle is closed and the robot is close to the receptacle.
    </Description>
    <Params>
    object: A string, the name of the receptacle you want to open.
    </Params>
    """
    return vla_operation(f"open the {object}")

def close(object) -> str:
    """
    <Description>
    Close an open receptacle. Only valid if the receptacle is open and the robot is close to the receptacle.
    </Description>
    <Params>
    object: A string, the name of the receptacle you want to close.
    </Params>
    """
    return vla_operation(f"close the {object}")

def turn_on(object) -> str:
    """
    <Description>
    Turn on an object. Only valid if the object is turned off and the robot is close to the object.
    </Description>
    <Params>
    object: A string, the name of the object you want to turn on.
    </Params>
    """
    obs, feedback =  vla_operation(f"turn on the {object}")
    
    return obs, f"action success, you turn on the {object}"

def turn_off(object) -> str:
    """
    <Description>
    Turn off an object. Only valid if the object is turned on and the robot is close to the object.
    </Description>
    <Params>
    object: A string, the name of the object you want to turn off.
    </Params>
    """
    obs, feedback =  vla_operation(f"turn off the {object}")
    
    return obs, f"action success, you turn off the {object}"


def ask(question) -> str:
    """
    <Description>
    Ask a question about the environment. You can ask whatever you are interested in. It will give you the answer based on current observation and your memory.
    eg: ask(question = "What is in the trash can?")
    </Description>
    <Params>
    question: The question you wants to ask. This is a natural language string
    </Params>
    """
    return question




def task_completed() -> str:
    """
    <Description>
    Send single if you are sure that the task is completed. 
    </Description>
    <Params>
    NO PARAMATER
    </Params>
    """

    return COMPLETESIGNAL, ""

import base64
import time
from moviepy import VideoFileClip, concatenate_videoclips
from tempfile import TemporaryDirectory
import builtins
import os
import datetime

def save_videos_sequentially(video_list, output_dir="conbined"):
    """
    将视频列表按顺序保存为单独的文件，文件名格式：时间戳-序号.mp4
    :param video_list: Base64编码的视频列表
    :param output_dir: 输出目录（默认为当前目录下的videos文件夹）
    :return: 保存的所有文件路径列表
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取当前时间的精确时间戳（包含毫秒）
    base_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    
    saved_files = []
    
    for i, video_base64 in enumerate(video_list):
        # 生成文件名：基本时间戳 + 序列号
        filename = f"{base_timestamp}-{i}.mp4"
        filepath = os.path.join(output_dir, filename)
        
        # 写入视频文件
        with builtins.open(filepath, "wb") as f:
            f.write(base64.b64decode(video_base64))
        
        saved_files.append(filepath)
        
        # 记录保存信息
        print(f"已保存: {filename} ({len(video_base64)} bytes)")
    
    return saved_files

if __name__ == "__main__":
    # Example usage
    
    video_list = []
    
    '''
    video, _ = navigate_to('oven')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = open('oven')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = pick_up('banana')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = navigate_to('kitchen_counter')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = put_down_to('basket')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = pick_up('basket')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = put_down_to('sink')
    video_list.append(video)
    '''
    
    #video, _ = navigate_to('mid_desk')
    #video_list.append(video)
    #time.sleep(5)
    
    #video, _ = put_down_to('sink')
    #video_list.append(video)
    #time.sleep(5)
    
    
    #video, _ = pick_up('banana')
    #video_list.append(video)
    #time.sleep(5)
    '''
    video, _ = navigate_to('left_desk')
    video_list.append(video)
    video, _ = pick_up('banana')
    video_list.append(video)
    video, _ = navigate_to('kitchen_counter')
    video_list.append(video)
    video, _ = put_down_to('basket')
    video_list.append(video)
    video, _ = navigate_to('mid_desk')
    video_list.append(video)
    video, _ = pick_up('banana')
    video_list.append(video)
    video, _ = navigate_to('kitchen_counter')
    video_list.append(video)
    video, _ = put_down_to('basket')
    video_list.append(video)
    video, _ = pick_up('paper_ball')
    video_list.append(video)
    '''
    video, _ = put_down_to('basket')
    video_list.append(video)
    video, _ = pick_up('basket')
    video_list.append(video)
    video, _ = put_down_to('sink')
    video_list.append(video)
    #video_list.append(video)
    #time.sleep(5)
    
    '''
    video, _ = put_down_to('basket')
    video_list.append(video)
    time.sleep(5)
    
    
    video, _ = pick_up('paper ball')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = put_down_to('basket')
    video_list.append(video)
    time.sleep(5)
    
    
    video, _ = pick_up('gum box')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = put_down_to('basket')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = pick_up('basket')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = navigate_to('sink')
    video_list.append(video)
    time.sleep(5)
    
    video, _ = put_down_to('sink')
    video_list.append(video)
    time.sleep(5)
    '''
    
    
    # 使用示例（与原始代码对接）

    # 示例路径（Windows/Linux/macOS通用格式）
    output_path = "./combined.mp4"  # 替换为你的实际输出路径

    save_videos_sequentially(video_list, output_path)
    print(f"视频已保存至 {output_path}")
    


    
