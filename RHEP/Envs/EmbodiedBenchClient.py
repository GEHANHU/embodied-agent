import requests
from typing import Any, Tuple
from PIL import Image
import io, base64


class EmbodiedEnvClient:
    """
    一个用于与远程具身环境交互的客户端。

    属性:
        base_url (str): 远程服务器的基础地址（含端口）。
        session_id (str): 当前会话的唯一标识符。
        step_num (int): 已执行的步数计数器。
        current_image (str): 当前观察到的图像数据（base64 编码）。
    """

    def __init__(
        self,
        env_config: dict,
        base_url: str = "http://192.168.3.101",
        port=12435
    ):
        """
        初始化客户端并连接远程环境。

        参数:
            env_config (dict): 环境配置参数，如任务类型、场景等。
            base_url (str): 服务器基础 URL（不含端口）。
            port (int): 服务器监听的端口号。
        """
        self.base_url = f"{base_url}:{port}".rstrip("/")
        r = requests.post(f"{self.base_url}/env/init", json=env_config, timeout=300)
        r.raise_for_status()
        self.session_id = r.json()["session_id"]
        self.step_num = -1
        self.current_image = None

    def reset(self):
        """
        重置当前环境到初始状态。

        返回:
            - Tuple[str, float, bool, dict]: 包含初始观测、得分、是否结束、附加信息的元组。
            - 注意观测是 base64，请你处理
        """
        self.step_num = 0
        r = requests.post(f"{self.base_url}/env/reset", json={"session_id": self.session_id}, timeout=300)
        r.raise_for_status()
        payload = r.json()
        obs, score, done, info = payload["observation"], payload["score"], payload["done"], payload["info"]
        
        self.current_image = obs # 记录，用于render
        
        return obs, score, done, info

    def step(self, action: Any):
        """
        执行一个动作，并获取环境返回的下一个状态。

        参数:
            action (Any): 要执行的动作，通常是一个字典或字符串。

        返回:
            - Tuple[str, float, bool, dict]: 包含新观测、奖励得分、是否结束、附加信息的元组。
            - 注意观测是 base64，请你处理
        """
        self.step_num += 1
        r = requests.post(
            f"{self.base_url}/env/step",
            json={"session_id": self.session_id, "action": action},
            timeout=120,
        )
        r.raise_for_status()
        payload = r.json()
        obs, score, done, info = payload["observation"], payload["score"], payload["done"], payload["info"]
        
        self.current_image = obs # 记录，用于render 
        
        return obs, score, done, info

    def render(self):
        """
        获取当前环境渲染的图像。

        返回:
            PIL.Image.Image: 当前帧的图像对象。

        抛出:
            ValueError: 如果尚未开始环境或没有可用图像。
        """
        if self.step_num < 0 or not self.current_image:
            raise ValueError("render nothing .. ")
        img = self.current_image
        return img

    def close(self):
        """
        关闭当前会话，释放远程资源。
        """
        try:
            requests.post(f"{self.base_url}/env/close", json={"session_id": self.session_id}, timeout=10)
        finally:
            self.session_id = None

    # for context-manager support
    def __enter__(self):
        """
        支持使用 with 语句进入上下文。
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        支持使用 with 语句退出上下文，并自动关闭连接。
        """
        self.close()