## 虚拟 Backend
import base64
from RHEP.agent_utils import image_to_base64

class MockBackend:
    def __init__(self):
        pass
    
    def render(self):
        return image_to_base64("./images/fig1.jpg")
    
    def reset(self):
        return {"info": "RESET SUCCESS"}