from langchain_openai import ChatOpenAI
import json
from RHEP import agent_utils
from RHEP.BaseModules.agent_general import GeneralAsyncAgent, GeneralAgent
from typing import Dict, Any, Literal

class QuestionAnswer(GeneralAgent):
        
    def ask(
        self,
        params : Dict[str, Any] = None,
        image_paths : list|str = None,
        base64_image : bool = True,
        image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
    ) -> str:
        '''
        Create sub-graph for each iterations
        '''
        summary = self.create_completion(params, image_paths, base64_image, image_type)
        return summary