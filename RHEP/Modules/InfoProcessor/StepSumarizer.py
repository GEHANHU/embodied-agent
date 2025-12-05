from langchain_openai import ChatOpenAI
import json
from RHEP import agent_utils
from RHEP.BaseModules.agent_general import GeneralAsyncAgent

class StepSumGenerator(GeneralAsyncAgent):
        
    async def get_summary(
        self,
        params : str
    ) -> str:
        '''
        Create sub-graph for each iterations
        '''
        summary = await self.async_create_completion(params)
        return summary