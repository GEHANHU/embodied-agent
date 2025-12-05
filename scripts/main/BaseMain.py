from RHEP.Agents.ACAgent import ActorCritic
from RHEP.Agents.MemoryAgent import Memory
from RHEP.Agents.InformationProcess import InfoProcessor
from RHEP.Modules.Memories.ShortTermMemory import TemporalShortTermMemory, BufferSummarizer, TemporalShortTermMemoryAggregator
from RHEP.agent_utils import ModelConfig
import asyncio
from RHEP.Envs.Env import BaseEnv

class BaseMain:
    def __init__(
            self,
            
        ):
        pass
        
    
    
    async def run(self):
        '''
        1. 生成 query （第一步时略过）
        2. query出当前的 Belief （由所有 Memory 构成）
        3. 开始执行 Plan/critic 且开始更新 Memory
        4. Plan 第一步并不会被 Critic
        5. 从第二步开始每一步都会被 Critic
        6. Critic失败后会开始plan（此时Memory不会更新）
        7. 考虑 “思考记忆”。即将思考过程也加入Memory里面
        '''
        raise NotImplementedError("run() method not implemented in BaseMain class")