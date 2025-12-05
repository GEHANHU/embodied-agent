'''
TODO: 这是完整的 Planner Critic 模块
在这个模块中，单个 Agent 同一时刻只可能有一个 LLM 推理。所以 `Agent` 模块内部的操作是并行的！
'''

from RHEP.Modules.ActorCritic.Actor import Actor
from RHEP.Modules.ActorCritic.Critic import Critic
from typing import Literal, Any
from RHEP.agent_utils import ModelConfig

class ActorCritic:
    
    def __init__(
            self,
            actor_config : ModelConfig,
            critic_config : ModelConfig,
            actor_prompt_path : str,
            critic_prompt_path : str
        ) -> None:
        
        self.actor = Actor(actor_config, actor_prompt_path)
        self.critic = Critic(critic_config, critic_prompt_path)
    
    async def execute(
            self, 
            AC: Literal['actor', 'critic'],
            params : dict[str, Any] = None,
            image_paths : list|str = None,
            base64_image : bool = True,
            image_type : Literal["jpeg", "png", "webp", "gif"] = "jpeg"
        ) -> tuple:
        '''
        每一次执行可以是Actor 也可以是critic。Actor规划后第一步critic并不会执行。所以每次只有一个agent在被调用
        '''
        if AC == "actor":
            return await self.actor.get_plan(params, image_paths, base64_image, image_type)
        elif AC == "critic":
            return await self.critic.get_feed_back(params, image_paths, base64_image, image_type)
        else:
            raise ValueError(f"Only actor and critic are accepted as \"AC\" paramater. Current paramater value: {AC}")