from RHEP.Agents.ACAgent import ActorCritic
from RHEP.agent_utils import ModelConfig
import asyncio
from RHEP.agent_utils import image_to_base64


config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0.6
)

actor_prompt = "./RHEP/templates/prompts/Planner.prompt"

critic_prompt = "./RHEP/templates/prompts/Critic.prompt"


async def main(AC_list, params, img_path):
    
    function_calls = [
        ac.execute(
            AC = AC,
            params=params,
            image_paths=image_path
        ) for ac, AC, params, image_path in zip(acs, AC_list, [params for _ in range(len(acs))], [img_path for _ in range(len(acs))])
    ]
    
    results = await asyncio.gather(*function_calls) # 并发执行
    
    for i, result in enumerate(results):
        
        print("///////////////////////////")
        print(f"entity {i}")
        print("***************************")
        print(f"result {i}: {result[0]}")
        print(f"result {i}: {result[1]}")
        print(f"result {i}: {result[2]}")
        print(f"result {i}: {result[3]}")
        print(f"result {i}: {result[4]}")
        print("///////////////////////////")

size = 4

acs = [
    ActorCritic(
        actor_config = config_72_vl_ali,
        critic_config = config_72_vl_ali,
        actor_prompt_path = actor_prompt,
        critic_prompt_path = critic_prompt
    ) for _ in range(size)
]
    
AC_list = [
    "actor",
    "actor",
    "critic",
    "critic"
] 

params = {

}

image_path = image_to_base64("./images/fig1.jpg")

asyncio.run(main(AC_list, params, img_path=image_path))
    
    
    