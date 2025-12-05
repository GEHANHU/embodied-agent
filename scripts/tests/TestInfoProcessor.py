from RHEP.Agents.InformationProcess import InfoProcessor
from RHEP.agent_utils import ModelConfig, image_to_base64
import asyncio

Records_1 = [
    "I am in a Dining Hall, I can see a table, a plate, a chair",
    "I go to the table, see a plate, a cup and a bottol",
    "I pick up the bottol, it is red",
    "I put down the bottol as it is not relevent to my goal",
    "I go to the chair, there are some flower on it"
]


config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0.6
)

infoprocessor = InfoProcessor(
    step_summarizer_config = config_72_vl_ali,
    query_generator_config = config_72_vl_ali,
    step_summarizer_prompt = "./RHEP/templates/prompts/StepSumGenerator.prompt",
    query_generator_prompt = "./RHEP/templates/prompts/QueryGenerator.prompt"
)

image_path = image_to_base64("./images/fig1.jpg")

query_params = {
    "task": "give me two apple",
    "time": "2025-04-17 (Thursday) 13:57 (Afternoon)"
}

step_sum_params = {
    
}


summary, queries = asyncio.run(
    infoprocessor.generate_infos(
        query_params = query_params,
        step_sum_params = step_sum_params,
        image_paths = image_path
    )
)

print(summary)

print("/////////////////")

for query in queries:
    print("- " + query)
    print()


