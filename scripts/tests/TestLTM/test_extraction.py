from RHEP.Modules.Memories.LTM.LongTermMem import Extractor
from RHEP.agent_utils import ModelConfig
import asyncio

Records_1 = [
    "I am in a Dining Hall, I can see a table, a plate, a chair",
    "I go to the table, see a plate, a cup and a bottol",
    "I pick up the bottol, it is red",
    "I put down the bottol as it is not relevent to my goal",
    "I go to the chair, there are some flower on it"
]

Records_2 = [
    "I am in the Living Room, I can see a sofa, a TV, and a coffee table",
    "I approach the coffee table, there is a remote control and a magazine on it",
    "I pick up the remote control, it has 3 buttons and feels lightweight",
    "I press the power button on the remote control, the TV turns on",
    "I put down the remote as my goal is to find reading materials",
]

Records_3 = [
    "I enter the Kitchen, observing a refrigerator, stove, and countertop",
    "I open the refrigerator, finding milk, eggs, and vegetables inside",
    "I pick up the milk carton to check its expiration date",
    "The milk appears fresh so I place it back in the refrigerator",
    "I notice a recipe book on the counter that might help with my cooking task"
]

Records_4 = [
    "I start in the Garage, seeing tools, a car, and storage boxes",
    "I scan the tools on the wall, identifying a wrench and screwdriver",
    "My task requires a Phillips screwdriver so I pick one up",
    "I test the screwdriver on a nearby panel to ensure proper fit",
    "The tool works well so I keep it for my repair mission",
]

E1 = """In the last iteration, I searched for a ladle. The action was executed successfully,
    meaning I have located the ladle. Now, I need to proceed with rinsing it and moving
    it to the table. However, my current observation shows a sandy area with some
    water puddles, which might not be directly related to the task at hand. I will
    focus on the environmental feedback that confirms the ladle has been found and
    move forward with the next steps of the task.
    """

E2 = """ In the last iteration, I searched for a ladle. The action was executed successfully,
    meaning I located the ladle. Now, I observe that the ladle is on the countertop
    near a pot and some other kitchen items. My next step will be to pick up the ladle
    so I can rinse it off and move it to the table.
"""

E3 = """In the last iteration, I picked up the ladle. The action was executed successfully,
    meaning I now have the ladle in my grasp. Currently, I am facing a situation where
    I need to rinse off the ladle and then move it to the table. The environment around
    me includes a countertop with various items like a loaf of bread and a fork, but
    no visible sink or water source for rinsing yet.
"""

T1 = """Then, I executed the `find("CounterTop")` action, and the environmental feedback
confirms that it was successful. Now, I am facing a CounterTop where I can see
a loaf of bread, a green cutting board, a toaster, and a red tomato on the counter.
The oven with the black mug inside is no longer in my view. Since I have
successfully navigated to the CounterTop, I am ready for my next action.
"""

s1 = """ I need to locate the ladle, rinse it off, and then move it to the table."""

config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0.6
)

async def test_extraction():
    """
    测试提取器
    """
    print("Testing Extraction...")

    extractor = Extractor(model_config=config_72_vl_ali)
    
    # 测试数据

    recent_mem = '\n'.join(Records_4)
    summary = 'None'

    # 执行提取
    result = await extractor.async_create_completion(
        params={"input_string": E1, "recent_memories_list": '', "summary": s1},
        image_paths=None
    )
    
    # with open("scripts/tests/TestLTM/Task1.txt", "r") as f:
    #     task1 = f.read()
    #     result = await extractor.async_create_completion(
    #         params={"input_string": T1, "recent_memories_list": '', "summary": task1},
    #         image_paths=None
    #     )
    
    # 打印结果
    print("Extraction Result:\n", result)
    
    # assert isinstance(result, dict), "Result should be a dictionary."
    # assert "extracted_memory" in result, "Result should contain 'extracted_memory' key."

 


if __name__ == "__main__":
    asyncio.run(test_extraction())