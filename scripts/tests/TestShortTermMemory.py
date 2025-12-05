from RHEP.Modules.Memories.ShortTermMemory import ShortTermMemory, BufferSummarizer, ShortTermMemoryAggregator
from RHEP.agent_utils import ModelConfig
from RHEP.Agents.MemoryAgent import Memory
import asyncio
from typing import List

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

async def stress_test(memories: List[ShortTermMemory], records: List[List[dict[str]]]):
    """使用 gather 的并发测试"""
  
    for step in range(len(records[0])):
        print(f"\n=== Step {step} ===")
        
        # 并发执行所有update（自动创建Task）
        update_results = await asyncio.gather(
            *( memory.update(record[step]) for memory, record in zip(memories, records) )
        )
        
        # 并发执行所有retrieve
        retrieved_data = await asyncio.gather(
            *(memory.retrieve(queries = "...") for memory in memories)
        )
        
        # 验证状态
        for i, (memory, data) in enumerate(zip(memories, retrieved_data)):
            print(f"Memory {i} (cap={memory.max_capacity-1}):")
            print(f"  Update triggered summary: {update_results[i]}")
            print(f"  Buffer size: {len(memory.memory_buffer)}")
            print(f"  Content: {data[:100]}...")
            
async def module_stress_test(test_memory : Memory, record: List[dict[str]]):
    """
    使用 gather 的并发测试
    """

    for step in range(len(record)):
        print(f"\n=== Step {step} ===")
        # 并发执行所有update（自动创建Task）
        update_results = await test_memory.update(record[step])
        
        # 并发执行所有retrieve
        retrieved_data = await test_memory.retrieve("...")
        # 验证状态
        for i, (memory, data) in enumerate(zip(test_memory.memory_list, retrieved_data)):
            print(f"Memory {i} (cap={memory.max_capacity-1}):")
            print(f"  Update triggered summary: {update_results[i]}")
            print(f"  Buffer size: {len(memory.memory_buffer)}")
        
        print(f"result: {retrieved_data['ShortTermMemory']}")
            
def prepare_records(record : list[str]):
    new_record = []
    for iteration in record:
        new_record.append(
            {
                "step_summary": iteration
            }
        )
        
    return new_record
    

if __name__ == "__main__":
    '''
    测试并行化能力
    '''
    config_72_vl_ali = ModelConfig(
        model = "qwen2.5-vl-72b-instruct",
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
        temperature = 0.6
    )

    summarizer = BufferSummarizer(model_config=config_72_vl_ali, template_path="./RHEP/templates/prompts/ShortTermMemory.prompt")

    aggretator = ShortTermMemoryAggregator()

    memory1 = ShortTermMemory(updater=summarizer, aggregator=aggretator, max_capacity = 2)
    memory2 = ShortTermMemory(updater=summarizer, aggregator=aggretator, max_capacity = 3)
    memory3 = ShortTermMemory(updater=summarizer, aggregator=aggretator, max_capacity = 2)
    memory4 = ShortTermMemory(updater=summarizer, aggregator=aggretator, max_capacity = 1)
    
    memories = [
        memory1,
        memory2,
        memory3,
        memory4
    ]
    
    # 测试数据（每个memory对应一个record列表）
    test_records = [
        prepare_records(Records_1),  # 对应memory[0]
        prepare_records(Records_2),  # 对应memory[1]
        prepare_records(Records_3),   # 对应memory[2]
        prepare_records(Records_4)
    ]
    
    # 运行测试
    asyncio.run(stress_test(memories, test_records))
    
    # test_memory = Memory([memory1])
    
    # asyncio.run(module_stress_test(test_memory, prepare_records(Records_1)))
    
    
