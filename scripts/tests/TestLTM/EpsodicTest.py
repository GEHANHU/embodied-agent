import RHEP.Modules.Memories.LTM.EpsodicMem as EM
from RHEP.agent_utils import ModelConfig, VectorDBConfig
from scripts.tests.TestLTM.semantic_checker import show_vectorstore_info
import asyncio
import os
import shutil
import logging

PersistantPTH = "scripts/tests/TestLTM/test_epsodic_memory_index"
FullTaskSum = "scripts/tests/TestLTM/full_task_sum.txt"

with open(FullTaskSum, "r", encoding="utf-8") as f:
    config2_task = {
        'task': 'Put a ovend tomato slice on the counter',
        'iterations': f.read().strip()
    }

config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0
)

EmbeddingConfig = ModelConfig(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    )
VectorStoreConfig = VectorDBConfig(
        collection_name="test_ep_mem",
        persist_directory=PersistantPTH
    )

aggregator = EM.EpisodicMemoryAggregator()
autobio_generator = EM.AutobioGenerator(model_config=config_72_vl_ali)

def tearDown():
    # Remove the testing local memory index created during tests
    if os.path.exists(PersistantPTH):
         if os.path.isdir(PersistantPTH):
            shutil.rmtree(PersistantPTH)
    else:
        os.remove(PersistantPTH)

async def test_update():
    """测试更新功能"""
    epsodic_mem = EM.EpisodicMemory(
        aggregator=aggregator,
        autobio_generator=autobio_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorStoreConfig
    )

    await epsodic_mem.update({"EpisodicMemory": config2_task})

    show_vectorstore_info(epsodic_mem._vectorstore)


if __name__ == "__main__":
    asyncio.run(test_update())
    tearDown()
    print("Test completed")