from langchain_chroma import Chroma
import RHEP.Modules.Memories.LTM.SemanticMem as SeM
from RHEP.agent_utils import ModelConfig, VectorDBConfig
import asyncio
import os
import shutil
import logging

PersistantPTH = "scripts/tests/TestLTM/test_semantic_memory_index"

CapableActions = """
- find
- pick_up
- open
- slice
- put_down
- close
- turn_on
- turn_off
"""

TestFP1 = "scripts/tests/TestLTM/Task1.txt"
with open(TestFP1, "r", encoding="utf-8") as f:
    test_content = f.read().strip()
    test_content_lst = test_content.split("*")
    summary = test_content_lst[0].strip()
    iter1 = test_content_lst[1].strip()
    iter2 = test_content_lst[2].strip()
    iter3 = test_content_lst[3].strip()
    config1 = {
    'task' : 'Put a ovend tomato slice on the counter',
    "actions" : ["pick_up(object='tomato')",'put_down()',"pick_up(object='tomato')"],
    'summary' : summary,
    'iterations' : [iter1, iter2, iter3],
    'api_descriptions': CapableActions
    }

TestFP2 = "scripts/tests/TestLTM/Full_task_actions.txt"
with open(TestFP2, "r", encoding="utf-8") as f:
    test_content = f.read().strip()
    test_content_lst = test_content.split("*")
    config2 = {
        'task': '',
        "actions": [
            "find(object='Tomato')",    # 1
            "pick_up(object='Knife')",  # 2 failed
            "find(object='Drawer_3')",  # 3
            "open(object='Drawer_3')",  # 4
            "find(object='ButterKnife')",   # 5
            "pick_up(object='ButterKnife')",    # 6
            "slice(object='Tomato')",   # 7 failed
            "slice(object='Tomato')",   # 8 failed
            "find(object='tomato')",    # 9
            "slice(object='tomato')",   # 10
            "pick_up(object='tomato')", # 11 failed
            "put_down()",               # 12
            "pick_up(object='tomato')", # 13
            "find('oven')",        # 14
            "open('oven')",        # 15
            "put_down()",               # 16
            "close('oven')",       # 17
            "turn_on('oven')",     # 18
            "turn_off('oven')",    # 19
            "open('oven')",        # 20
            "find('tomato')",           # 21
            "pick_up(object='tomato')", # 22
            "find('CounterTop')",       # 23
            "put_down()"                # 24
        ],
        'iterations': test_content_lst,
        'api_descriptions': CapableActions
    }

FullTaskSum = "scripts/tests/TestLTM/full_task_sum.txt"
with open(FullTaskSum, "r", encoding="utf-8") as f:
    config2_task = {
        'task': 'Put a ovend tomato slice on the counter',
        'iterations': f.read().strip(),
        'api_descriptions': CapableActions
    }

TestFP3 = "scripts/tests/TestLTM/tomato_slice_sink.txt"
with open(TestFP3, "r", encoding="utf-8") as f:
    test_content = f.read().strip()
    test_content_lst = test_content.split("*")
    config3 = {}
    config3_task = {}
    config3_task['task'] = 'Put a cold slice of potato in a sink'
    config3_task['iterations'] = test_content_lst[0].strip()
    config3_task['api_descriptions'] = CapableActions

    config3['iterations'] = test_content_lst[1:]
    config3['api_descriptions'] = CapableActions
    config3['actions'] = [
        "find(object='knife')",
        "find(object='potato')",
        "pick_up(object='knife')",
        "find(object='potato')",
        "find(object='CounterTop_3')",
        "pick_up(object='Knife')",
        "find(object='potato')",
        "slice(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "find(object='potato')",
        "slice(object='potato')",
        "find(object='potato')"
    ]

TestFP4 = "scripts/tests/TestLTM/warm_apple_can.txt"
with open(TestFP4, "r", encoding="utf-8") as f:
    test_content = f.read().strip()
    test_content_lst = test_content.split("*")
    config4 = {}
    config4_task = {}
    config4_task['task'] = 'Warming up an apple slice and put it in a garbagecan'
    config4_task['api_descriptions'] = CapableActions
    config4_task['iterations'] = test_content_lst[0].strip()

    config4['iterations'] = test_content_lst[1:]
    config4['actions'] = ['find()','find()','pick_up()','find()',
                          'slice()','slice()','slice()',
                          'slice()','slice()','slice()'
                          ]
    config4['api_descriptions'] = CapableActions

config_72_vl_ali = ModelConfig(
    model = "qwen2.5-vl-72b-instruct",
    base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
    temperature = 0
)

updater = SeM.SemanticMemUpdater(config_72_vl_ali)
aggregator = SeM.SemanticMemAggregator()
extractor = SeM.SemExtractor(config_72_vl_ali)
memory_generator = SeM.SemanticMemGenerator(config_72_vl_ali)

EmbeddingConfig = ModelConfig(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    )
VectorStoreConfig = VectorDBConfig(
        collection_name="test_sem_mem",
        persist_directory=PersistantPTH
    )


def show_vectorstore_info(vs: Chroma, verbose: bool = False):
    # Print information stored in vs (Chroma vector store)
    print("=== Chroma Vector Store Information ===")
    try:
        # Get all documents from Chroma
        result = vs._collection.get()
        if result and 'documents' in result and result['documents']:
            docs = result['documents']
            metadatas = result.get('metadatas', [])
            ids = result.get('ids', [])
            
            print(f"Total documents in Chroma vector store: {len(docs)}")
            print(f"Collection name: {vs._collection.name}")
            print()
            
            # Ensure all lists are not None before zipping
            if docs and ids and metadatas:
                for i, (doc_id, content, metadata) in enumerate(zip(ids, docs, metadatas), 1):
                    print(f"Document {i}:")
                    print(f"ID: {doc_id}")
                    print(f"Content: {content!r}")
                    print(f"Metadata: {metadata}")
                    print("-" * 50)
            else:
                print("Some required data (docs, ids, or metadatas) is missing.")
        else:
            print("No documents found in Chroma vector store.")
            
    except Exception as e:
        print(f"Error accessing Chroma vector store: {e}")
        # Fallback to try other methods
        try:
            # Try to get documents using similarity search with empty query
            docs = vs.similarity_search("", k=100)  # Get up to 100 docs
            if docs:
                print(f"Total documents (via similarity search): {len(docs)}")
                for i, doc in enumerate(docs, 1):
                    print(f"Document {i}:")
                    print(f"Content: {doc.page_content!r}")
                    print(f"Metadata: {doc.metadata}")
                    print("-" * 50)
            else:
                print("No documents found via similarity search.")
        except Exception as e2:
            print(f"Fallback method also failed: {e2}")
            print("Unable to retrieve documents from vector store.")

async def test_update():
    """Test the update functionality."""
    semantic_memory = SeM.SemanticMemory(
        updater=updater,
        aggregator=aggregator,
        extractor=extractor,
        memory_generator=memory_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorStoreConfig
    )
    config = {}
    # config['iterations'] = config4_task['iterations'][0]
    # config['action'] = 'slice()'

    config["iterations"] = config3_task["iterations"][0]
    config["task"] = ''
    config["action"] = "find()"


    o = await semantic_memory.update({"SemanticMemory": config})
    print(f"Updated with iteration: {config['iterations']}")
    print(f"Actions: {config['action']}")
    print(f"Operation identified: {o}")
    print()

    show_vectorstore_info(semantic_memory._vectorstore)

async def test_recieve_full_task(config:dict = {}, config_task:dict = {}):
    """Test the full update process with a complete task."""
    semantic_memory = SeM.SemanticMemory(
        updater=updater,
        aggregator=aggregator,
        extractor=extractor,
        memory_generator=memory_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorDBConfig(collection_name="test_sem_mem", persist_directory=PersistantPTH)
    )
    if config:
        for i in range(len(config["iterations"])):
            o = await semantic_memory.update({"SemanticMemory": 
                {
                "iterations": config["iterations"][i],
                "action": config["actions"][i],
                'api_descriptions': config["api_descriptions"]
            }
        })
            print(f"Updated with iteration {i+1}: {config['iterations'][i]}")
            print(f"Actions: {config['actions'][i]}")
            print(f"Operation identified: {o}")
            print()

    if config_task:
        o2 = await semantic_memory.update({"SemanticMemory": config_task})
        print(f"Updated with task: {config_task['task']}, operation: {o2}")

    vs = semantic_memory._vectorstore
    show_vectorstore_info(vs)

async def test_classify_operation_update():
    """Test the classify operation update."""
    semantic_memory = SeM.SemanticMemory(
        updater=updater,
        aggregator=aggregator,
        extractor=extractor,
        memory_generator=memory_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorStoreConfig)

    # Test with a new memory string
    new_mem_str = """- Consider the availability of hands before picking up an object. if hands are full, put down the things in hand and then picking up the target object.
    - When picking up an object, make sure to use both hands."""
    action = "pick_up()"
    
    o = await semantic_memory._update(new_mem_str, action=action)
    print(f"Operation identified: {o}")
    show_vectorstore_info(semantic_memory._vectorstore)

async def test_classify_operation_delete():
    """Test the classify operation delete."""
    semantic_memory = SeM.SemanticMemory(
        updater=updater,
        aggregator=aggregator,
        extractor=extractor,
        memory_generator=memory_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorDBConfig(collection_name="test_sem_mem", persist_directory=PersistantPTH)
    )

    # Test with a memory string that should be deleted
    new_mem_str = "- A successful find action does not guarantee immediate visibility; if find action is successful, stop searching for the object."
    action = "find()"
    
    # Create a new entry
    entry = semantic_memory._create_entry(new_mem_str, action=action)
    
    o = await semantic_memory._update(new_mem_str, action=action)
    print(f"Operation identified: {o}")
    show_vectorstore_info(semantic_memory._vectorstore)

def test_retireve():
    """Test the retrieve method."""
    semantic_memory = SeM.SemanticMemory(
        updater=updater,
        aggregator=aggregator,
        extractor=extractor,
        memory_generator=memory_generator,
        embedding_config=EmbeddingConfig,
        vectordb_config=VectorStoreConfig
    )

    queries = {"SemanticMemory": ['I Warming up an apple slice task. I need proper alignment for slicing. I holding knife, find apple in fridge.', 
                                  'I Warming up an apple slice task. I confirm apple pickup before slicing. I holding knife, locate apple in fridge.', 
                                  'I Warming up an apple slice task. I ensure tools ready. I holding knife, prepare to slice apple from fridge.', 
                                  'I Warming up an apple slice task. I focus on precise alignment. I holding knife, find apple position in fridge'
                                  ]}
    result = semantic_memory.retrieve(queries)
    print(f"Retrieve result: {result}")
    vs = semantic_memory._vectorstore
    show_vectorstore_info(vs)

def tearDown():
    # Remove the semantic memory index created during tests
    if os.path.exists(PersistantPTH):
         if os.path.isdir(PersistantPTH):
            shutil.rmtree(PersistantPTH)
    else:
        os.remove(PersistantPTH)



# Run the tests
if __name__ == '__main__':
    
    # logging.basicConfig(
    #     level=logging.INFO,  # 设置日志级别为INFO
    #     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    #     filemode='a'  # 追加模式
    # )
    
    # First silence everybody else
    # logging.basicConfig(level=logging.WARNING,
    #                     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", force=True)

    # Then give your package its own logger at INFO
    # logging.getLogger("RHEP.Modules.Memories.LTM.SemanticMem").setLevel(logging.INFO)
    print()

    asyncio.run(test_recieve_full_task(config=config3,config_task=config3_task))
    # asyncio.run(test_update())
    # test_retireve()
    # asyncio.run(test_classify_operation_update())
    # asyncio.run(test_classify_operation_delete())
    tearDown()
    print("Test completed")