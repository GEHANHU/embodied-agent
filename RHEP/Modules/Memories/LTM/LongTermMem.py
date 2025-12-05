from abc import abstractmethod
import logging
from RHEP.BaseModules.BaseMemory import BaseMemory
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from RHEP.BaseModules.BaseAggregator import BaseAggregator
from RHEP.SpatialMemory.vector_db import DashScopeEmbeddings
from RHEP.agent_utils import ModelConfig, VectorDBConfig
from langchain_core.documents import Document
from typing import Any
from RHEP.Datas.ModuleLogger import ModuleLogger
from langchain_chroma import Chroma

def get_document_count(vs: Chroma) -> int:
    """Get the total number of documents in the Chroma vector store."""
    try:
        count = vs._collection.count()
        # print(f"Total documents in vector store: {count}")
        return count
    except Exception as e:
        logging.warning(f"Error getting document count: {e}")
        return 0

class LTMAggregator(BaseAggregator):
    """负责整合记忆库中提取的片段。
    是一个 rule-base string 处理函数。
    使用 rule-base 的原因是省时间！

    API 是 aggregate()  
    """
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def aggregate(self, info) -> str:
        raise NotImplementedError("aggregate method must be implemented in subclasses")

class Extractor(GeneralAsyncAgent):
    """负责extract 面对action的potential memory
    """
    def __init__(self, model_config, template_path = "RHEP/templates/prompts/LTM_Prompts/MemExtractor.prompt"):
        super().__init__(model_config, template_path)
    
    @abstractmethod
    async def extract(self, params: dict) -> str:
        raise NotImplementedError("extract method must be implemented in subclasses")

# abstract class
class MemoryGenerator(GeneralAsyncAgent):
    """This is an abstract class, only its subclasses should be instantiated.
    负责生成面对Task的记忆。
    """
    def __init__(self, model_config, template_path):
        super().__init__(model_config, template_path)

    @abstractmethod
    async def generate(self, e: str) -> str:
        """
        生成记忆的字符串表示。
        @param e: 输入的字符串，通常是从 raw input 中提取的潜在记忆候选。
        @return: 生成的记忆字符串。
        """
        raise NotImplementedError("generate method must be implemented in subclasses")
    

class LongTermMemory(BaseMemory):
    """This is an abstract class, only its subclasses should be instantiated.

    Long Term Memory (LTM) class for managing long-term memories.
    This class is responsible for storing and retrieving long-term memories.

    ********************************************************************************
    * Interface:
    *   - update(): 接收一个input dictionary，进行更新。
    *   - save(): 暂时没用
    *   - retrieve(): 根据输入的query, 从向量库中检索相关记忆, 还没配置reranker。
    *   - load()：暂时没用
    ********************************************************************************

    Attributes:
    - _recent_mem: 最近的记忆片段列表
    - _extractor: 用于提取action potential memory candidates
    - _memory_generator: 用于生成Task记忆的生成器
    - _vectorstore: 向量数据库，用于存储和检索记忆
    - _retrieval_k_task: 检索任务类经验时，返回的相关记忆数量
    """
    _vectorstore : Chroma
    _extractor: Extractor
    _recent_mem: list[str]
    _memory_generator: MemoryGenerator
    _num_iter: int
    _retrieve_k_task: int
    logger: ModuleLogger

    def __init__(self, 
                 updater : GeneralAsyncAgent, 
                 aggregator : BaseAggregator, 
                 extractor: Extractor,
                 memory_generator: MemoryGenerator,
                 embedding_config: ModelConfig,
                 vectordb_config: VectorDBConfig,
                 retrieve_k_task: int = 5
                ):
        super().__init__(updater, aggregator, memory_path=vectordb_config.persist_directory)
        self._extractor = extractor
        self._memory_generator = memory_generator
        self._recent_mem = ['']
        self._retrieval_k_task = retrieve_k_task  # 用于检索的默认数量
        self._num_iter = 0

        embedding = DashScopeEmbeddings(
            api_key=embedding_config.api_key,
            model=embedding_config.model,
            base_url=embedding_config.base_url
        )

        self._vectorstore = Chroma(
            collection_name = vectordb_config.collection_name,
            embedding_function = embedding,
            persist_directory = vectordb_config.persist_directory,
        )

    # extraction phase
    @abstractmethod       
    async def update(self, infos: dict):
        """
        llm生成memory cadidatess存入 self._vectorstore
       @param infos = {self.name: {infos}} 里infos，包含以下键的字典：
            - iterations: str 上一步的spatial-temporal/short-term memory
            - action: str 上一步对应的动作信息
            - task: str 上一个完成/out-of-time任务名称
            - api_descriptions: str 所有可执行的动作的描述
        
        进行面对任务的经验记忆总结，提供 task: task_name pair。
        进行面对动作的经验记忆总结，提供 action: action_name pair。
        """
        raise NotImplementedError("update method is not implemented in this memory!")

    # update phase
    @abstractmethod
    def _create_entry(self, mem_str, action = '', task = '') -> Document:
        """
        创建一个新的记忆条目
        将输入的事实字符串转换为 Document 对象，并添加到向量库中。
        """
        raise NotImplementedError("This method should be implemented in subclasses")
    
    @abstractmethod
    def retrieve(self, queries:dict) -> str:
        """
        @param queries: {"...Memory": ["查询内容"],
                        ...}
        
        返回一个字符串，包含检索到的相关记忆。
        """
        raise NotImplementedError("retrieve method is not implemented in this memory!")
    
    def save(self):
        """
        """
        pass

    def load(self):
        """Already load vector store from disk in __init__ method.
        This method is kept for interface consistency.
        """
        pass
    
    def need_update(self) -> bool:
        return True