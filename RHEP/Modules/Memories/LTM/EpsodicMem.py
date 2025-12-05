import datetime
import logging
from RHEP.Datas.ModuleLogger import ModuleLogger
from RHEP.Modules.Memories.LTM.LongTermMem import LongTermMemory, Extractor, MemoryGenerator, LTMAggregator, get_document_count
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from langchain_core.documents import Document
from RHEP.agent_utils import ModelConfig, VectorDBConfig


class EpisodicMemoryAggregator(LTMAggregator):
    """负责整合记忆库中提取的片段。
    是一个 rule-base string 处理函数。
    使用 rule-base 的原因是省时间！

    API 是 aggregate()  
    """
    def __init__(self):
        super().__init__()

    def aggregate(self, info: list[Document]) -> str:
        info.sort(key=lambda x: x.id if x.id is not None else -1)  # Ensure sorting by ID
        rslt = ''
        for doc in info:
            rslt += f"""Time:{doc.id}.
                    {doc.page_content}\n"""
        return rslt.strip()  # Remove trailing newline
    
# class EpsodicUpdater(GeneralAsyncAgent):
#     """这是一个 vlm/llm-base 的模块，负责更新记忆。做法是：
#         - 首先，我们只进行局部更新。即我们的更新仅仅在 提取的信息 范围内进行修改。
#         - 其次，我们仅通过一次 llm 推理来实现记忆更新。
    
#     返回大模型输出的metadata (completion)
#     """
#     def __init__(self, model_config, template_path):
#         super().__init__(model_config, template_path)


class AutobioGenerator(MemoryGenerator):
    """这是一个 llm-base 的模块，负责生成自传式的记忆。
    通过大模型生成输入的自传式记忆。
    """
    def __init__(self, model_config, template_path = "RHEP/Templates/prompts/LTM_Prompts/EMemAutobio.prompt", 
                 autobio_fewshotsFP :str = "") -> None:
        super().__init__(model_config, template_path)
        self.fewshots = ""
        if autobio_fewshotsFP:
            with open(autobio_fewshotsFP, 'r') as f:
                self.fewshots = f.read()

    async def generate(self, e: str):
        rslt = await self.async_create_completion(
            params={"experience": e,
                    'examples': self.fewshots}
            )
        return rslt 
 
 
class EpisodicMemory(LongTermMemory):
    """
    将输入总结成面对任务的自传体记忆。
    """
    def __init__(
            self, 
            aggregator : EpisodicMemoryAggregator,
            autobio_generator: AutobioGenerator,
            embedding_config: ModelConfig,
            vectordb_config: VectorDBConfig,
            retrieve_k_task: int = 5,
            log_path: str="./ckpt"
        ) -> None:
        dummy_extractor = Extractor(model_config=embedding_config)
        dummy_updater = autobio_generator
        super().__init__(updater=dummy_updater, aggregator=aggregator, extractor=dummy_extractor,
                         memory_generator=autobio_generator, embedding_config=embedding_config,
                         vectordb_config=vectordb_config, retrieve_k_task=retrieve_k_task)

        self.logger = ModuleLogger(ckpt_path=log_path, record_name="EpsodicMemory" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        
    def _create_entry(self, mem_str, action = '', task = '') -> Document:
        """
        Create a Document entry for the new memory string.
        """
        return Document(
            page_content=mem_str,
            id = get_document_count(self._vectorstore) + 1,  # Ensure unique ID
            metadata={
                'task': task
            }
        )

    async def update(self, infos: dict):
        """
        @param infos: 包含以下键的字典：
            - iterations: str 上一步的spatial-temporal short-term memory
            - task: str 上一个完成/out-of-time任务名称
        """
        try:
            infos = infos[self.name]  # 获取同名 key 对应的 information
        except:
            logging.warning("No inner dictionary value to key 'EpsodicMemory'")
            return
 
        if not infos:
            logging.warning("No inner dictionary value to key 'EpsodicMemory'")
            return
        
        if 'iterations' not in infos or 'task' not in infos:
            logging.warning("Input dictionary must contain 'task' and 'iterations' keys.")
            return
        
        task = infos.get("task", "")

        logging.info(f"Updating episodic memory for task: {task}")

        # Generate the autobio memory string
        mem_str = await self._memory_generator.generate(f"Report of tackling task {task}:\n" + infos['iterations'])

        self.logger.log(f"""Updating episodic memory for task: {task}
                        Generated autobio memory: 
                        {mem_str}""")
        # Create a new Document entry
        new_entry = self._create_entry(mem_str, task=task)

        # Add the new entry to the vector store
        self._vectorstore.add_documents([new_entry])

    def retrieve(self, queries: dict) -> str:
        """
        @param queries: {"...Memory": ["查询内容"],
                         ...}
        
        返回一个字符串，包含检索到的相关记忆。
        """
        query_lst = queries[self.name]
        query_lst = [str(q) for q in query_lst]  # str
        query = '\n'.join(query_lst).strip()
        docs = self._vectorstore.similarity_search(query, k=self._retrieval_k_task)
        return self.aggregator.aggregate(docs)
        