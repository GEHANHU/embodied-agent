import datetime
from uuid import uuid4

from click import prompt
from matplotlib.pyplot import hist
from RHEP.Modules.Memories.LTM.LongTermMem import LongTermMemory, Extractor, MemoryGenerator, LTMAggregator
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from RHEP.agent_utils import ModelConfig, VectorDBConfig
from langchain_core.documents import Document
from RHEP.Datas.ModuleLogger import ModuleLogger
import logging
import time


class SemanticMemAggregator(LTMAggregator):
    """负责整合记忆库中提取的片段。
    是一个 rule-base string 处理函数。
    使用 rule-base 的原因是省时间！

    API 是 aggregate()  
    """
    def __init__(self):
        super().__init__()
    
    def aggregate(self, info: list[Document]) -> str:
        """
        """
        rslt = ''
        for doc in info:
            if doc.metadata['is_task'] == 'T':
                rslt += f"Task: {doc.page_content}\n\n"
            else:
                rslt += f"Action: {doc.page_content}\n\n"
        return rslt

class SemanticMemUpdater(GeneralAsyncAgent):
    """大模型判断增改删
    """
    def __init__(self, model_config, template_path = "RHEP/Templates/prompts/LTM_Prompts/Classification.prompt"):
        super().__init__(model_config, template_path)

class SemanticMemGenerator(MemoryGenerator):
    """总结面对任务的经验记忆。
    """
    def __init__(self, model_config, template_path = "RHEP/Templates/prompts/LTM_Prompts/SemanticTaskSum.prompt", TaskSumFewshotsFP = "RHEP/templates/prompts/LTM_Prompts/AlfredFewShots/TaskSumFewshots.txt"):
        super().__init__(model_config, template_path)
        with open(TaskSumFewshotsFP, 'r') as f:
            self.fewshots = f.read()

    async def generate(self, e: str) -> str:
        rslt = await self.async_create_completion(
            params={"report": e,
                    'examples': self.fewshots
                    })
        return rslt

class SemExtractor(Extractor):
    """总结面对action的经验记忆。
    """
    def __init__(self, model_config, template_path = "RHEP/templates/prompts/LTM_Prompts/ActionSum.prompt", ActSumFewshotsFP = "RHEP/templates/prompts/LTM_Prompts/AlfredFewShots/ActionSumFewshots.txt"):
        super().__init__(model_config, template_path)
        with open(ActSumFewshotsFP, 'r') as f:
            self.fewshots = f.read()
    
    async def extract(self, params):
        params['examples'] = self.fewshots
        rslt = await self.async_create_completion(params)
        return rslt



class SemanticMemory(LongTermMemory):
    """"
    泛化性记忆：总结任务经验 和 动作经验。使用方法请参考 LongTermMemory。

    attributes:
    - _top_k: int, default=10
        在更新阶段，SemanticMemory会从向量数据库中检索与新记忆相似的前top_k个记忆项。
    - _api_discriptions: str
        所有可执行的动作的描述，包含在更新阶段的输入中。
    - _retrieve_k_action: int, default=5
        检索动作类记忆时返回的相关记忆数量。
    """
    _api_descriptions: str

    def __init__(
            self, 
            updater : SemanticMemUpdater, 
            aggregator : SemanticMemAggregator,
            extractor : Extractor,
            memory_generator : SemanticMemGenerator,
            embedding_config: ModelConfig,
            vectordb_config: VectorDBConfig,
            retrieve_k_task: int = 5,
            retrieve_k_action: int = 5,
            top_k: int = 10,
            log_path: str="./ckpt"
        ):
        super().__init__(updater, aggregator, extractor, memory_generator, embedding_config, vectordb_config, retrieve_k_task)
        self._top_k = top_k
        self._retrieve_k_action = retrieve_k_action
        self.logger = ModuleLogger(ckpt_path=log_path, record_name="SemanticMemory" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    # extraction phase
    async def _extract_facts(self, iterations: str) -> str:
        """
        generate action summary.
        """
        iter_lst  = iterations.strip().split("\n\n")
        step_sum = iter_lst[-1]
        history = '\n'.join(iter_lst[:-1])  # 历史迭代
        result = await self._extractor.extract(
            params={
                "history": history,
                "report": step_sum,
                "apis": self._api_descriptions
            })
        # print(f"Extracted facts: {result}")
        return str(result)
    
    @staticmethod
    def _actionSum_format(action: str) -> str:
        '''
        提取LLM返回的string中 Semantic Memory 后面的部分
        '''
        idx = action.find('Semantic Memory:')
        if idx == -1:
            return ''
        rslt = action[idx + len('Semantic Memory:'):].strip()
        return rslt

    async def update(self, infos: dict) -> str| bool:
        """llm生成memory cadidatess存入 self._vectorstore
       @param infos, {self.name: {infos}}里infos，包含以下键的字典：
            - iterations: str 上一步的spatial-temporal/short-term memory
            - action: str 上一步对应的动作信息
            - task: str 上一个完成/out-of-time任务名称
            - api_descriptions: str 所有可执行的动作的描述
        
        进行面对任务的经验记忆总结，提供 task: task_name pair。
        进行面对动作的经验记忆总结，提供 action: action_name pair。
        """

        try:
            infos = infos[self.name] # 获取同名 key 对应的 information
        except:
            logging.warning("No SemanticMemory, No update") 
            return ''
        
        if not infos:
            logging.warning("'SemanticMemory': Empty dictionary")
            return False
        
        if 'iterations' not in infos:
            logging.warning("Input dictionary must contain 'iterations' keys.")
            return False
        if 'task' not in infos and 'action' not in infos:
            logging.warning("Input dictionary must contain 'task'/'action' keys.")
            return False
        
        self._api_descriptions = infos.get('api_descriptions', '')
        task = infos.get("task", "")
        if task:
            logging.info("Semantic Memory: task summary") # 添加console log

            
            task_str = infos.get("iterations", '').strip()
            recent_mem_str = '\n'.join(self._recent_mem)
            prompt = f"Task: {task}.\nLog:\n{task_str}\n\nReflection of Failed Actions:{recent_mem_str}\n\nCapable Actions:{self._api_descriptions}"
            task_sum = await self._memory_generator.generate(prompt)  # 生成任务总结
            
            self.logger.log(f"{prompt}\n\nTask Summary:\n{task_sum}", module_step=self._num_iter)  # 记录任务总结

            task_sum = self._actionSum_format(task_sum)
            if task_sum:
                o = await self._update(task_sum, action='', task=task)
                self.logger.log(f"Opperation Identified: {o}", module_step=self._num_iter)  # 记录操作结果
                return o
            
            return True
        
        else:
            logging.info("Semantic Memory: action summary") # 添加console log

            iterations = infos.get("iterations", "")
            
            action = infos.get("action", "")
            
            knowledge_str = await self._extract_facts(iterations) # 当前action生成经验总结
            step_mem = self._actionSum_format(knowledge_str)

            self.logger.log(f"""Action Executed: {action}.\nExecution Report:\n{'-'*50}\n{iterations}\n{'-'*50}\nllm respsonse: {knowledge_str}\nExtracted: {step_mem}\n""", 
                            module_step=self._num_iter)  # 记录每一步的总结

            
            # step summary
            if not step_mem:
                self._num_iter += 1
                return '' # 如果没有总结，直接返回

            self._recent_mem.append(step_mem)  # 缓存一下action经验给后续task使用
            o = await self._update(step_mem, action=action) # 更新
            
            
            self.logger.log(f"Opperation Identified: {o}", module_step=self._num_iter)  # 记录操作结果

            self._num_iter += 1
            return o
            
        
    # update phase
    def _create_entry(self, mem_str, action = '', task = '') -> Document:
        """
        创建一个新的记忆条目
        将输入的事实字符串转换为 Document 对象，并添加到向量库中。
        """
        doc = Document(
            page_content= task + action + '\n' + mem_str,
            id = str(uuid4()),  # 使用UUID生成唯一ID
            metadata={
                "doc_id": str(self._num_iter),
                "action": action,
                "task": task,
                "is_task": 'T' if task else 'F' # 如果是任务相关的记忆
            }
        )
        return doc
    

    async def _classify_operation(self, new_mem_str: str, similar_texts: str):
        """return:
        - ADD: 如果候选记忆项是全新的信息, 系统将其添加为新的记忆。
        - UPDATE: 如果候选记忆项与现有记忆项语义相似但信息更丰富，系统更新现有记忆项。
        - DELETE: 如果候选记忆项与现有记忆项存在矛盾，系统删除矛盾的记忆项。
        - NOOP: 如果候选记忆项与现有记忆项相似且信息一致，系统不做任何操作。
        """
        params = {
            "new_mem_str": new_mem_str,
            "similar_texts": similar_texts
        }
        return await self.updater.async_create_completion(params=params)
    
    async def _update(self, new_mem_str:str, action: str = '', task: str = '') -> str:
        """
        由大模型决定增删改
        """
        if action:
            action = action[:action.find('(')]  # 截取括号前的动作名称
            similar_docs = self._vectorstore.similarity_search(new_mem_str, self._top_k, filter={"action": action})
            similar_texts = '/n'.join([doc.page_content for doc in similar_docs])
            operation = await self._classify_operation(f"Report of executing action {action}:\n{new_mem_str}", similar_texts)

        else:
            similar_docs = self._vectorstore.similarity_search(new_mem_str, self._top_k, filter={"is_task": 'T'})
            similar_texts = '/n'.join([doc.page_content for doc in similar_docs])
            operation = await self._classify_operation(f"Report of tackling task {task}:\n{new_mem_str}", similar_texts)

       
        if operation == "ADD":
            entry = self._create_entry(new_mem_str, action=action, task=task)
            self._vectorstore.add_documents([entry])

        elif operation == "UPDATE" and similar_docs:
            # TODO: Improve by find related documents and update them
            old_id = similar_docs[0].id
            new_doc = self._create_entry(new_mem_str, action=action, task=task)
            if old_id:
                self._vectorstore.update_document(
                    document_id= old_id,
                    document=new_doc
                )
            else:
                logging.warning("No document ID found for update operation, adding as new document.")
                self._vectorstore.add_documents([new_doc])

        elif operation == "DELETE" and similar_docs:
            # TODO: Improve by find Contradicted documents and update them
            old_id = similar_docs[0].id
            if old_id:
                self._vectorstore.delete([old_id])
            else:
                logging.warning("No document ID found for delete operation, cannot delete document.")
            new_doc = self._create_entry(new_mem_str, action=action, task=task)
            self._vectorstore.add_documents([new_doc])

        # NOOP does nothing
        return operation


    def retrieve(self, queries: dict) -> str:
        """
        @param queries: {"...Memory": ["查询内容"],
                         ...}
        
        返回一个字符串，包含检索到的相关记忆。
        """
        query_lst = queries[self.name]
        query = '\n'.join(query_lst).strip()
        action_docs = self._vectorstore.similarity_search(query, k=self._retrieve_k_action, filter={"is_task": 'F'})
    
        task_docs = self._vectorstore.similarity_search(query, k=self._retrieval_k_task, filter={"is_task": 'T'})
        
        rslt = f"{self.aggregator.aggregate(task_docs)}{self.aggregator.aggregate(action_docs)}"

        self.logger.log(f'Queries:{query}\n\nResult:\n{rslt}')
        return rslt



# if __name__ == "__main__":
#     s = """Outcome: Failure

# Root-Cause Analysis:
# - Slicing failed due to spatial reasons.

# Semantic Memory:
# - Must executing find() function before executing slice() on an object.
# """

#     print(SemanticMemory._actionSum_format(s))