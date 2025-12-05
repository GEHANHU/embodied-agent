from RHEP.BaseModules.BaseMemory import BaseMemory
import asyncio
import logging
class Memory:
    def __init__(
            self,
            memory_list : list[BaseMemory],
            
        ):
        self.memory_list = memory_list
        self.working_memory = None # 记录一下 working memory
        
    def __result_postprocess(self, results: list[str]):
        '''
        对 result 进行处理，处理成dictionary的形式方便后续整理成自然语言的形式
        '''
        processed_results = {}
        for memory, result in zip(self.memory_list, results):
            processed_results[memory.name] = result
        
        return processed_results
        
    def retrieve(self, queries : dict[str, list]) -> dict[str, str]:
        '''
        ## query 需求：
        - short-term memory: None
        '''  
        
        result_list = [
            memory.retrieve(queries) for memory in self.memory_list
        ]
        
        return self.__result_postprocess(result_list)
        
        
    
    async def update(self, infos : dict) -> list[bool]:
        '''
        ## infos 需求：
        - short-term memory: step_summary
        
        ## return 值：
        list of bool
        每个bool对应当前memory模块是否执行了更新
        '''
        
        infos_list = [infos for _ in range(len(self.memory_list))]
        
        task_list = [
            memory.update(infos) for memory, infos in zip(self.memory_list, infos_list)
        ]
          
        results = await asyncio.gather(
            *task_list
        )
        
        
        return results
    
    
    
    
    
    def save(self):
        '''
        将所有Memory save到指定位置
        '''
        for memory in self.memory_list:
            try:
                memory.save()
            except NotImplementedError: # 只捕获 No implementation error
                logging.warning(f"{str(memory)} save haven't implemented")
                continue
        