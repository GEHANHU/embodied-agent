from RHEP.BaseModules.BaseMemory import BaseMemory
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from RHEP.BaseModules.BaseAggregator import BaseAggregator
import yaml
import os
import logging
class TemporalShortTermMemoryAggregator(BaseAggregator):
    def __init__(self):
        super().__init__()
        
    def aggregate(self, info: list) -> str:
        '''
        生成总结性文字
        从后往前越来越旧。最新的在最后面
        '''
        info_string = ""
        for i, step_info in enumerate(info):
            info_string += f"{step_info}\n"
            
        return info_string
class BufferSummarizer(GeneralAsyncAgent):
    def __init__(self, model_config, template_path):
        super().__init__(model_config, template_path)
        
    async def summarizer(self, params, image_paths, base64_image, image_type):
        return self.async_create_completion(params, image_paths, base64_image, image_type)

'''
添加 working memory。这是一个特殊的 Memory。就是最新的 Memory。保证至少在 Short-term memory 中，模型获取的是最新的历史记忆！
'''
class TemporalShortTermMemory(BaseMemory):
    
    def __init__(
            self, 
            updater : BufferSummarizer, 
            aggregator : TemporalShortTermMemoryAggregator, 
            memory_path : os.PathLike,
            storage_name = "short_term_memory.yaml",
            max_capacity = 10,
            
            # 是否更新
            restore = True
        ) -> None:
        '''
        updater: 用于更新（而非仅添加）信息！
        aggregator: 用于总结提取的信息
        memory_path: Data储存位置
        若已存在path则直接加载
        '''
        super().__init__(updater, aggregator, memory_path)
        self.memory_buffer = []
        self.max_capacity = max_capacity + 1 # 我们需要留有一个summarize位置
        self.working_memory = None 
        
        # 储存file
        self.restore = restore
        self.storage_file = os.path.join(self.memory_path, storage_name)
        
        if self.restore:
            self.load()
        
        
        
    def save(self):
        '''
        保存当前信息
        其实就是一个buffer。
        - 每次retrieve都保存一次
        '''
        save_json = {
            "memory_buffer" : self.memory_buffer,
            "working_memory" : self.working_memory
        }
        
        yaml_str = yaml.dump(
            save_json,
            indent=2,
            allow_unicode=True,  # 支持中文
            default_flow_style=False,  # 禁用单行紧凑模式
            sort_keys=False       # 保持键的原始顺序
        )
        
        try:
            with open(self.storage_file, 'w', encoding='utf-8') as f:
                f.write(yaml_str)
            return True  # 保存成功
        except IOError as e:
            logging.error(f"save error: {e}")
            return False
    
    def load(self) -> bool:
        '''
        如果发现 storage file 中本来有东西，且设定中允许restore，那么我们就会再memory中restore这个信息
        '''
        try:
            with open(self.storage_file, 'r', encoding='utf-8') as f:
                memory_dict = yaml.load(f.read())
            
            self.memory_buffer = memory_dict["memory_buffer"]
            self.working_memory = memory_dict["working_memory"]
            
            return True  # 加载成功
        except IOError as e:
            logging.error(f"save error: {e}")
            return False
        
        
    
    def need_update(self) -> bool:
        '''
        whether a database need update
        '''
        return len(self.memory_buffer) >= self.max_capacity # 如果大于等于 max_capacity 就要更新了
    
    def update_working_memory(self, working_memory: str):
        '''
        更新 working memory
        '''
        self.working_memory = working_memory
    
    async def update(self, infos : dict[str]) -> bool:
        '''
        call update, return whether the memory need to be update
        infos: 所有 available 的 information，各取所需即可
        '''
        
        information = infos['step_summary']
        
        # 1. 插入信息(如果插入信息之后满了，就会悲总结然后删除)
        self.memory_buffer.append(information)
        
        # 插入信息后再判断是否需要update
        need_update = self.need_update()
        
        # 2. 更新
        if need_update:
            # 将原有的 memory buffer 总结，清空。然后将原有的summary记为第一个。
            info = self.aggregator.aggregate(self.memory_buffer)
            params = {"trajectory": info}
            summary = await self.updater.async_create_completion(params)
            self.memory_buffer = [summary] # 清空
            
        
        return need_update
    
    
    def retrieve(self, queries : dict[str, str] = None) -> str:
        '''
        return str information
        queries: 一定要传进来，可以不用但是必须传
        '''
        buffer = self.memory_buffer.copy() # list[str]
        if self.working_memory != None:
            buffer = buffer + [self.working_memory] # 保证不会影响成员 memory_buffer
        
        return self.aggregator.aggregate(buffer)