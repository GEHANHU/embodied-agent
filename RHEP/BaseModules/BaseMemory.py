import asyncio
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from RHEP.BaseModules.BaseAggregator import BaseAggregator
import os
import json
class BaseMemory:
    '''
    基础Memory框架(一个Memory就是单个线程)。包括：
    一个条件triger的总结器
    一个更新算法
    一个记忆储存设备
    一个提取算法
    一个Rule-Base信息aggrigator
    '''
    def __init__(
            self,
            updater : GeneralAsyncAgent,
            aggregator : BaseAggregator,
            memory_path : str|None
        ):
        '''
        updater: 用于更新（而非仅添加）信息！
        aggregator: 用于总结提取的信息
        memory_path: Data储存位置
        若已存在path则直接加载
        '''
        super().__init__()
        self.updater : GeneralAsyncAgent = updater
        self.aggregator = aggregator
        self.memory_path = memory_path
        if self.memory_path is not None:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
            
        self.name = self.__class__.__name__
            
    def __str__(self):
        '''
        标记每个 Memory 的名称
        '''
        return self.name

    def save(self):
        '''
        保存当前信息
        '''
        raise NotImplementedError("save is not implement in this memory!")
        
    def load(self):
        '''
        从当前储存中提取
        '''
        raise NotImplementedError("load is not implement in this memory!")
        
    def need_update(self) -> bool:
        '''
        whether a database need update
        '''
        raise NotImplementedError("need_update method is not implemented!")
    
    async def update(self, infos : dict[str]) -> bool:
        '''
        call update, return whether the memory need to be update
        infos: 所有 available 的 information，各取所需即可
        '''
        raise NotImplementedError("update method is not implemented!")
    
    
    def retrieve(self, queries : dict[str, list]) -> str:
        '''
        return str information
        queries: 一定要传进来，可以不用但是必须传
        '''
        raise NotImplementedError("retrive method is not implemented")
        
    