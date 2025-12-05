from typing import Any

class BaseAggregator:
    '''
    一种 rule base aggregator，需要通过某种格式来整理RAG的输出信息
    '''
    def __init__(self):
        pass
    
    def aggregate(self, info: Any) -> str:
        '''
        生成总结性文字
        '''
        raise NotImplementedError("You must implement aggregate method first!")
        