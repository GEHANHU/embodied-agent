from RHEP.VariableManager.GlobalVariableManager import GlobalVariableManager

class ALFERDVariableManager(GlobalVariableManager):
    def __init__(self):
        '''
        负责记录，处理
        '''
        '''
        global_step = 0
        current_img = None
        score = 0
        done = False
        current_info = None
        truncated = False
        subgoal = None
        action_suitability = None
        last_action = None
        last_feedback = None
        current_belief = None
        '''
        super().__init__()
        
        # 任务(自动初始化)
        self.task = None
        
        # 数据统计
        self.global_step = 0
        self.current_img = None
        self.score = 0
        self.done = False
        self.current_info = None
        self.truncated = False
        
        # 数据统计次生信息
        self.rewards = []
        
        # info 中有意思的信息
        self.task_success = 0
        self.task_progress = 0.0
        self.env_feedback_info = "task started"
        
        
        # actor机制
        self.actor_CoT = None
        self.subgoal = None
        self.action_plan = None
        
        # critic机制
        self.critic_CoT = None
        self.action_suitability = True #一定要初始化为 True
        self.critic_reflection = None
        
        # 环境/AC交互机制
        self.current_action = None
        self.action_list = []
        
        # 环境/AC交互次生信息
        self.last_action = "No action, the task has just started."
        self.last_env_feedback_info = None
        
        # Memory 机制
        self.current_belief : dict[str, str] = {"TemporalShortTermMemory": "No belief yet."}
        
        # infoprocess 机制
        self.current_step_summary = None
        self.current_spatial_queries : str = None # spatial querys
        self.current_semantic_queries : str = None # semantic querys
        self.current_episodic_queries : str = None # episodic querys
        
        # Log 信息
        self.actor_params = None
        self.actor_return = None
        self.critic_params = None
        self.critic_return = None
        
        # 最终数据统计
        self.max_progress = -1
        self.run_time = -1
        
        
    def __ensure_exist(self, variable: str):
        '''
        检查变量名称是否存在，如果存在，就正常返回。不存在就报错！
        '''
        if not hasattr(self, variable):
            raise AttributeError(f"Variable '{variable}' does not exist.")
        return variable
        
        
        
    def __preprocess(self, **kwargs):
        '''
        在更新variable之前需要做的事情
        '''
        
        if self.__ensure_exist('env_feedback_info') in kwargs:
            self.last_env_feedback_info = self.env_feedback_info 
        
    def __postprocess(self, **kwargs):
        '''
        在更新variable之后需要做的事情
        '''
        if self.__ensure_exist('score') in kwargs:
            self.rewards.append(self.score)
        
        if self.__ensure_exist('current_action') in kwargs:    
            self.action_list.append(self.current_action)
            self.last_action = self.current_action # 注意，我们的 last action 和 current action 逻辑上是一样的！
            
        if self.__ensure_exist('current_info') in kwargs:
            if self.global_step == 0:
                self.task = self.current_info['instruction']
                
            if self.global_step > 0: # 只有当世界时钟 > 0 的时候才可能有 feedback 
                if 'env_feedback' in self.current_info:  
                    self.env_feedback_info = self.current_info['env_feedback']
                if 'task_success' in self.current_info:  
                    self.task_success = self.current_info['task_success']
                if 'task_progress' in self.current_info:  
                    self.task_progress = self.current_info['task_progress']
                    if self.task_progress > self.max_progress:
                        self.max_progress = self.task_progress # 统计最大进展
        
    def update_variables(self, **kwargs):
        '''
        继承
        '''
        
        self.__preprocess(**kwargs)
        
        super().update_variables(**kwargs)
        
        # 基础信息更新之后我们需要同步更新的信息
        self.__postprocess(**kwargs)
        
        return