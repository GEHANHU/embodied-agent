import sys
import os
sys.path.append(os.path.abspath("/Users/cuizezhou/python_projects/FNii"))

from RHEP.Agents.ACAgent import ActorCritic
from RHEP.APIs.APIprocesser import APIProcesser
from RHEP.Agents.MemoryAgent import Memory
from RHEP.Agents.InformationProcess import InfoProcessor
from RHEP.BaseModules.BaseMemory import BaseMemory
from RHEP.BaseModules.BaseEnv import BaseEnv
from RHEP.Envs.ALFREDEnv import ALFREDEnv
from RHEP.Envs.HbitateEnv import HbitateEnv
from RHEP.Modules.InfoProcessor.QueryGenerator import QueryGenerator
from RHEP.Modules.InfoProcessor.StepSumarizer import StepSumGenerator 
from RHEP.Modules.Memories.ShortTermMemory import ShortTermMemory, BufferSummarizer, ShortTermMemoryAggregator
from RHEP.agent_utils import ModelConfig
import asyncio
from RHEP.Envs.Env import BridgeEnv
from BaseMain import BaseMain
from RHEP.Datas.DataCollectLogger import DataLogger
from datetime import datetime
import yaml


class RHEPAgent(BaseMain):
    def __init__(
            self,
            memory_list: list[BaseMemory],
            env: BaseEnv,
            
            # Actor Critic config
            actor_config: ModelConfig,
            critic_config: ModelConfig,
            actor_prompt_path: str,
            critic_prompt_path: str,
            
            # Info preprocessor
            step_summarizer_config: ModelConfig,
            query_generator_config: ModelConfig,
            step_summarizer_prompt: str,
            query_generator_prompt: str,
            
            # API
            api_ignore_list : list = [],
            
            # ckpt
            ckpt_path: str = "./ckpt", 
            record_name: str = "TASK", 
            image_dir_name: str = "img", 
            image_type: str = "jpeg",
            
            # optional setings:
            max_step: int =  9999
        ):
        super().__init__()
        
        self.ACagent = ActorCritic(
            actor_config = actor_config,
            critic_config = critic_config,
            actor_prompt_path = actor_prompt_path,
            critic_prompt_path = critic_prompt_path
        )
        
        self.info_preprocessor = InfoProcessor(
            step_summarizer_config=step_summarizer_config,
            query_generator_config = query_generator_config,
            step_summarizer_prompt = step_summarizer_prompt,
            query_generator_prompt = query_generator_prompt 
        )
        
        self.memory = Memory(
            memory_list = memory_list
        )
        
        self.env : BaseEnv = env
        
        self.init_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.logger = DataLogger(
            ckpt_path = f"{ckpt_path}/{self.init_time}", 
            record_name = record_name, 
            image_dir_name = image_dir_name, 
            image_type = image_type
        )
        
        self.api_processor = APIProcesser(function_filter_list = api_ignore_list) 
        
        self.api_descriptions = self.api_processor.get_api_description()
        
        self.image_type = image_type
        
        self.step = 0
        
        self.max_step = max_step
        
        self.task = ""
        

        
    async def run(self, task):
        '''
        1. 生成 query （第一步时略过）
        2. query出当前的 Belief （由所有 Memory 构成）
        3. 开始执行 Plan/critic 且开始更新 Memory
        4. Plan 第一步并不会被 Critic
        5. 从第二步开始每一步都会被 Critic
        6. Critic失败后会开始plan（此时Memory不会更新）
        7. 考虑 “思考记忆”。即将思考过程也加入Memory里面
        '''
        
        self.task = task
        
        
        # img, info = self.env.reset()
        img, score, done, info = self.env.reset()
       
        done = False
        
        truncated = False
        
        score = 0
        
        subgoal = ""
        
        belief = None
        
        action_suitability = True # 初始化为 True
        
        while not (done or truncated):
            
            '''
            step > 0 的情况下需要提取信息
            ''' 
            
            if self.step == 0:
                
                query_params = {
                    "memory": "",
                    "task": self.task
                }
                
                step_sum_params = {}
                
                step_summary, queries_list = await self.info_preprocessor.generate_infos(
                    query_params = query_params,
                    step_sum_params = step_sum_params,
                    image_paths = img,
                    image_type = self.image_type
                )
            
            else:
                
                # preprocess info
            
                query_params = {
                    "memory": belief,
                    "task": self.task
                }
                
                step_sum_params = {}
                
                step_summary, queries_list = await self.info_preprocessor.generate_infos(
                    query_params = query_params,
                    step_sum_params = step_sum_params,
                    image_paths = img,
                    image_type = self.image_type
                )

                queries = {
                    
                } # 一般就是把queries_list分发到所有需要 Query 的memory里面就行了
            
                belief = await self.memory.retrieve(queries)
            
            
            # plan 
            
            if not action_suitability:
                # 如果有问题
                actor_params = {
                    "task": self.task,
                    "history": belief,
                    "reflection": feedback,
                    "functions": self.api_descriptions
                }
                
            else:
                # 如果没有问题
                 # Memory update (Plan)
                memory_infos = {
                    "step_summary": step_summary
                }
                actor_params = {
                    "task": self.task,
                    "history": belief,
                    "functions": self.api_descriptions
                }
            
            if action_suitability: # 重新规划不需要更新 memory
                task_list = [
                    self.memory.update(memory_infos),
                    self.ACagent.execute('actor', params = actor_params, image_paths = img, image_type=self.image_type)
                ]
                
                results = await asyncio.gather(*task_list)
            
                memory_update_successes = results[0] # 每个memory update 是否成功 
                
                subgoal, action_plan, params, CoT, return_str = results[1]
            
            else: # 重新规划
                task_list = [
                    self.ACagent.execute('actor', params = actor_params, image_paths = img, image_type=self.image_type)
                ]
                
                results = await asyncio.gather(*task_list)
                
                subgoal, action_plan, params, CoT, return_str = results[0]
                
            ##### Log 步骤 #####
            
            params = yaml.dump(
                params,
                indent=2,
                allow_unicode=True,  # 支持中文
                default_flow_style=False,  # 禁用单行紧凑模式
                sort_keys=False       # 保持键的原始顺序
            )
                
            self.logger.console_log(params, "Input Info") # 记录 belief
            
            self.logger.console_log(step_summary, "Observation") # log 一下 observation
        
            self.logger.console_log(return_str, "Actor") # log 一下本体
            
            self.logger.log(
                memory = belief,
                obs_image = img, # 这个是专门用于记录最新的 image 名称的
                obs_text = step_summary,
                CoT = CoT,
                AC = "Actor",
                save_inputs = params,
                save_outputs = {
                    "subgoal": subgoal,
                    "action_plan": action_plan
                }
            ) # log 信息
            
            ####################
            
            img, score, done, truncated, info = self.env.step(action_plan[0]) # first action
            
            self.step += 1
            
            
            for action in action_plan[1:]: # the rest of actions
                
                # preprocess info
            
                query_params = {
                    "memory": belief,
                    "task": self.task
                }
                
                step_sum_params = {}
            
                step_summary, queries_list = await self.info_preprocessor.generate_infos(
                    query_params = query_params,
                    step_sum_params = step_sum_params,
                    image_paths = img,
                    image_type = self.image_type
                )
                
                

                queries = {
                    
                }
            
                belief = await self.memory.retrieve(queries)
                
                # Memory update (Critic)
                # infos: 所有 available 的 information，Memory 各取所需即可
                
                memory_infos = {
                    "step_summary": step_summary # short term memory 需要的
                }
                
                # critic
            
                critic_params = {
                    "task": task,
                    "subgoal": subgoal,
                    "history": belief,
                    "functions": self.api_descriptions,
                    "action": action
                }
                
                
                task_list = [
                    self.memory.update(memory_infos),
                    self.ACagent.execute('critic', params = critic_params, image_paths = img, image_type=self.image_type)
                ]
                
                results = await asyncio.gather(*task_list)
            
                memory_update_successes = results[0] # 每个memory update 是否成功 
                
                action_suitability, feedback, params, CoT, return_str = results[1]
                
                ##### Log 步骤 #####
                
                params = yaml.dump(
                    params,
                    indent=2,
                    allow_unicode=True,  # 支持中文
                    default_flow_style=False,  # 禁用单行紧凑模式
                    sort_keys=False       # 保持键的原始顺序
                )
                
                self.logger.console_log(params, "Input Info") # 记录 belief
            
                self.logger.console_log(step_summary, "Observation") # log 一下 当前 observation
                
                self.logger.console_log(return_str, "Critic")
                
                self.logger.log(
                    memory = belief,
                    obs_image = img, # 这个是专门用于记录最新的 image 名称的
                    obs_text = step_summary,
                    CoT = CoT,
                    AC = "Critic",
                    save_inputs = params,
                    save_outputs = {
                        "action_suiltability": action_suitability,
                        "feedback": feedback
                    }
                ) # log 信息
                
                ####################
                
                if action_suitability:
                    # 如果没问题
                    img, score, done, truncated, info = self.env.step(action) # first action
                    
                    self.step += 1
                    
                else:
                    break
            
            
            if self.step > self.max_step:
                truncated = True
            
            
        
        
if __name__ == "__main__":
    
    # 定义 vlm
    
    config_72_vl_ali = ModelConfig(
        model = "qwen2.5-vl-72b-instruct",
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad" ,
        temperature = 0.2
    )

    # 定义 env
    # start_epi_index = 0
    # eval_set = "base"
    selected_indexes = 0
    train_set = "base"
    env = ALFREDEnv(selected_indexes, train_set)
    
    # 定义 Memory
    
    summarizer = BufferSummarizer(model_config=config_72_vl_ali, template_path="./RHEP/templates/prompts/ShortTermMemory.prompt")

    aggregator = ShortTermMemoryAggregator()
    
    short_term_memory = ShortTermMemory(summarizer, aggregator)
    
    memories = [short_term_memory]

    agent = RHEPAgent(
        memories,
        env,
        actor_config=config_72_vl_ali,
        critic_config=config_72_vl_ali,
        actor_prompt_path="./RHEP/templates/prompts/Planner.prompt",
        critic_prompt_path="./RHEP/templates/prompts/Critic.prompt",
        step_summarizer_config=config_72_vl_ali,
        query_generator_config=config_72_vl_ali,
        step_summarizer_prompt="./RHEP/templates/prompts/StepSumGenerator.prompt",
        query_generator_prompt="./RHEP/templates/prompts/QueryGenerator.prompt",
    )
    
    asyncio.run(agent.run("test_task_random_output_actions"))
        
    
    