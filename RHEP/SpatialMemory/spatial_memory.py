from langchain_openai import ChatOpenAI
import re
import json
import datetime
import os
from typing import Dict, List, Optional, Any
import networkx as nx
import logging
import yaml
from RHEP.BaseModules.BaseMemory import BaseMemory
from RHEP.BaseModules.agent_general import GeneralAsyncAgent
from RHEP.BaseModules.BaseAggregator import BaseAggregator
from RHEP.SpatialMemory.vector_db import VectorDB
from RHEP.SpatialMemory.graph_db import GraphDB
from RHEP.Datas.ModuleLogger import ModuleLogger
from RHEP.agent_utils import ModelConfig, VectorDBConfig
from RHEP.SpatialMemory.spatial_visualizer import SpatialMemoryVisualizer

# 1. TODO: Optimize 用的 additional retrieve 算法改到统一用 retireve 来实现 - 推荐做法：retrieve 的 k-hop 只提取有关的节点。提取出所有有关节点之间的relationship。以此构成子图。
# 2. TODO: Spatial Memory 只用一个 triple graph db。不要 state。
# 3. TODO: 考虑新加入的节点不要直接写进去，等optimize之后再写进去 (recommand)
# 4. TODO: Aggregate 改进 (雷)
# 5. TODO: Log 输入输出

class SpatialMemoryAggregator(BaseAggregator):
    """空间记忆聚合器，处理位置和状态信息的聚合"""
    
    def __init__(
            self,
            max_relations = 50
        ):
        super().__init__()
        self.max_relations = max_relations
        
    def _format_retrieval_results(self, graph_results: List[List[str]]) -> str:
        """
        格式化检索结果以便展示。
        
        Args:
            vector_results (List[str]): 向量搜索结果
            graph_results (List[List[str]]): 图搜索结果
            
        Returns:
            str: 格式化的结果字符串
        """
        result = "\n"
        for i, triplet in enumerate(graph_results[-self.max_relations:], 1):
            result += f"{i}. {triplet[0]} {triplet[1]} {triplet[2]}\n"
        
        return result.strip()

    def aggregate(self, info: list) -> str:
        """
        聚合信息列表为格式化字符串
        
        Args:
            info (list): 要聚合的信息列表
            
        Returns:
            str: 聚合后的字符串信息
        """
        return self._format_retrieval_results(info)


class SpatialAnalyzer(GeneralAsyncAgent):

    def __init__(self, model_config: ModelConfig, template_path: str, 
                 integration_template_path: Optional[str] = None):
        """
        Args:
            model_config (ModelConfig): LLM模型配置
            template_path (str): 三元组提取的提示模板路径
            integration_template_path (str, optional): 信息整合的提示模板路径
        """
        super().__init__(model_config, template_path)
        self.integration_template_path = integration_template_path
        
        # 读取整合模板
        if integration_template_path:
            with open(integration_template_path, "r", encoding='utf-8') as fp:
                self.integration_template = fp.read()
        else:
            self.integration_template = None
    
    async def extract_triplets(
            self, 
            aggregated_info: str, 
            possible_objects : str # additional object information
        ) -> List[List[str]]:
        """
        从聚合信息中提取三元组（包含位置和状态信息）
        
        Args:
            aggregated_info (str): 聚合信息字符串
            
        Returns:
            List[List[str]]: 提取的三元组列表
        """
        params = {
            "aggregated_info": aggregated_info,
            "possible_objects": possible_objects
        }
        
        try:
            response = await self.async_create_completion(params)
            triplets = self._parse_triplets_response(response)
            
            # 添加调试日志
            if not triplets:
                # TODO: 加logger
                pass
            
            return triplets
        except Exception as e:
            # TODO: 加logger
            return []

    async def integrate_and_extract(
            self, 
            entities: List[str], 
            relationships: List[List[str]], 
            triplets: List[List[str]], 
            step_summary: str, 
            knowledge_content: str, 
            possible_objects : str # additional object infomation
        ) -> Dict[str, Any]:
        """
        分析并整合空间信息，返回优化建议
        """
        
        # 格式化参数以匹配模板期望的格式
        entities_str = "\n".join([f"- {entity}" for entity in entities]) if entities else "no relation entities"
        relationships_str = "\n".join([f"- {rel[0]} --[{rel[1]}]--> {rel[2]}" for rel in relationships]) if relationships else "no relation relationships"
        new_realtionships_str = "\n".join([f"- {rel[0]} --[{rel[1]}]--> {rel[2]}" for rel in triplets]) if triplets else "no new relationships"

        params = {
            "vector_search_entities": entities_str,
            "graph_search_relationships": relationships_str,
            "new_relationships": new_realtionships_str,
            "this_step_summary": step_summary,
            "knowledge_content": knowledge_content,
            "possible_objects": possible_objects
        }

        try:
            old_template = self.template
            self.template = self.integration_template
            
            response = await self.async_create_completion(params)
            
            self.template = old_template
            
            optimization_result = self._parse_optimization_response(response)
            return optimization_result
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.template = old_template
            return {"new_graph": []}
    
    def _parse_triplets_response(self, response: str) -> List[List[str]]:
        """解析三元组响应"""
        try:
            response = response.strip()
            
            # 处理可能被markdown代码块包裹的JSON
            if response.startswith('```json') and response.endswith('```'):
                response = response[7:-3].strip()  # 移除```json和```
            elif response.startswith('```') and response.endswith('```'):
                response = response[3:-3].strip()  # 移除```
            
            triplet_objects = json.loads(response)
            
            valid_triplets = []
            if isinstance(triplet_objects, list):
                for obj in triplet_objects:
                    if isinstance(obj, dict) and all(key in obj for key in ['node_a', 'relation', 'node_b']):
                        node_a = str(obj['node_a']).strip()
                        relation = str(obj['relation']).strip()
                        node_b = str(obj['node_b']).strip()
                        
                        if node_a and relation and node_b:
                            valid_triplets.append([node_a, relation, node_b])
            
            return valid_triplets
        except json.JSONDecodeError as e:
            # TODO: 加logger
            return []
        except Exception as e:
            # TODO: 加logger
            return []

    def _parse_optimization_response(self, response: str) -> Dict[str, Any]:
        """解析优化响应"""
        try:
            response = response.strip()
            # 处理可能被markdown代码块包裹的JSON
            if response.startswith('```json') and response.endswith('```'):
                response = response[7:-3].strip()  # 移除```json和```
            elif response.startswith('```') and response.endswith('```'):
                response = response[3:-3].strip()  # 移除```
            
            result = json.loads(response)

            # 检查是否有new_graph字段（与prompt期望的格式一致）
            if isinstance(result, dict) and "new_graph" in result:
                new_relationships = []
                new_graph_content = result["new_graph"]

                if isinstance(result["new_graph"], list):
                    for i, rel_obj in enumerate(result["new_graph"]):
                        if isinstance(rel_obj, dict) and all(key in rel_obj for key in ['node_a', 'relation', 'node_b']):
                            node_a = str(rel_obj['node_a']).strip()
                            relation = str(rel_obj['relation']).strip()
                            node_b = str(rel_obj['node_b']).strip()
                            
                            if node_a and relation and node_b:
                                new_relationships.append([node_a, relation, node_b])

                return {
                    "new_graph": new_relationships
                }
            else:
                return {"new_graph": []}
                
        except json.JSONDecodeError as e:
            return {"new_graph": []}
        except Exception as e:
            return {"new_graph": []}


class SpatialMemory(BaseMemory):
    """统一的空间记忆系统，同时处理位置和状态信息"""

    def __init__(
        self, 
        updater: SpatialAnalyzer,
        aggregator: SpatialMemoryAggregator,
        embedding_config: ModelConfig,
        vectordb_config: VectorDBConfig,
        logging_path : str,
        graph_db_path: str = "./database/graphDB",
        graph_db_name: str = "spatial_graph.pkl",
        memory_path: str = None,
        enable_forgetting: bool = False,
        enable_visualization: bool = False,
        visualization_config: Optional[Dict[str, Any]] = None,
        graph_search_top_k: int = 5,
        graph_search_adj_degree: int = 4,
    ) -> None:
        """
        初始化统一的空间记忆系统。
        
        Args:
            updater: 统一分析器实例
            aggregator: 统一聚合器实例  
            embedding_config: 嵌入模型配置
            vectordb_config: 向量数据库配置
            graph_db_path: 图数据库存储路径
            graph_db_name: 图数据库文件名
            memory_path: 记忆存储路径
            enable_forgetting: 是否启用遗忘算法
            logging_path: log 应该保存在哪个dir下?
            enable_visualization: 是否启用可视化器
            visualization_config: 可视化器配置
        """
        super().__init__(updater, aggregator, memory_path)
        self.updater: SpatialAnalyzer = updater
        self.aggregator: SpatialMemoryAggregator = aggregator
        
        self.memory_buffer = []

        self.graph_search_top_k = graph_search_top_k
        self.graph_search_adj_degree = graph_search_adj_degree
        
        # 检索结果临时缓冲区
        self.retrieval_buffer = {
            'query': None,
            'vector_results': None,
            'graph_results': None
        }
        
        # 向量数据库
        self.vector_db = VectorDB(
            embedding_conf=embedding_config,
            vectordb_conf=vectordb_config
        )
        
        # 图数据库
        os.makedirs(graph_db_path, exist_ok=True)
        self.graph_db = GraphDB(
            db_path=graph_db_path,
            db_name=graph_db_name,
            enable_forgetting=enable_forgetting
        )
        
        self.logger = ModuleLogger(ckpt_path=logging_path, record_name = "spatial_memory.txt")
        
        self.local_step = 0 # 我们以 retrieve 算一个 step
        
        # 加载现有数据库
        self._load_existing_graph()
        
        # 初始化可视化器（可选）
        if enable_visualization:
            viz_config = visualization_config or {}
            self.visualizer = SpatialMemoryVisualizer(
                base_output_dir=viz_config.get('output_dir', './visualizations'),
                enable_visualization=True,
                enable_chinese_font=viz_config.get('enable_chinese_font', True)
            )
        else:
            self.visualizer = None

    def _load_existing_graph(self):
        try:
            if os.path.exists(self.graph_db.db_path):
                import pickle
                with open(self.graph_db.db_path, "rb") as f:
                    self.graph_db.graph = pickle.load(f)
            else:
                self.graph_db.graph = nx.DiGraph()
        except Exception as e:
            self.graph_db.graph = nx.DiGraph()
            
    def __aggregate(self, info: list) -> str:
        """
        聚合信息列表为格式化字符串
        
        Args:
            info (list): 要聚合的信息列表
            
        Returns:
            str: 聚合后的字符串信息
        """
        if not info:
            return ""
        
        # 格式化动作序列
        aggregated_info = ""
        for i, action in enumerate(info): # No 'i' needed here!
            aggregated_info += f"{action}\n"
        return aggregated_info.strip()
        

    def need_update(self) -> bool:
        """
        检查记忆是否需要更新。
        
        Returns:
            bool: 永远返回True，每次有新信息都立即更新
        """
        return True
    

        
    def __log_info(self, infos : dict, graph : list[list[str]] = None) -> None:
        '''
        将 dictiona中传入的info log进去
        '''
        log_info = json.dumps( 
                infos,# objects太长了
                indent=2,
                ensure_ascii=False, # 允许中文/Unicode显示（代替allow_unicode）
                sort_keys=False    # 保持键的原始顺序
            )
        self.logger.log(log_info, self.local_step)
    
    async def update(self, infos: Dict[str, Any]) -> List[bool]:
        """
        从step_summary中提取并更新记忆（包含位置和状态信息）。
        
        Args:
            infos (Dict[str, Any]): 输入信息字典
                - {'step_summary': str} - 步骤总结
                - 或者直接传入字符串，会视为step_summary
                
        Returns:
            List[bool]: 更新成功状态列表
        """
        
        log_memory_buffer = ['No memory buffer'] # 如果有，记录memory buffer
        
        try:
            results = []
            update_success = False  # 初始化更新状态
            triplets = []  # 初始化三元组列表
            
            # 确定输入信息
            if isinstance(infos, str):
                step_summary = infos
            elif isinstance(infos, dict):
                if 'step_summary' in infos:
                    step_summary = infos['step_summary']
                if 'possible_objects' in infos:
                    possible_objects = infos['possible_objects']
            else:
                return [False]
            
            if not step_summary:
                return [False]

            # 添加到记忆缓冲区
            self.memory_buffer.append(step_summary)
            
            if self.need_update():

                # 聚合所有缓冲区信息
                
                log_memory_buffer = self.memory_buffer.copy()
                
                all_info = self.__aggregate(self.memory_buffer)

                triplets = await self.updater.extract_triplets(aggregated_info = all_info, possible_objects = possible_objects)
                
                if triplets:
                    vector_success = self._store_entities_to_vector_db(triplets)
                    # 现在同时存储节点和关系，避免孤立节点
                    node_success = self._sotre_node_to_graph_db(triplets)
                    # graph_success = self._store_triplets_to_graph_db(triplets)

                    self.memory_buffer.clear()
                    update_success = vector_success and node_success
                    
                    # 记录更新状态详情
                    update_status = {
                        "vector_success": vector_success,
                        "node_success": node_success,
                        "update_success": update_success,
                        "triplets_count": len(triplets)
                    }

                    # 如果更新成功且有检索缓冲区，将新加入的实体和关系添加到现有结果中
                    if update_success and self.retrieval_buffer['query']:
                        # 提取新的实体并添加到vector_results（确保标准化）
                        new_entities = []
                        for triplet in triplets:
                                # 使用标准化方法处理实体名称
                                entity1 = self._standardize_entity_name(triplet[0])
                                entity2 = self._standardize_entity_name(triplet[2])
                                new_entities.append(entity1)  # 标准化实体1
                                new_entities.append(entity2)  # 标准化实体2
                        
                        # 初始化vector_results（如果为空）并添加新实体
                        if self.retrieval_buffer['vector_results'] is None:
                            self.retrieval_buffer['vector_results'] = []
                        
                        # 去重合并新实体（确保现有实体也被标准化）
                        existing_entities = set([entity.strip().casefold() for entity in self.retrieval_buffer['vector_results']])
                        for entity in set(new_entities):
                            if entity not in existing_entities:
                                self.retrieval_buffer['vector_results'].append(entity)
                        
                        # 初始化graph_results（如果为空）并添加新关系
                        if self.retrieval_buffer['graph_results'] is None:
                            self.retrieval_buffer['graph_results'] = []
                        
                    results.append(update_success)
                else:
                    update_success = False
                    update_status = {
                        "update_success": False,
                        "reason": "no_triplets_extracted",
                        "triplets_count": 0
                    }
                    results.append(False)
            else:
                update_success = True  # 不需要更新也算成功
                update_status = {
                    "update_success": True,
                    "reason": "no_update_needed",
                    "memory_buffer_empty": len(self.memory_buffer) == 0
                }
                results.append(True)
            
            # 执行知识图谱优化（如果有缓存的检索结果）
            if self.retrieval_buffer['query'] and self.updater.integration_template_path:
                optimization_result = await self._perform_optimization(triplets, all_info, possible_objects = possible_objects) #内含可视化操作
                results.append(optimization_result)
                
                # 优化完成后清空检索缓冲区
                self.clear_retrieval_buffer()
            elif self.retrieval_buffer['query'] is None and triplets is not None:
                graph_success = self._store_triplets_to_graph_db(triplets)

            # log
            log_infos = {
                "memory_buffer": log_memory_buffer,
                "triplets": triplets,
                "update_status": update_status if 'update_status' in locals() else None
            }
            
            self.__log_info(log_infos)
            
            # 可视化after_update（如果启用且有更新）
            if self.visualizer and update_success:
                # 生成after_update可视化
                filepath = self.visualizer.visualize_after_update(
                    spatial_memory=self
                )

            return results
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            return [False]
    
    def _standardize_entity_name(self, entity: str) -> str:
        """
        标准化实体名称，将单独的 'i' 转换为 'I'
        
        Args:
            entity (str): 原始实体名称
            
        Returns:
            str: 标准化后的实体名称
        """
        entity = entity.strip()
        if entity.casefold() == 'i':
            return 'I'
        return entity.casefold()

    def _store_entities_to_vector_db(self, triplets: List[List[str]]) -> bool:
        """
        将实体存储到向量数据库。
        
        Args:
            triplets (List[List[str]]): 三元组列表
            
        Returns:
            bool: 存储成功返回True，否则返回False
        """
        try:
            entities = set()
            for triplet in triplets:
                # 标准化实体名称（将 'i' 转换为 'I'）
                entity1 = self._standardize_entity_name(triplet[0])
                entity2 = self._standardize_entity_name(triplet[2])
                entities.add(entity1)  # 实体1
                entities.add(entity2)  # 实体2
            
            success_count = 0
            failed_entities = []
            
            for entity in entities:
                try:
                    result = self.vector_db.insert_message2DB(entity)
                    if result:
                        success_count += 1
                    else:
                        failed_entities.append(entity)
                except Exception as e:
                    failed_entities.append(entity)
                    # 记录单个实体存储失败
                    self.__log_info({
                        "vector_db_entity_error": entity,
                        "error": str(e)
                    })
            
            # 如果有失败的实体，记录汇总信息
            if failed_entities:
                self.__log_info({
                    "vector_db_summary": {
                        "success_count": success_count,
                        "failed_count": len(failed_entities),
                        "failed_entities": failed_entities
                    }
                })
            
            return success_count > 0
            
        except Exception as e:
            # 记录向量数据库操作异常
            self.__log_info({
                "vector_db_critical_error": str(e),
                "operation": "_store_entities_to_vector_db"
            })
            return False
        
    def _sotre_node_to_graph_db(self, nodes: List[List[str]]) -> bool:
        '''
        将节点插入进Graph中

        Args:
            node (list[str]): 节点列表
            
        Returns:
            bool: 存储成功返回True，否则返回False
        '''
        try:
            if not nodes:
                return False
            
            for node in nodes:
                # 标准化节点名称（将 'i' 转换为 'I'），保持标准化后的大小写
                node_a = self._standardize_entity_name(node[0])
                node_b = self._standardize_entity_name(node[2])
                
                if node_a not in self.graph_db.graph.nodes:
                    self.graph_db.add_node(node_a)
                if node_b not in self.graph_db.graph.nodes:
                    self.graph_db.add_node(node_b)

            return True
        except Exception as e:
            # 记录图数据库节点存储异常
            self.__log_info({
                "graph_db_node_error": str(e),
                "operation": "_sotre_node_to_graph_db"
            })
            return False
    
    def _store_triplets_to_graph_db(self, triplets: List[List[str]]) -> bool:
        """
        将三元组存储到知识图谱。
        
        Args:
            triplets (List[List[str]]): 三元组列表
            
        Returns:
            bool: 存储成功返回True，否则返回False
        """
        try:
            if not triplets:
                return False
            
            sub_graph_dict = []
            for triplet in triplets:
                if len(triplet) == 3:
                    entity1, relation, entity2 = triplet
                    # 标准化实体名称（将 'i' 转换为 'I'），保持标准化后的大小写
                    standardized_entity1 = self._standardize_entity_name(entity1)
                    standardized_entity2 = self._standardize_entity_name(entity2)
                    
                    standardized_triplet = {
                        "node_a": standardized_entity1,  # 保持标准化后的大小写
                        "relation": relation.strip().casefold(),
                        "node_b": standardized_entity2   # 保持标准化后的大小写
                    }
                    sub_graph_dict.append(standardized_triplet)
                    

            if sub_graph_dict:
                sub_graph = self.graph_db.create_sub_graph(sub_graph_dict)
                self.graph_db.merge_graph(sub_graph, save_graph=True)
                return True
            else:
                return False
                
        except Exception as e:
            # TODO: add logger
            return False
    
    async def _perform_optimization(
            self, 
            triplets: List[List[str]],
            step_summary : str, 
            possible_objects : str # additional object input
        ) -> bool:
        """
        执行知识图谱优化
        删掉所有已经变得过时的信息
        """
        try:

            # 提取当前步中retrieve出来的信息（上一步的旧信息）
            query = self.retrieval_buffer['query']
            vector_results = self.retrieval_buffer['vector_results'] or []
            graph_results = self.retrieval_buffer['graph_results'] or []
            
            # 补充新写入的相关信息(将上一次索引的一些节点和关系和新写入的图的节点和关系进行一次补全，也就是补充上一次buffer中的时序信息(最新增加的一些边和节点))
            current_graph_results = self._get_enhanced_graph_results(
                vector_results, graph_results
            )
            # 现在的current_graph是不包含新的节点的完整 **旧** 图

            # 将这张旧图在原来的图中把这个旧图中的所有边都删掉
            self.graph_db.delete_relationships(current_graph_results)
            
            # log优化前的状态
            pre_optimization_log = {
                "optimization_query": query,
                "vector_results": vector_results,
                "original_graph_results": graph_results,
                "enhanced_graph_results": current_graph_results,
                "enhanced_relationships_count": len(current_graph_results),
                "all_extracted_triplets": triplets,
                "optimization_step": "pre_optimization"
            }
            self.__log_info(pre_optimization_log)
            # 只传递真正的新关系给LLM进行优化
            knowledge_content = ""
            try:
                with open("RHEP/templates/Knowledge/knowledge.txt", 'r', encoding='utf-8') as f:
                    knowledge_content = f.read()
            except Exception as e:
                # 如果文件读取失败，使用空字符串作为默认值
                knowledge_content = ""
            optimization_result = await self.updater.integrate_and_extract(
                vector_results, current_graph_results, triplets, step_summary, knowledge_content, possible_objects = possible_objects
            )
            
            # log优化结果和冲突识别
            optimization_log = {
                "new_graph": optimization_result,
                "new_graph_step": "gen new graph"
            }
            self.__log_info(optimization_log)
            
            # 应用优化建议
            optimization_applied = self._apply_optimization_suggestions(
                optimization_result
            )
            
            # 可视化after_optimization（如果启用且优化成功）
            if self.visualizer and optimization_applied:
                # 保存优化结果供可视化使用
                self._last_optimization_result = optimization_result
                self._last_optimization_summary = {
                    "optimization_applied": optimization_applied,
                    "step": self.local_step
                }
                
                filepath = self.visualizer.visualize_after_optimization( # 这里的optimiz是指补全整子张图之后。
                    current_graph_results=current_graph_results,
                )

            return optimization_applied
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False
    
    def _get_enhanced_graph_results(self, vector_results: List[str],
                                  graph_results: List[List[str]]) -> List[List[str]]:
        """
        增强图搜索结果，基于已有的vector_results和graph_results构建完整的相关子图。
        
        Args:
            query (str): 原始查询字符串 (上一步的)
            vector_results (List[str]): 向量搜索结果 (包含查询结果和新更新的实体)
            graph_results (List[List[str]]): 图搜索结果 (包含查询结果和新更新的关系)
            
        Returns:
            List[List[str]]: 增强后的图搜索结果，包含原有结果和补全的相关关系
        """
        try:
            # 收集所有相关实体节点
            relevant_nodes = set()
            
            # 1. 添加vector_results中的实体（标准化）
            for entity in vector_results:
                standardized_entity = self._standardize_entity_name(entity.strip())
                relevant_nodes.add(standardized_entity)
            
            # 2. 添加graph_results中出现的所有节点（标准化）
            for triplet in graph_results:
                if len(triplet) >= 3:
                    node_a = self._standardize_entity_name(triplet[0].strip())
                    node_b = self._standardize_entity_name(triplet[2].strip())
                    relevant_nodes.add(node_a)  # node_a
                    relevant_nodes.add(node_b)  # node_b
            
            # # 3. 添加查询中的关键词作为潜在实体（长度>2的词）
            # query_words = query.casefold().split()
            # query_entities = []
            # for word in query_words:
            #     if len(word) > 2:
            #         relevant_nodes.add(word)
            #         query_entities.append(word)
            
            # log收集的节点信息
            node_collection_log = {
                "operation": "collect_relevant_nodes",
                "relevant_nodes": list(relevant_nodes),
                "nodes_from_vector": len(vector_results),
                "nodes_from_graph": len(set([t[0] for t in graph_results] + [t[2] for t in graph_results if len(t) >= 3])),
                "total_relevant_nodes": len(relevant_nodes)
            }
            self.__log_info(node_collection_log)
            
            # 4. 构建这些相关节点的完整子图
            # 首先检查哪些节点在图数据库中实际存在
            existing_nodes = set()
            for node in relevant_nodes:
                if node in self.graph_db.graph.nodes:
                    existing_nodes.add(node)
            
            if not existing_nodes:
                no_nodes_log = {
                    "graph_enhancement_result": "no_existing_nodes",
                    "returning_original_results": True
                }
                self.__log_info(no_nodes_log)
                return graph_results.copy()
            
            # 5. 获取这些节点构成的子图
            subgraph = self.graph_db.graph.subgraph(existing_nodes)
            
            # 6. 提取子图中的所有关系三元组
            enhanced_relationships = []
            
            # 保留原有的graph_results
            existing_relationships = set()
            for rel in graph_results:
                enhanced_relationships.append(rel)
                existing_relationships.add(tuple(rel))
            
            # 添加子图中的新关系
            new_relationships = []
            for u, v, data in subgraph.edges(data=True):
                relation = data.get('relation', 'unknown')
                relationship = [u, relation, v]
                
                # 避免重复添加
                if tuple(relationship) not in existing_relationships:
                    enhanced_relationships.append(relationship)
                    existing_relationships.add(tuple(relationship))
                    new_relationships.append(relationship)
            
            # log最终增强结果
            enhancement_complete_log = {
                "graph_enhancement_complete": True,
                "subgraph_nodes": len(subgraph.nodes),
                "subgraph_edges": len(subgraph.edges),
                "original_relationships": len(graph_results),
                "new_relationships_found": len(new_relationships),
                "new_relationships": new_relationships,
                "total_enhanced_relationships": len(enhanced_relationships)
            }
            self.__log_info(enhancement_complete_log)
            
            return enhanced_relationships
            
        except Exception as e:
            # 如果增强过程失败，返回原始结果
            import traceback
            traceback.print_exc()
            return graph_results.copy()

    def _apply_optimization_suggestions(self, optimization_result: Dict[str, Any]) -> bool:
        """
        将优化建议应用到空间知识图谱和向量数据库。
        
        Args:
            optimization_result (Dict[str, Any]): 来自LLM的优化建议
            
        Returns:
            bool: 应用的优化摘要
        """
        
        relationship_deleted = False  # 跟踪是否有关系被删除
        
        try:

            if optimization_result.get("new_graph"):
                new_graph = optimization_result["new_graph"]

                # 将新关系存储到图数据库
                if new_graph:
                    # 将List[List[str]]格式转换为create_sub_graph期望的list[dict[str, str]]格式
                    sub_graph_dict = []
                    for triplet in new_graph:
                        if len(triplet) == 3:
                            entity1, relation, entity2 = triplet
                            # 标准化实体名称
                            standardized_entity1 = self._standardize_entity_name(entity1)
                            standardized_entity2 = self._standardize_entity_name(entity2)
                            
                            standardized_triplet = {
                                "node_a": standardized_entity1,
                                "relation": relation.strip().casefold(),
                                "node_b": standardized_entity2
                            }
                            sub_graph_dict.append(standardized_triplet)
                    
                    if sub_graph_dict:
                        # 创建新的子图并合并到主图中
                        sub_graph = self.graph_db.create_sub_graph(sub_graph_dict)
                        self.graph_db.merge_graph(sub_graph, save_graph=True)

            # 优化完成后清理孤立节点
            isolated_nodes = self.graph_db.delete_isolated_nodes()
            return True
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False
    
    def clear_retrieval_buffer(self) -> bool:
        """
        清空检索缓冲区。
        
        Returns:
            bool: 缓冲区清空成功返回True
        """
        try:
            self.retrieval_buffer = {
                'query': None,
                'vector_results': None,
                'graph_results': None
            }
            return True
        except Exception as e:
            return False

    def get_memory_stats(self) -> Dict[str, Any]:
        """
        获取综合记忆统计信息。
        
        Returns:
            Dict[str, Any]: 包含空间记忆统计的字典
        """
        stats = {
            # 空间记忆统计
            "graph_nodes": self.graph_db.graph.number_of_nodes(),
            "graph_edges": self.graph_db.graph.number_of_edges(),
            "memory_buffer_size": len(self.memory_buffer),
            
            # 通用统计
            "retrieval_buffer_has_data": bool(self.retrieval_buffer['query']),
            "retrieval_buffer_vector_count": len(self.retrieval_buffer['vector_results']) if self.retrieval_buffer['vector_results'] else 0,
            "retrieval_buffer_graph_count": len(self.retrieval_buffer['graph_results']) if self.retrieval_buffer['graph_results'] else 0
        }
        return stats

    def save(self):
        """
        保存记忆数据，包括当前状态缓冲区和检索缓冲区。
        """
        try:
            if not self.memory_path:
                self.memory_path = "./database/unified_memory_data.json"
            
            # 确保目录存在
            os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
            
            # 准备要保存的数据
            save_data = {
                "memory_buffer": self.memory_buffer,
                "retrieval_buffer": self.retrieval_buffer,
                "memory_stats": self.get_memory_stats(),
                "timestamp": datetime.datetime.now().isoformat()
            }
            
            # 保存到JSON文件
            with open(self.memory_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
            
            # 图数据库自己有保存机制
            self.graph_db._save_graph()
            
            return True
            
        except Exception as e:
            return False

    def load(self):
        """
        加载记忆数据，包括缓冲区数据。
        """
        try:
            if not self.memory_path:
                self.memory_path = "./database/unified_memory_data.json"
            
            # 检查文件是否存在
            if not os.path.exists(self.memory_path):
                return False
            
            # 从JSON文件加载数据
            with open(self.memory_path, 'r', encoding='utf-8') as f:
                load_data = json.load(f)
            
            # 恢复缓冲区
            self.memory_buffer = load_data.get("memory_buffer", [])
            
            # 恢复检索缓冲区
            retrieval_buffer = load_data.get("retrieval_buffer", {})
            self.retrieval_buffer = {
                'query': retrieval_buffer.get('query', None),
                'vector_results': retrieval_buffer.get('vector_results', None),
                'graph_results': retrieval_buffer.get('graph_results', None)
            }
            
            self._load_existing_graph()
            return True
            
        except Exception as e:
            return False

    # === 测试 ===
    def get_forgetting_stats(self) -> Dict[str, Any]:
        """
        获取遗忘算法统计。
        
        Returns:
            Dict[str, Any]: 包含遗忘算法统计的字典
        """
        return self.graph_db.get_forgetting_stats()
    
    def manual_forgetting(self) -> Dict[str, Any]:
        """
        手动执行遗忘算法。
        这个方法允许你手动触发遗忘算法以测试其效果。
        同时会同步删除向量数据库中的实体。
        
        Returns:
            Dict[str, Any]: 包含向量数据库清理的遗忘操作结果
        """
        graph_result = self.graph_db.manual_forgetting()
        
        # 如果图数据库的遗忘算法执行成功，并且有节点被删除
        if (graph_result.get("success") and 
            graph_result.get("removed_node_list")):
            
            removed_nodes = graph_result["removed_node_list"]
            
            # 同步删除向量数据库中的对应实体
            try:
                vector_delete_success = self.vector_db.delete_entities(removed_nodes)
                
                # 添加向量数据库删除结果到返回值
                graph_result["vector_db_deletion"] = {
                    "attempted": len(removed_nodes),
                    "success": vector_delete_success,
                    "deleted_entities": removed_nodes if vector_delete_success else []
                }
                    
            except Exception as e:
                graph_result["vector_db_deletion"] = {
                    "attempted": len(removed_nodes),
                    "success": False,
                    "error": str(e)
                }
        else:
            # 如果没有节点被删除，添加相应信息
            graph_result["vector_db_deletion"] = {
                "attempted": 0,
                "success": True,
                "deleted_entities": []
            }
        
        return graph_result
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """
        获取包括遗忘算法数据的综合记忆统计。
        
        Returns:
            Dict[str, Any]: 综合统计字典
        """
        basic_stats = self.get_memory_stats()
        spatial_forgetting_stats = self.get_forgetting_stats()
        
        # 合并统计
        comprehensive_stats = {
            **basic_stats,
            "spatial_forgetting_algorithm": spatial_forgetting_stats,
            "vector_db_count": getattr(self.vector_db, 'get_collection_count', lambda: 0)(),
        }
        
        return comprehensive_stats

    @property
    def spatial_vector_db(self):
        return self.vector_db
    
    @property 
    def spatial_graph_db(self):
        return self.graph_db

    def _get_queries(self, queries: list) -> str:

        query_text = ""
        for query in queries:
            query_text += query + "\n"

        return query_text.strip()

    def retrieve(self, queries: Dict[str, list]) -> str:
        """
        从统一的空间记忆系统中检索信息（包含位置和状态信息）。
        
        Args:
            queries (Dict[str, Any]): 包含'query'键的查询参数

        Returns:
            str: 格式化的检索结果
        """
        self.local_step += 1 # 我们以 retrieve 为准计算每个step
        
        # 初始化变量，确保在所有代码路径中都有定义
        vector_results = []
        graph_results = []
        query_text = ""
        
        try:
            if self.name in queries and queries[self.name]:
                # query_text = queries['query']
                query_text = self._get_queries(queries[self.name])

                # 向量搜索
                vector_results = self.vector_db.search_DB(query_text, k=self.graph_search_top_k)

                if vector_results:
                    before_access_count = self.graph_db.access_count
                    graph_results = self.graph_db.search_graph(vector_results, adj_degree=self.graph_search_adj_degree)

                    # 检查是否触发了遗忘算法 
                    if (self.graph_db.enable_forgetting and 
                        self.graph_db.access_count % 10 == 0 and
                        self.graph_db.access_count != before_access_count):
                        self._sync_vector_db_cleanup()

                # 存储检索结果到缓冲区
                self.retrieval_buffer = {
                    'query': query_text,
                    'vector_results': vector_results,
                    'graph_results': graph_results
                }

                # 可视化retrieval_buffer（如果启用）
                if self.visualizer:
                    filepath = self.visualizer.visualize_retrieval_buffer(
                        graph_results=graph_results
                    )

                # log
                log_infos = {
                    "query_text": query_text,
                    "vector_results": vector_results,
                    "graph_results": graph_results
                }
                
                self.__log_info(log_infos)
                
                # 格式化并返回检索结果
                if graph_results:
                    return self.aggregator.aggregate(graph_results)
                else:
                    return "No relevant relationships found."
            
            # 如果没有匹配的查询名称
            return "No relevant memory information."
            
        except Exception as e:
            # TODO: add logger
            import traceback
            traceback.print_exc()
            return f"retrieve memory failed: {e}"

    def _sync_vector_db_cleanup(self):
        """
        同步向量数据库清理。
        检查图数据库中不存在的实体，并从向量数据库中删除它们。
        """
        try:
            # 获取图数据库中的所有节点
            graph_nodes = set(self.graph_db.graph.nodes())
            
            # 获取向量数据库中的所有实体
            vector_entities = set(self.vector_db.message_set.keys())
            
            # 找到在向量数据库中但不在图数据库中的实体
            orphaned_entities = vector_entities - graph_nodes
            
            if orphaned_entities:
                orphaned_list = list(orphaned_entities)
                delete_success = self.vector_db.delete_entities(orphaned_list)

        except Exception as e:
            # TODO: add logger
            print(f"clean up vector db failed: {e}")