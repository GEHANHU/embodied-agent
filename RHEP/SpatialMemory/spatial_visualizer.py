#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
空间记忆可视化器
为空间记忆系统提供图形化可视化支持
"""
import os
import datetime
import networkx as nx
from typing import List, Optional, Dict, Any
import logging

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

class SpatialMemoryVisualizer:
    """空间记忆可视化器"""
    
    def __init__(
        self,
        base_output_dir: str = "./visualizations",
        enable_visualization: bool = True,
        enable_chinese_font: bool = True,
        default_figsize: tuple = (14, 10),
        default_dpi: int = 300
    ):
        """
        初始化可视化器
        
        Args:
            base_output_dir: 基础输出目录
            enable_visualization: 是否启用可视化（False时跳过所有可视化操作）
            enable_chinese_font: 是否启用中文字体支持
            default_figsize: 默认图片尺寸
            default_dpi: 默认DPI
        """
        self.base_output_dir = base_output_dir
        self.enable_visualization = enable_visualization and MATPLOTLIB_AVAILABLE
        self.enable_chinese_font = enable_chinese_font
        self.default_figsize = default_figsize
        self.default_dpi = default_dpi
        
        # 创建三个不同的输出文件夹
        self.retrieval_dir = os.path.join(base_output_dir, "retrieval_buffer")
        self.update_dir = os.path.join(base_output_dir, "after_update")
        self.optimization_dir = os.path.join(base_output_dir, "after_optimization")
        
        # 确保目录存在
        if self.enable_visualization:
            self._create_output_directories()
            self._setup_matplotlib()
        
        # 内部计数器，用于文件命名
        self.retrieval_counter = 0
        self.update_counter = 0
        self.optimization_counter = 0
        
        self.logger = logging.getLogger(__name__)
    
    def _create_output_directories(self):
        """创建输出目录"""
        try:
            os.makedirs(self.retrieval_dir, exist_ok=True)
            os.makedirs(self.update_dir, exist_ok=True)
            os.makedirs(self.optimization_dir, exist_ok=True)
        except Exception as e:
            self.logger.error(f"创建输出目录失败: {e}")
            self.enable_visualization = False
    
    def _setup_matplotlib(self):
        """设置matplotlib配置"""
        if not MATPLOTLIB_AVAILABLE:
            return
            
        try:
            if self.enable_chinese_font:
                # 设置中文字体支持
                plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
                plt.rcParams['axes.unicode_minus'] = False
        except Exception as e:
            self.logger.warning(f"设置中文字体失败: {e}")
    
    def visualize_retrieval_buffer(
        self,
        graph_results: List[List[str]]
    ) -> str:
        """
        可视化retrieval_buffer中的graph_results
        
        Args:
            graph_results: 图搜索结果的三元组列表
            
        Returns:
            str: 保存的文件路径，如果未启用可视化则返回空字符串
        """
        if not self.enable_visualization:
            return ""
        

        self.retrieval_counter += 1
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"retrieval_buffer_{self.retrieval_counter:03d}_{timestamp}.png"
        filepath = os.path.join(self.retrieval_dir, filename)
        
        # 从三元组创建临时图
        temp_graph = self._create_graph_from_triplets(graph_results)

        title = f"retri (步骤 {self.retrieval_counter})"
        
        success = self._create_and_save_visualization(
            temp_graph, filepath, title
        )
        
        return filepath if success else ""
    
    def visualize_after_update(
        self,
        spatial_memory,
        filename_suffix: str = "after_update"
    ) -> Optional[str]:
        """
        更新后的空间记忆可视化
        
        Args:
            spatial_memory: SpatialMemory实例
            filename_suffix: 文件名后缀
            
        Returns:
            str: 保存的文件路径，如果可视化被禁用则返回None
        """
        if not self.enable_visualization:
            return None
        
        self.update_counter += 1
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename_suffix}_{self.update_counter:03d}_{timestamp}.png"
        filepath = os.path.join(self.update_dir, filename)
        

        # 获取当前完整图谱
        current_graph = spatial_memory.graph_db.graph

        title = f"Up (步骤 {self.update_counter})"
        
        success = self._create_and_save_visualization(
            current_graph, filepath, title
        )
        
        return filepath if success else None
    
    def visualize_after_optimization(
        self,
        current_graph_results: List[List[str]],
    ) -> str:
        """
        可视化optimization中使用的current_graph_results子图
        
        Args:
            current_graph_results: 优化过程中使用的三元组列表
        Returns:
            str: 保存的文件路径，如果未启用可视化则返回空字符串
        """
        if not self.enable_visualization:
            return ""
        

        self.optimization_counter += 1
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"after_optimization_{self.optimization_counter:03d}_{timestamp}.png"
        filepath = os.path.join(self.optimization_dir, filename)
        
        # 获取优化后的完整图谱
        current_graph = self._create_graph_from_triplets(current_graph_results)

        title = f"Optim (步骤 {self.optimization_counter})"
        
        success = self._create_and_save_visualization(
            current_graph, filepath, title
        )
        
        return filepath if success else ""
    
    def _create_graph_from_triplets(self, triplets: List[List[str]]) -> nx.DiGraph:
        """从三元组列表创建NetworkX图"""
        graph = nx.DiGraph()
        
        for triplet in triplets:
            if len(triplet) == 3:
                node_a, relation, node_b = triplet
                graph.add_edge(node_a, node_b, relation=relation)
        
        return graph
    
    def _create_and_save_visualization(
        self,
        graph: nx.DiGraph,
        filepath: str,
        title: str
    ) -> bool:
        """
        创建并保存图谱可视化
        
        Args:
            graph: 要可视化的NetworkX图
            filepath: 保存路径
            title: 图标题
            
        Returns:
            bool: 是否成功保存
        """
        if not self.enable_visualization:
            return False
        
        try:
            fig, ax = plt.subplots(1, 1, figsize=self.default_figsize)
            
            # 构建完整标题
            full_title = title
            
            fig.suptitle(full_title, fontsize=14, fontweight='bold', y=0.95)
            
            # 可视化图谱
            self._visualize_single_graph(graph, ax, f"节点: {graph.number_of_nodes()}, 边: {graph.number_of_edges()}")
            
            plt.tight_layout()
            
            # 保存图片
            plt.savefig(filepath, dpi=self.default_dpi, bbox_inches='tight')
            plt.close()  # 关闭图形释放内存
            
            return True
            
        except Exception as e:
            self.logger.error(f"创建可视化失败: {e}")
            try:
                plt.close()  # 确保图形被关闭
            except:
                pass
            return False
    
    def _visualize_single_graph(self, graph: nx.DiGraph, ax, subtitle: str = ""):
        if subtitle:
            ax.set_title(subtitle, fontsize=12, fontweight='bold')
        
        if not graph.nodes():
            ax.text(0.5, 0.5, '图谱为空', transform=ax.transAxes, 
                    ha='center', va='center', fontsize=14)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return
        
        # 使用弹簧布局
        pos = nx.spring_layout(graph, k=2, iterations=50, seed=42)
        
        # 绘制所有节点，使用统一样式
        nx.draw_networkx_nodes(graph, pos, 
                             node_color='lightblue', 
                             node_size=1500,
                             alpha=0.8, ax=ax)
        
        # 绘制边
        nx.draw_networkx_edges(graph, pos,
                             edge_color='gray',
                             width=1.5,
                             alpha=0.6,
                             arrows=True,
                             arrowsize=15,
                             arrowstyle='->', ax=ax)
        
        # 绘制节点标签
        nx.draw_networkx_labels(graph, pos,
                              font_size=8,
                              font_weight='bold', ax=ax)
        
        # 绘制边标签（关系）
        edge_labels = {}
        for u, v, d in graph.edges(data=True):
            relation = d.get('relation', '')
            if len(relation) > 10:  # 截断过长的关系名
                relation = relation[:10] + "..."
            edge_labels[(u, v)] = relation
        
        nx.draw_networkx_edge_labels(graph, pos,
                                   edge_labels,
                                   font_size=6,
                                   font_color='red', ax=ax)
        
        ax.axis('off')
    
    def create_comparison_visualization(
        self,
        graphs_data: List[Dict[str, Any]],
        output_filename: str = None
    ) -> str:
        """
        创建多个图谱的对比可视化
        
        Args:
            graphs_data: 图谱数据列表，每个元素包含{'graph': nx.DiGraph, 'title': str}
            output_filename: 输出文件名，如果为None则自动生成
            
        Returns:
            str: 保存的文件路径
        """
        if not self.enable_visualization or not graphs_data:
            return ""
        
        if output_filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"comparison_{timestamp}.png"
        
        filepath = os.path.join(self.base_output_dir, output_filename)
        
        try:
            num_graphs = len(graphs_data)
            fig, axes = plt.subplots(1, num_graphs, figsize=(self.default_figsize[0] * num_graphs / 2, self.default_figsize[1]))
            
            if num_graphs == 1:
                axes = [axes]
            
            fig.suptitle("图谱对比可视化", fontsize=16, fontweight='bold', y=0.95)
            
            for i, graph_data in enumerate(graphs_data):
                graph = graph_data['graph']
                title = graph_data.get('title', f'图谱 {i+1}')
                
                self._visualize_single_graph(graph, axes[i], title)
            
            plt.tight_layout()
            plt.savefig(filepath, dpi=self.default_dpi, bbox_inches='tight')
            plt.close()
            
            return filepath
            
        except Exception as e:
            self.logger.error(f"创建对比可视化失败: {e}")
            try:
                plt.close()
            except:
                pass
            return ""
    
    def get_visualization_stats(self) -> Dict[str, Any]:
        """获取可视化统计信息"""
        return {
            "enabled": self.enable_visualization,
            "matplotlib_available": MATPLOTLIB_AVAILABLE,
            "retrieval_count": self.retrieval_counter,
            "update_count": self.update_counter,
            "optimization_count": self.optimization_counter,
            "output_directories": {
                "base": self.base_output_dir,
                "retrieval": self.retrieval_dir,
                "update": self.update_dir,
                "optimization": self.optimization_dir
            }
        }
    
    def clear_counters(self):
        """重置计数器"""
        self.retrieval_counter = 0
        self.update_counter = 0
        self.optimization_counter = 0 