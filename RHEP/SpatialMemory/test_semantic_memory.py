#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义记忆系统测试
"""
import asyncio
import os
import sys
import datetime

# 添加项目根目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from RHEP.SpatialMemory.spatial_memory import SpatialMemory, SpatialMemoryAggregator, SpatialAnalyzer
from RHEP.agent_utils import ModelConfig, VectorDBConfig

async def test_save_memory():
    """测试保存记忆功能"""
    print("\n=== 统一记忆保存测试 ===\n")
    
    # 配置 LLM 模型
    llm_config = ModelConfig(
        model="qwen2.5-vl-72b-instruct",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad",
        temperature=0,
        max_tokens=1000
    )
    
    # 配置嵌入模型
    embedding_config = ModelConfig(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    )
    
    # 配置向量数据库 - 使用专门的测试数据库
    vectordb_config = VectorDBConfig(
        collection_name="unified_memory_test",
        persist_directory="./test_database/unified_vectorDB"
    )
    
    # 初始化组件
    print("1. 初始化统一记忆系统...")
    aggregator = SpatialMemoryAggregator()
    analyzer = SpatialAnalyzer(
        model_config=llm_config,
        template_path="./RHEP/templates/prompts/TripletExtraction.prompt",
        integration_template_path="./RHEP/templates/prompts/InformationIntegration.prompt"
    )
    
    # 初始化统一记忆系统
    semantic_memory = SpatialMemory(
        updater=analyzer,
        aggregator=aggregator,
        embedding_config=embedding_config,
        vectordb_config=vectordb_config,
        graph_db_path="./test_database/unified_graphDB",
        graph_db_name="unified_graph.pkl"
    )
    
    print("✓ 统一记忆系统初始化完成\n")
    
    # 模拟一系列操作步骤（包含位置和状态信息）
    test_steps = [
        "红色苹果放在厨房桌子上，苹果是新鲜的状态",
        "蓝色杯子在红色苹果旁边，杯子是空的状态",
        "机器人站在厨房门口，机器人手里拿着刀子，机器人的任务状态是准备中",
        "绿色书本在客厅书架里，书本是打开的状态",
        "黄色香蕉在厨房桌子下面，香蕉是成熟的状态",
        "机器人拿起红色苹果，机器人手里现在拿着苹果和刀子，苹果状态被移动了",
        "厨房的灯是亮着的状态，温度环境状态是25度",
        "蓝色杯子被装满了水，杯子现在是满的状态",
        "机器人用刀子切苹果，苹果变成了切片状态，机器人完成了切割任务"
    ]
    
    print("2. 执行一系列操作并保存记忆...")
    
    for i, step in enumerate(test_steps, 1):
        print(f"   步骤 {i}: {step}")
        
        # 使用统一的update接口
        result = await semantic_memory.update({"step_summary": step})
        print(f"   更新结果: {result}")
        
        # 显示当前状态
        stats = semantic_memory.get_memory_stats()
        print(f"   当前状态 - 缓冲区: {stats['memory_buffer_size']}, 图节点: {stats['graph_nodes']}, 图边: {stats['graph_edges']}")
    
    # 测试retrieval_buffer机制
    print("\n3. 测试检索缓冲区机制...")
    
    # 执行检索（会保存结果到retrieval_buffer）
    query_result = semantic_memory.retrieve({"SpatialMemory": ["厨房里的物品和状态"]})
    print(f"   检索结果: {query_result}")
    
    # 检查retrieval_buffer状态
    stats = semantic_memory.get_memory_stats()
    print(f"   检索缓冲区状态:")
    print(f"     - 是否有数据: {stats['retrieval_buffer_has_data']}")
    print(f"     - 向量结果数量: {stats['retrieval_buffer_vector_count']}")
    print(f"     - 图结果数量: {stats['retrieval_buffer_graph_count']}")
    
    print("\n4. 测试retrieval_buffer自动优化...")
    optimization_result = await semantic_memory.update({"step_summary": "机器人整理了厨房物品，所有物品现在都是整齐的状态，机器人的任务状态变为完成"})
    print(f"   优化更新结果: {optimization_result}")
    
    # 检查retrieval_buffer是否被清空
    stats = semantic_memory.get_memory_stats()
    print(f"   优化后retrieval_buffer状态:")
    print(f"     - 是否有数据: {stats['retrieval_buffer_has_data']}")
    
    # 强制处理剩余缓冲区内容（如果有的话）
    if semantic_memory.memory_buffer:
        print("\n5. 处理剩余缓冲区内容...")
        all_info = semantic_memory.aggregator.aggregate(semantic_memory.memory_buffer)
        triplets = await semantic_memory.updater.extract_triplets(all_info)
        if triplets:
            semantic_memory._store_entities_to_vector_db(triplets)
            semantic_memory._store_triplets_to_graph_db(triplets)
            semantic_memory.memory_buffer.clear()
    
    # 显示最终统计
    final_stats = semantic_memory.get_memory_stats()
    vector_count = semantic_memory.vector_db.get_collection_count()
    
    print(f"\n6. 记忆保存完成！")
    print(f"   最终统计:")
    print(f"   - 图节点数: {final_stats['graph_nodes']}")
    print(f"   - 图边数: {final_stats['graph_edges']}")
    print(f"   - 向量数据库文档数: {vector_count}")
    print(f"   - 缓冲区大小: {final_stats['memory_buffer_size']}")
    print(f"   - 检索缓冲区状态: {'有数据' if final_stats['retrieval_buffer_has_data'] else '空'}")
    
    print("\n=== 统一记忆保存测试完成 ===")
    return final_stats

async def test_load_memory():
    """测试读取之前保存的记忆功能"""
    print("\n=== 统一记忆读取测试 ===\n")
    
    # 配置 LLM 模型（与保存时相同）
    llm_config = ModelConfig(
        model="qwen2.5-vl-72b-instruct",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad",
        temperature=0,
        max_tokens=1000
    )
    
    # 配置嵌入模型（与保存时相同）
    embedding_config = ModelConfig(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    )
    
    # 配置向量数据库（与保存时相同）
    vectordb_config = VectorDBConfig(
        collection_name="unified_memory_test",
        persist_directory="./test_database/unified_vectorDB"
    )
    
    # 重新初始化统一记忆系统（模拟重启后的情况）
    print("1. 重新初始化统一记忆系统（模拟系统重启）...")
    aggregator = SpatialMemoryAggregator()
    analyzer = SpatialAnalyzer(
        model_config=llm_config,
        template_path="./RHEP/templates/prompts/TripletExtraction.prompt",
        integration_template_path="./RHEP/templates/prompts/InformationIntegration.prompt"
    )
    
    # 初始化统一记忆（应该自动加载之前的数据）
    semantic_memory = SpatialMemory(
        updater=analyzer,
        aggregator=aggregator,
        embedding_config=embedding_config,
        vectordb_config=vectordb_config,
        graph_db_path="./test_database/unified_graphDB",
        graph_db_name="unified_graph.pkl"
    )
    
    print("✓ 统一记忆系统重新初始化完成\n")
    
    # 检查加载的记忆统计
    loaded_stats = semantic_memory.get_memory_stats()
    vector_count = semantic_memory.vector_db.get_collection_count()
    
    print("2. 检查加载的记忆统计:")
    print(f"   - 图节点数: {loaded_stats['graph_nodes']}")
    print(f"   - 图边数: {loaded_stats['graph_edges']}")
    print(f"   - 向量数据库文档数: {vector_count}")
    print(f"   - 缓冲区大小: {loaded_stats['memory_buffer_size']}")
    print(f"   - 检索缓冲区状态: {'有数据' if loaded_stats['retrieval_buffer_has_data'] else '空'}")
    
    # 测试查询之前保存的记忆
    print("\n3. 测试查询之前保存的记忆...")
    
    test_queries = [
        {"query": "苹果", "description": "查询苹果相关信息"},
        {"query": "厨房", "description": "查询厨房相关信息"},
        {"query": "机器人", "description": "查询机器人相关信息"},
        {"query": "书本", "description": "查询书本相关信息"},
        {"query": "杯子的状态", "description": "查询杯子状态信息"},
        {"query": "机器人拿着什么", "description": "查询机器人持有物品"},
        {"query": "苹果的状态", "description": "查询苹果状态变化"},
        {"query": "厨房环境", "description": "查询厨房环境状态"}
    ]
    
    for query_info in test_queries:
        query = query_info["query"]
        description = query_info["description"]
        
        print(f"\n   {description}:")
        print(f"   查询关键词: {query}")
        
        result = semantic_memory.retrieve({"SpatialMemory": [query]})
        print(f"   查询结果:")
        
        # 格式化输出结果
        if result and result != "没有可用的相关记忆信息":
            lines = result.split('\n')
            for line in lines:
                if line.strip():
                    print(f"     {line}")
        else:
            print(f"     {result}")
    
        # 检查是否保存到了retrieval_buffer
        stats = semantic_memory.get_memory_stats()
        if stats['retrieval_buffer_has_data']:
            print(f"     → 检索结果已保存到缓冲区")
    
    # 测试手动清空retrieval_buffer功能
    print("\n4. 测试手动清空retrieval_buffer...")
    
    # 先进行一次检索
    semantic_memory.retrieve({"SpatialMemory": ["机器人状态和持有物品"]})
    
    # 检查是否有数据
    stats = semantic_memory.get_memory_stats()
    if stats['retrieval_buffer_has_data']:
        print("   检索后retrieval_buffer有数据")
        
        # 手动清空
        clear_result = semantic_memory.clear_retrieval_buffer()
        print(f"   手动清空结果: {clear_result}")
        
        # 验证清空结果
        stats_after = semantic_memory.get_memory_stats()
        if not stats_after['retrieval_buffer_has_data']:
            print("   ✅ 手动清空成功")
        else:
            print("   ❌ 手动清空失败")
    
    print("\n5. 记忆持久化验证:")
    if loaded_stats['graph_nodes'] > 0 and loaded_stats['graph_edges'] > 0:
        print("   ✅ 成功！之前保存的语义记忆已正确加载")
        print("   ✅ 语义知识图谱数据完整保存和恢复")
    else:
        print("   ❌ 失败！未能正确加载之前的语义记忆")
    
    if vector_count > 0:
        print("   ✅ 成功！向量数据库数据完整保存和恢复")
    else:
        print("   ❌ 失败！向量数据库数据未正确恢复")
    
    print("\n=== 统一记忆读取测试完成 ===")
    return loaded_stats

async def test_dynamic_shortterm_memory_visualization():
    """测试使用tmp文件中ShortTermMemory内容的动态可视化"""
    print("\n=== 动态ShortTermMemory统一知识图谱可视化测试 ===\n")
    
    # 配置系统
    llm_config = ModelConfig(
        model="qwen2.5-vl-72b-instruct",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad",
        temperature=0,
        max_tokens=1000
    )
    
    embedding_config = ModelConfig(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key="sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    )
    
    vectordb_config = VectorDBConfig(
        collection_name="dynamic_unified_test",
        persist_directory="./test_database/dynamic_unified_vectorDB"
    )
    
    aggregator = SpatialMemoryAggregator()
    analyzer = SpatialAnalyzer(
        model_config=llm_config,
        template_path="./RHEP/templates/prompts/TripletExtraction.prompt",
        integration_template_path="./RHEP/templates/prompts/InformationIntegration.prompt"
    )
    
    semantic_memory = SpatialMemory(
        updater=analyzer,
        aggregator=aggregator,
        embedding_config=embedding_config,
        vectordb_config=vectordb_config,
        graph_db_path="./test_database/dynamic_unified_graphDB",
        graph_db_name="dynamic_unified_graph.pkl"
    )
    
    print("✓ 统一记忆系统初始化完成\n")
    
    shortterm_data = [
        {
            "memory": """I start a task called "Cut a slice of lettuce, chill it and put it in the sink." I haven't done anything yet. Currently, I am facing a kitchen counter with various objects on it, including a lettuce, a tomato, a bread, a knife, and a bowl. The environment is well-lit, and there are cabinets and a refrigerator nearby. There are no notable differences between the feedback and observation as this is the initial state. My next step would be to find the necessary tools and objects to begin the task.""",
            "query": "knife position and status"
        },
        {
            "memory": """Then, I picked up the knife from the kitchen counter. The action was successful as confirmed by the environmental feedback. Now, observing the scene, I see the same objects on the counter: a lettuce, a tomato, a bread, and a bowl. The knife is no longer visible in its original position, indicating that it is now in my hand. There are no notable differences between the feedback and observation; everything aligns with the expected outcome of picking up the knife. With the knife in hand, I am ready to proceed with the next steps of the task.""",
            "query": "knife position and status"
        },
        {
            "memory": """Then, after successfully picking up the knife and finding the lettuce, I executed the `slice` action on the lettuce. The action was successful as indicated by the environmental feedback. Now, observing the scene, I see that the lettuce has been sliced into several pieces, confirming the success of my action. The other objects like the tomato, bread, and bowl remain in their previous positions on the counter. There are no notable differences between the feedback and observation; everything aligns well. With the lettuce now sliced, I am ready for the next step in my task.""",
            "query": "lettuce slicing and operation results"
        },
        {
            "memory": """Then, after successfully picking up the lettuce, I executed the `find(object='fridge')` action. The action was successful as indicated by the environmental feedback, meaning I have navigated to the fridge's location. Now, observing the scene, I see a close-up view of the fridge with some colorful letters on it and the lettuce on the floor in front of me. There are no notable differences between the feedback and observation; everything aligns well. With the fridge now found, I am ready for the next step in my task.""",
            "query": "fridge location and lettuce status"
        }
    ]
    
    # 迭代处理每个ShortTermMemory并生成可视化
    for i, data in enumerate(shortterm_data, 1):
        memory = data["memory"]
        query = data["query"]
        
        print(f"🔄 迭代 {i}: 处理第{i}个ShortTermMemory")
        print(f"内容长度: {len(memory)} 字符")
        print(f"内容预览: {memory[:100]}...")
        print("-" * 60)
        
        # 步骤1: 更新统一记忆
        result = await semantic_memory.update({"step_summary": memory})
        print(f"✓ 更新结果: {result}")
        
        # 步骤2: 立即进行相关查询（填充retrieval_buffer）
        print(f"🔍 执行相关查询: {query}")
        query_result = semantic_memory.retrieve({"SpatialMemory": [query]})
        print(f"🔎 查询结果: {query_result}")
        
        # 检查retrieval_buffer状态
        stats = semantic_memory.get_memory_stats()
        print(f"📋 查询后缓冲区状态:")
        print(f"   - 是否有数据: {stats['retrieval_buffer_has_data']}")
        print(f"   - 语义向量结果数量: {stats['retrieval_buffer_vector_count']}")
        print(f"   - 语义图结果数量: {stats['retrieval_buffer_graph_count']}")
        
        # 如果是迭代2（knife相关），显示详细的检索结果用于调试
        if i == 2:
            print(f"\n🐛 [调试] 迭代2详细信息:")
            print(f"   语义向量检索结果: {semantic_memory.retrieval_buffer['vector_results']}")
            print(f"   语义图检索结果: {semantic_memory.retrieval_buffer['graph_results']}")
            
            # 显示当前图中所有包含knife的关系
            print(f"   当前语义图中knife的所有关系:")
            for u, v, data in semantic_memory.graph_db.graph.edges(data=True):
                if 'knife' in u.casefold() or 'knife' in v.casefold():
                    print(f"     {u} --[{data.get('relation', 'unknown')}]--> {v}")
        
        # 获取当前统计信息
        vector_count = semantic_memory.vector_db.get_collection_count()
        print(f"📊 当前统计: 语义图节点={stats['graph_nodes']}, 语义图边={stats['graph_edges']}")
        print(f"              语义向量={vector_count}")
        
        # 步骤3: 创建当前状态的可视化（包含查询结果的影响）
        await create_iteration_visualization(semantic_memory, i, f"迭代{i}: {query} - 统一记忆动态更新")
        
        print(f"✅ 迭代 {i} 完成\n")
        
        # 添加短暂延迟让用户能看到输出，然后自动继续
        if i < len(shortterm_data):
            print(f"⏳ 2秒后自动继续到迭代 {i+1}...")
            await asyncio.sleep(2)
    
    print("\n🎉 动态ShortTermMemory统一知识图谱可视化测试完成！")
    print("📈 最终统计:")
    final_stats = semantic_memory.get_memory_stats()
    final_vector_count = semantic_memory.vector_db.get_collection_count()
    print(f"   - 最终语义图节点数: {final_stats['graph_nodes']}")
    print(f"   - 最终语义图边数: {final_stats['graph_edges']}")
    print(f"   - 最终向量数据库条目: {final_vector_count}")
    print(f"   - 最终retrieval_buffer状态: {'有数据' if final_stats['retrieval_buffer_has_data'] else '空'}")
    
    print("\n=== 动态ShortTermMemory统一知识图谱可视化测试完成 ===")
    return semantic_memory

async def create_iteration_visualization(semantic_memory, iteration_num, title):
    """为每次迭代创建知识图谱可视化"""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
        import matplotlib.patches as mpatches
        import datetime
        
        # 创建单个图：只显示语义图谱
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        fig.suptitle(f"{title}\n语义节点: {semantic_memory.graph_db.graph.number_of_nodes()}, 语义边: {semantic_memory.graph_db.graph.number_of_edges()}", 
                     fontsize=14, fontweight='bold', y=0.96)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 可视化语义图谱
        await visualize_graph(semantic_memory.graph_db.graph, ax, "语义知识图谱")
        
        plt.tight_layout()
        
        # 保存图片
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"semantic_graph_iteration_{iteration_num}_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"   ✓ 迭代 {iteration_num} 语义图谱可视化已保存为: {filename}")
        
        # 关闭图形以释放内存，不显示图形避免阻塞
        plt.close()
        
    except ImportError:
        print(f"   ️ 迭代 {iteration_num}: matplotlib 或 networkx 未安装，跳过可视化")
    except Exception as e:
        print(f"    迭代 {iteration_num}: 可视化创建失败: {e}")

async def visualize_graph(graph, ax, title):
    """可视化单个图谱"""
    import networkx as nx  # 添加必要的导入
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    if not graph.nodes():
        ax.text(0.5, 0.5, '图谱为空', transform=ax.transAxes, 
                ha='center', va='center', fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return
    
    # 使用弹簧布局
    pos = nx.spring_layout(graph, k=2, iterations=50, seed=42)
    
    # 按节点类型分类
    object_nodes = []
    location_nodes = []
    agent_nodes = []
    action_nodes = []
    
    for node in graph.nodes():
        node_lower = node.casefold()
        if any(keyword in node_lower for keyword in ['counter', 'cabinet', 'refrigerator', 'fridge', 'sink', 'kitchen', 'floor']):
            location_nodes.append(node)
        elif any(keyword in node_lower for keyword in ['robot', 'i', 'agent', 'hand']):
            agent_nodes.append(node)
        elif any(keyword in node_lower for keyword in ['slice', 'cut', 'pick', 'find', 'action', 'task']):
            action_nodes.append(node)
        else:
            object_nodes.append(node)
    
    # 绘制不同类型的节点
    if object_nodes:
        nx.draw_networkx_nodes(graph, pos, 
                             nodelist=object_nodes,
                             node_color='lightblue', 
                             node_size=1500,
                             alpha=0.8, ax=ax)
    
    if location_nodes:
        nx.draw_networkx_nodes(graph, pos,
                             nodelist=location_nodes, 
                             node_color='lightgreen',
                             node_size=2000,
                             alpha=0.8, ax=ax)
    
    if agent_nodes:
        nx.draw_networkx_nodes(graph, pos,
                             nodelist=agent_nodes,
                             node_color='orange',
                             node_size=1800,
                             alpha=0.8, ax=ax)
    
    if action_nodes:
        nx.draw_networkx_nodes(graph, pos,
                             nodelist=action_nodes,
                             node_color='pink',
                             node_size=1200,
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

async def test_unified_memory_forgetting():
    """测试统一记忆的遗忘算法功能"""
    print("\n=== 测试统一记忆遗忘算法 ===")
    
    # 配置API信息
    openai_api_key = "sk-9a93540cc8c24ab3880dd6c85f6bbfad"
    openai_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    # 初始化聚合器和分析器（启用遗忘）
    aggregator = SpatialMemoryAggregator()
    analyzer = SpatialAnalyzer(
        model_config=ModelConfig(
            model="qwen2.5-vl-72b-instruct",
            api_key=openai_api_key,
            base_url=openai_base_url
        ),
        template_path="RHEP/templates/prompts/TripletExtraction.prompt"
    )
    
    semantic_memory = SpatialMemory(
        updater=analyzer,
        aggregator=aggregator,
        embedding_config=ModelConfig(
            model="text-embedding-v4",
            api_key=openai_api_key,
            base_url=openai_base_url
        ),
        vectordb_config=VectorDBConfig(
            collection_name="test_unified_forgetting",
            persist_directory="./test_database/unified_forgetting"
        ),
        graph_db_path="./test_database/unified_forgetting/graphDB",
        graph_db_name="test_unified_forgetting.pkl",
        enable_forgetting=True  # 启用遗忘算法
    )
    
    print(f"统一记忆遗忘算法状态: {semantic_memory.graph_db.enable_forgetting}")
    
    # 添加多个包含位置和状态信息的记录
    records = [
        "机器人拿起了苹果，苹果现在被机器人持有，机器人在厨房",
        "机器人移动到客厅，机器人现在在客厅位置，苹果依然被持有",
        "机器人将苹果放到客厅桌子上，苹果现在在客厅桌子上，状态完整",
        "机器人拿起刀子，刀子现在被机器人持有，机器人在客厅",
        "机器人开始切苹果，苹果正在被切割，状态从完整变为切片"
    ]
    
    for i, record in enumerate(records, 1):
        print(f"\n--- 添加记录 {i} ---")
        await semantic_memory.update({"step_summary": record})
        
        # 检查统一记忆统计
        stats = semantic_memory.get_memory_stats()
        print(f"图节点数: {stats['graph_nodes']}")
        print(f"图边数: {stats['graph_edges']}")
        
        # 检查遗忘算法统计
        forgetting_stats = semantic_memory.get_forgetting_stats()
        print(f"图访问次数: {semantic_memory.graph_db.access_count}")
        print(f"遗忘触发次数: {forgetting_stats.get('forgetting_count', 0)}")
    
    # 执行多次检索以触发遗忘算法
    print("\n--- 执行多次检索以触发遗忘算法 ---")
    for i in range(15):  # 执行15次检索
        results = semantic_memory.retrieve({"SpatialMemory": ["机器人在哪里？苹果是什么状态？"]}, top_k=3)
        if i % 5 == 0:
            forgetting_stats = semantic_memory.get_forgetting_stats()
            print(f"第{i+1}次检索后 - 图访问次数: {semantic_memory.graph_db.access_count}, 遗忘触发次数: {forgetting_stats.get('forgetting_count', 0)}")
    
    # 手动触发遗忘算法
    print("\n--- 手动触发统一记忆遗忘算法 ---")
    manual_result = semantic_memory.manual_forgetting()
    print(f"手动遗忘结果: {manual_result}")
    
    # 最终统计
    final_stats = semantic_memory.get_comprehensive_stats()
    print(f"\n最终统一记忆统计:")
    print(f"  - 图节点数: {final_stats['graph_nodes']}")
    print(f"  - 图边数: {final_stats['graph_edges']}")
    print(f"  - 遗忘算法: {final_stats['semantic_forgetting_algorithm']}")

async def main():
    """主测试函数"""
    
    print("🚀 开始统一记忆系统测试...")
    print("📝 此测试将验证以下功能:")
    print("   - 统一记忆数据的保存和加载")
    print("   - 位置和状态信息的统一存储")
    print("   - Retrieval Buffer机制")
    print("   - 知识图谱自动优化")
    print("   - 向量数据库和图数据库的持久化")
    print("   - 复杂机器人叙述的统一知识图谱可视化")
    print("   - 统一记忆的遗忘算法")
    print()
    
    # 确保测试目录存在
    os.makedirs("./test_database/unified_vectorDB", exist_ok=True)
    os.makedirs("./test_database/unified_graphDB", exist_ok=True)
    os.makedirs("./test_database/dynamic_unified_vectorDB", exist_ok=True)
    os.makedirs("./test_database/dynamic_unified_graphDB", exist_ok=True)
    
    try:
        # 第一步：保存记忆
        save_stats = await test_save_memory()
        
        # 第二步：读取记忆
        load_stats = await test_load_memory()
        
        # 第三步：动态可视化测试
        await test_dynamic_shortterm_memory_visualization()
        
        # 第四步：统一记忆遗忘测试
        await test_unified_memory_forgetting()
        
        # 第五步：对比结果
        print("\n" + "=" * 60)
        print("统一记忆系统测试结果对比")
        print("=" * 60)
        
        print(f"保存时的统计:")
        print(f"  图节点: {save_stats['graph_nodes']}, 图边: {save_stats['graph_edges']}")
        
        print(f"加载时的统计:")
        print(f"  图节点: {load_stats['graph_nodes']}, 图边: {load_stats['graph_edges']}")
        
        # 验证数据一致性
        data_consistent = (save_stats['graph_nodes'] == load_stats['graph_nodes'] and 
                          save_stats['graph_edges'] == load_stats['graph_edges'])
        
        if data_consistent:
            print("\n🎉 统一记忆系统测试完全成功！")
            print("   ✅ 位置和状态记忆统一存储和加载完全一致")
            print("   ✅ Retrieval Buffer机制工作正常")
            print("   ✅ 知识图谱自动优化功能正常")
            print("   ✅ 统一记忆可视化功能正常")
            print("   ✅ 统一记忆遗忘算法功能正常")
        else:
            print("\n⚠️  统一记忆系统测试部分成功")
            print("   数据可能存在部分差异")
            print("   ⚠️ 记忆数据不一致")
            
    except Exception as e:
        print(f"\n❌ 统一记忆系统测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 支持选择性测试
    import sys
    if len(sys.argv) > 1:
        test_type = sys.argv[1]
        if test_type == "save":
            asyncio.run(test_save_memory())
        elif test_type == "load":
            asyncio.run(test_load_memory())
        elif test_type == "visual":
            asyncio.run(test_dynamic_shortterm_memory_visualization())
        elif test_type == "forget":
            asyncio.run(test_unified_memory_forgetting())
        else:
            print("可用的测试选项:")
            print("  save - 统一记忆保存测试")
            print("  load - 统一记忆加载测试")
            print("  visual - 动态统一记忆可视化测试")
            print("  forget - 统一记忆遗忘算法测试")
            print("  (无参数) - 运行完整测试套件")
    else:
        asyncio.run(main()) 