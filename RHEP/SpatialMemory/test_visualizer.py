#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义记忆可视化器测试
测试可视化器嵌入到语义记忆系统中的功能
"""
import asyncio
import sys
import os
sys.path.append('/Users/chh/py_project/RHEP')

from RHEP.SpatialMemory.spatial_memory import SpatialMemory, SpatialAnalyzer, SpatialMemoryAggregator
from RHEP.agent_utils import ModelConfig, VectorDBConfig

async def main():
    """语义记忆可视化器集成测试"""
    print("=== 语义记忆可视化器集成测试 ===\n")
    
    # 配置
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
        collection_name="visualizer_test",
        persist_directory="./test_database/visualizer_test_vectorDB"
    )
    
    # 确保测试目录存在
    os.makedirs("./test_database/visualizer_test_vectorDB", exist_ok=True)
    os.makedirs("./test_database/visualizer_test_graphDB", exist_ok=True)
    os.makedirs("./test_visualizations", exist_ok=True)
    os.makedirs("./test_logs", exist_ok=True)
    
    # 初始化组件
    aggregator = SpatialMemoryAggregator()
    analyzer = SpatialAnalyzer(
        model_config=llm_config,
        template_path="./RHEP/templates/prompts/TripletExtraction.prompt",
        integration_template_path="./RHEP/templates/prompts/InformationIntegration.prompt"
    )
    
    # 初始化带可视化的语义记忆系统
    semantic_memory = SpatialMemory(
        updater=analyzer,
        aggregator=aggregator,
        embedding_config=embedding_config,
        vectordb_config=vectordb_config,
        logging_path="./test_logs",
        graph_db_path="./test_database/visualizer_test_graphDB",
        graph_db_name="visualizer_test.pkl",
        enable_visualization=True,
        visualization_config={
            'output_dir': './test_visualizations',
            'enable_chinese_font': True
        }
    )
    
    print("✓ 带可视化的语义记忆系统初始化完成\n")
    
    # 参考test_semantic_memory.py中的测试数据
    shortterm_data = [
        {
            "memory": """First, the task has just been initialized, and I haven't taken any actions yet. I am facing a bathroom with a bathtub on the left side, a toilet in the foreground, and a shower curtain partially covering the tub. The floor is checkered with black and white tiles, and there's a green door to the right. Since no action has been performed, the environment remains unchanged.""",
            "query": "bathroom initial layout and toilet paper task setup"
        },
        {
            "memory": """Then, I executed the `find(object='ToiletPaper')` action to locate and navigate towards the toilet paper. The action was successful, bringing me closer to the object even though it wasn't initially visible. Now, I can see a roll of toilet paper next to the toilet, which is in the foreground. The bathroom setting remains consistent with the bathtub on the left, the checkered floor, and the green door to the right. The environment has not changed apart from my new position near the toilet paper.""",
            "query": "toilet paper location and navigation"
        },
        {
            "memory": """Then, I executed the `pick_up(object='ToiletPaper')` action to grab the toilet paper. The action was successful, as indicated by the feedback. Now, I can see that I am holding a roll of toilet paper in my hand, which is clearly visible in the foreground. The bathroom setting remains consistent with the bathtub on the left, the checkered floor, and the green door to the right. The environment has not changed apart from the fact that I now have the toilet paper in my possession.""",
            "query": "toilet paper pickup and hand status"
        },
        {
            "memory": """Then, I executed the `find(object='Toilet')` action to navigate towards the toilet. The action was successful as indicated by the feedback. Now, I can see that I am standing close to a white toilet with a checkered floor beneath me. There is also a roll of toilet paper on the ground near the toilet, along with some other objects like a red apple and a brush. The bathroom setting remains consistent with the bathtub on the left and the green door to the right. The environment has not changed apart from my new position closer to the toilet.""",
            "query": "toilet location and surrounding objects"
        },
        {
            "memory": """Then, I executed the `put_down()` action, and it was successful as indicated by the feedback. Now, I am still standing close to the white toilet with a checkered floor beneath me. The roll of toilet paper is on top of the toilet tank, along with a candle and a soap bar. On the ground near the toilet, there is a red apple and a brush. The bathroom setting remains consistent with the bathtub on the left and the green door to the right. The environment has not changed apart from the objects that were put down.""",
            "query": "toilet paper placement and toilet tank items"
        },
        {
            "memory": """Then, I attempted the `put_down()` action, but it was unsuccessful because the feedback indicated that I am not holding any object. The environment remains unchanged from my previous memory; I am still standing close to the white toilet with a checkered floor beneath me. On top of the toilet tank, there is a roll of toilet paper, a candle, and a soap bar. A red apple and a brush are on the ground near the toilet. The bathroom setting is consistent, with the bathtub on the left and the green door to the right. Observing the image, I can see the same objects as before: the toilet, the apple, the brush, and the items on the toilet tank.""",
            "query": "failed put down action and hand empty status"
        },
        {
            "memory": """Then, I attempted to pick up the toilet paper using the `pick_up(object='ToiletPaper')` action, but it was unsuccessful because the feedback indicated that the toilet paper is actually in the garbage can. The written description confirmed that the toilet paper is not visible on top of the toilet tank as previously thought. Observing the image, I can still see the white toilet with a checkered floor beneath me. On top of the toilet tank, there is a roll of toilet paper, a candle, and a soap bar, which suggests that the toilet paper might be hidden or obscured. The bathroom setting remains consistent, with the bathtub on the left and the green door to the right. The red apple and brush are still on the ground near the toilet. Now, I need to find the garbage can to locate the toilet paper.""",
            "query": "toilet paper in garbage can and visibility confusion"
        },
        {
            "memory": """Then, I executed the `find(object='GarbageCan')` action to locate and navigate towards the garbage can. The environment feedback confirmed that this action was successful, indicating that I have moved closer to the target object. Observing the image, I can see a gray garbage can placed in the corner of the room on a checkered floor. Inside the garbage can, there appears to be an orange object, which might be the toilet paper I am looking for. Now that I am close to the garbage can, I should attempt to pick up the toilet paper from inside it.""",
            "query": "garbage can location and toilet paper inside"
        },
        {
            "memory": """Then, I attempted to execute the `pick_up(object='ToiletPaper')` action. The environment feedback indicated that the last action was executed successfully, meaning I have picked up the toilet paper. Observing the image, I can see that the orange toilet paper is now on the floor outside the gray garbage can, which confirms that I have successfully retrieved it from inside the can. The checkered floor and the corner of the room remain visible in the background.""",
            "query": "toilet paper retrieved from garbage can"
        },
        {
            "memory": """Then, I executed the `pick_up(object='ToiletPaper_2')` action, and the environment confirmed that it was successful. The written description indicates that I have successfully picked up ToiletPaper_2. Observing the image, I can see the black sink with a faucet on a wooden countertop and a white cabinet below it. An empty toilet paper roll is still on the floor. Now, I am facing the sink area, ready for my next action.""",
            "query": "second toilet paper pickup and sink area"
        }
    ]
    
    print("🔄 开始动态语义记忆可视化测试...\n")
    
    # 迭代处理每个ShortTermMemory并生成可视化
    for i, data in enumerate(shortterm_data, 1):
        memory = data["memory"]
        query = data["query"]
        
        print(f"🔄 迭代 {i}: 处理第{i}个ShortTermMemory")
        print(f"内容长度: {len(memory)} 字符")
        print(f"内容预览: {memory[:100]}...")
        print(f"查询关键词: {query}")
        print("-" * 60)
        
        # 步骤1: 更新记忆（会自动触发after_update可视化）
        result = await semantic_memory.update({"step_summary": memory})
        print(f"✓ 更新结果: {result}")
        
        # 步骤2: 立即进行相关查询（会自动触发retrieval_buffer可视化）
        print(f"🔍 执行相关查询: {query}")
        query_result = semantic_memory.retrieve({"SpatialMemory": [query]})
        print(f"🔎 查询结果: {query_result}")
        
        # 检查当前状态
        stats = semantic_memory.get_memory_stats()
        vector_count = semantic_memory.vector_db.get_collection_count()
        print(f"📋 当前状态:")
        print(f"   - 语义图节点: {stats['graph_nodes']}, 语义图边: {stats['graph_edges']}")
        print(f"   - 向量数据库条目: {vector_count}")
        print(f"   - Retrieval buffer状态: {'有数据' if stats['retrieval_buffer_has_data'] else '空'}")
        
        print(f"✅ 迭代 {i} 完成\n")
        
        # 短暂延迟
        if i < len(shortterm_data):
            print(f"⏳ 1秒后继续到迭代 {i+1}...")
            await asyncio.sleep(1)
    
    # 获取可视化统计
    if semantic_memory.visualizer:
        viz_stats = semantic_memory.visualizer.get_visualization_stats()
        print("\n📊 可视化统计信息:")
        print(f"   - 可视化功能启用: {viz_stats['enabled']}")
        print(f"   - Matplotlib可用: {viz_stats['matplotlib_available']}")
        print(f"   - Retrieval buffer可视化数量: {viz_stats['retrieval_count']}")
        print(f"   - After update可视化数量: {viz_stats['update_count']}")
        print(f"   - After optimization可视化数量: {viz_stats['optimization_count']}")
        print(f"   - 输出目录: {viz_stats['output_directories']['base']}")
    
    # 显示最终记忆统计
    final_stats = semantic_memory.get_memory_stats()
    final_vector_count = semantic_memory.vector_db.get_collection_count()
    print(f"\n📈 最终语义记忆统计:")
    print(f"   - 最终语义图节点数: {final_stats['graph_nodes']}")
    print(f"   - 最终语义图边数: {final_stats['graph_edges']}")
    print(f"   - 最终向量数据库条目: {final_vector_count}")
    
    print("\n🎉 语义记忆可视化器集成测试完成！")
    print("\n=== 语义记忆可视化器集成测试完成 ===")
    
    return semantic_memory

if __name__ == "__main__":
    asyncio.run(main()) 