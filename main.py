# -*- coding: utf-8 -*-
import os
import asyncio
import config
from src import data_preparer, negative_miner, trainer, evaluator

async def main_pipeline():
    """
    主流程，完整执行从数据准备到模型评估的整个流程。
    """
    # --- 步骤 0: 准备工作 ---
    # 确保所有需要的目录都存在
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    print("项目目录初始化完成。")

    # --- 步骤 1: 生成高质量的QA对 ---
    # 如果QA文件已存在，可以选择跳过此步骤以节省时间和API调用成本
    if not os.path.exists(config.GENERATED_QA_PATH):
        await data_preparer.generate_qa_pairs(config)
    else:
        print(f"发现已存在的QA文件: {config.GENERATED_QA_PATH}，跳过生成步骤。")

    # --- 步骤 2: 创建用于评估的测试数据集 ---
    if not os.path.exists(config.EVAL_DATA_PATH):
        data_preparer.create_evaluation_dataset(config)
    else:
        print(f"发现已存在的评估文件: {config.EVAL_DATA_PATH}，跳过生成步骤。")

    # --- 步骤 3: 挖掘难负例并创建训练数据 ---
    if not os.path.exists(config.TRAINING_DATA_PATH):
        negative_miner.mine_hard_negatives_for_training(config)
    else:
        print(f"发现已存在的训练文件: {config.TRAINING_DATA_PATH}，跳过生成步骤。")
        
    # --- 步骤 4: 微调Embedding模型 ---
    best_model_path = None
    if not os.listdir(config.OUTPUT_DIR):
        best_model_path = trainer.run_finetuning(config)
    else:
        print(f"发现输出目录 {config.OUTPUT_DIR} 不为空，跳过训练步骤。")
        potential_path = os.path.join(config.OUTPUT_DIR, 'output/checkpoint') 
        if os.path.exists(potential_path):
             best_model_path = potential_path


    # --- 步骤 5: 评估所有模型性能 ---
    evaluator.evaluate_models(config, finetuned_model_path=best_model_path)
    
    print("\n--- 所有流程执行完毕 ---")

if __name__ == "__main__":
    # 使用 asyncio.run() 来执行异步的main_pipeline函数
    asyncio.run(main_pipeline())