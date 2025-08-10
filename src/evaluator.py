# -*- coding: utf-8 -*-

import os
import json
import time
import torch
from pprint import pprint
from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.util import cos_sim

def _evaluate_single_model(model_path, model_name, eval_data, device):
    """辅助函数，用于评估单个模型并打印结果。"""
    print(f"\n--- 正在评估模型: {model_name} ---")
    print(f"模型路径: {model_path}")
    
    try:
        model = SentenceTransformer(model_path, device=device)
        print("模型加载成功。")
    except Exception as e:
        print(f"加载模型失败: {e}")
        return

    evaluator = InformationRetrievalEvaluator(
        queries=eval_data['queries'],
        corpus=eval_data['corpus'],
        relevant_docs=eval_data['relevant_docs'],
        name=model_name,
        score_functions={"cosine": cos_sim}
    )
    
    start_time = time.time()
    result = evaluator(model)
    end_time = time.time()
    
    print(f"\n评估结果 for {model_name}:")
    pprint(result)
    print(f"评估耗时: {end_time - start_time:.2f}s")
    
def evaluate_models(config, finetuned_model_path=None):
    """
    在标准测试集上评估一个或多个Embedding模型。
    """
    print("\n--- 开始模型评估 ---")
    
    # 1. 加载评估数据集
    with open(config.EVAL_DATA_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 2. 评估基线模型 (bge)
    _evaluate_single_model(
        model_path=config.BASE_EMBEDDING_MODEL,
        model_name="bge-large-zh-v1.5 (Baseline)",
        eval_data=eval_data,
        device=device
    )
    
    # 3. 评估原始的Qwen模型
    _evaluate_single_model(
        model_path=config.TARGET_EMBEDDING_MODEL_PATH,
        model_name="Qwen3-Embedding-0.6B (Original)",
        eval_data=eval_data,
        device=device
    )

    # 4. 评估微调后的模型 (如果提供了路径)
    if finetuned_model_path and os.path.exists(finetuned_model_path):
        _evaluate_single_model(
            model_path=finetuned_model_path,
            model_name="Qwen3-Embedding-0.6B (Finetuned)",
            eval_data=eval_data,
            device=device
        )
    else:
        print("\n未提供或找不到微调后的模型路径，跳过评估。")