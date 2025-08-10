# -*- coding: utf-8 -*-

import json
import random
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import mine_hard_negatives

def mine_hard_negatives_for_training(config):
    """
    加载QA数据，使用预训练模型挖掘难负例，并生成用于微调的三元组训练数据。
    """
    print("\n--- 开始挖掘难负例样本 ---")
    
    # 1. 加载并拆分数据
    with open(config.GENERATED_QA_PATH, "r", encoding="utf-8") as f:
        generated_qa_data = json.load(f)
    
    # 拆分训练集和测试集（此处的测试集仅用于观察，实际训练不使用）
    train_list = random.sample(generated_qa_data, int(len(generated_qa_data) * 0.95))
    
    # 2. 加载用于挖掘的Embedding模型
    print(f"加载Embedding模型: {config.BASE_EMBEDDING_MODEL}")
    embedding_model = SentenceTransformer(config.BASE_EMBEDDING_MODEL)
    
    # 3. 将列表转换为Hugging Face Dataset对象，这是mine_hard_negatives所需格式
    train_dataset = Dataset.from_list(train_list)
    print(f"已将 {len(train_list)} 条数据转换为训练Dataset。")

    # 4. 核心：挖掘难负样本
    print("正在挖掘难负例，这可能需要一些时间...")
    hard_train_list = mine_hard_negatives(
        dataset=train_dataset,
        model=embedding_model,
        pos_corr_column_name="query",
        neg_corr_column_name="response",
        num_negatives=config.NUM_NEGATIVES,
        max_score=config.SCORE_MAX,
        min_score=config.SCORE_MIN,
        use_faiss=True,
        output_format="triplets" # 直接输出三元组 (anchor, positive, negative)
    )
    
    
    # 5. 将挖掘结果转换为最终训练格式
    # group negatives by query
    grouped_data = {}
    for item in hard_train_list:
        query = item['anchor']
        positive = item['positive']
        negative = item['negative']
        if query not in grouped_data:
            grouped_data[query] = {'positive': positive, 'negatives': set()}
        grouped_data[query]['negatives'].add(negative)

    # convert to final json list
    final_training_data = []
    for query, data in grouped_data.items():
        final_training_data.append({
            "query": query,
            "response": data['positive'],
            "rejected_response": list(data['negatives'])
        })

    print(f"成功挖掘并格式化 {len(final_training_data)} 条训练样本。")

    # 6. 保存数据
    with open(config.TRAINING_DATA_PATH, "w", encoding="utf-8") as f:
        for item in final_training_data:
             f.write(json.dumps(item, ensure_ascii=False) + '\n')
             
    print(f"训练数据已保存到: {config.TRAINING_DATA_PATH}")