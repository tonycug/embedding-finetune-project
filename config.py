# -*- coding: utf-8 -*-

import os
from dotenv import load_dotenv, find_dotenv

# --- 环境变量和API密钥 ---
# 加载 .env 文件中的环境变量，如 DEEPSEEK_API_KEY
_ = load_dotenv(find_dotenv())

# 从环境变量加载您的凭证
# 请确保你的 .env 文件中有这些值
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL")

# --- 核心路径配置 ---
# 项目的根目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据目录
DATA_DIR = os.path.join(ROOT_DIR, 'data')
# 初始的文档块数据
RAW_TEXT_DATA_PATH = os.path.join(DATA_DIR, "text_units.parquet")
# 生成的QA对数据
GENERATED_QA_PATH = os.path.join(DATA_DIR, "generated_qa_data.json")
# 用于微调的三元组训练数据
TRAINING_DATA_PATH = os.path.join(DATA_DIR, "training_triplets.json")
# 用于评估的测试集
EVAL_DATA_PATH = os.path.join(DATA_DIR, "evaluation_dataset.json")

# --- 模型和训练配置 ---
# 模型输出目录
OUTPUT_DIR = os.path.join(ROOT_DIR, 'output')

# LLM配置 (用于生成QA对)
QA_GEN_MODEL_NAME = "deepseek/deepseek-chat"
QA_GEN_TEMPERATURE = 0.6
QA_GEN_MAX_TOKENS = 4096
QA_GEN_CONCURRENCY = 4 # 并发请求数

# Embedding模型配置
# 用于挖掘难负例的预训练模型
BASE_EMBEDDING_MODEL = "~/LLM_models_files/bge-large-zh-v1.5"
# 需要微调的目标模型
TARGET_EMBEDDING_MODEL_ID = 'Qwen3-Embedding-0.6B'
TARGET_EMBEDDING_MODEL_PATH = '~/LLM_models_files/Qwen/Qwen3-Embedding-0.6B'

# 微调超参数
FINETUNE_EPOCHS = 3
FINETUNE_BATCH_SIZE = 8
FINETUNE_LEARNING_RATE = 6e-6

# 难负例挖掘参数
NUM_NEGATIVES = 5
SCORE_MAX = 0.8
SCORE_MIN = 0.5