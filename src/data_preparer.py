import pandas as pd
import json
import asyncio
import uuid
from typing import List, Dict, Any
from litellm import acompletion

# --- QA对生成 ---

async def _generate_qa_for_chunk(
    semaphore: asyncio.Semaphore,
    chunk_id: int,
    chunk_text: str,
    model_config: dict
) -> Dict[str, Any]:
    """为一个文档片段异步生成一个问答对。"""
    prompt_content = f"""
    你是一个问答生成专家。请严格根据下面提供的“文档内容”，生成一个相关的问题（Query）和一个对应的回答（Response）。
    你的回答必须完全基于所给的文档，不能包含任何外部知识或进行推断。
    请忽略文档中有关图片链接和html代码。
    请严格按照以下格式输出，不要包含任何额外的解释或说明：
    Q: [这里是生成的问题]
    A: [这里是生成的回答]

    文档内容:
    ---
    {chunk_text}
    ---
    """
    messages = [{"role": "user", "content": prompt_content}]

    print(f"开始处理ID: {chunk_id}...")
    async with semaphore:
        try:
            response = await acompletion(
                model=model_config['name'],
                messages=messages,
                api_base=model_config['base_url'],
                api_key=model_config['api_key'],
                temperature=model_config['temperature'],
                max_tokens=model_config['max_tokens'],
            )
            generated_text = response.choices[0].message.content

            if "Q:" in generated_text and "A:" in generated_text:
                parts = generated_text.split("A:")
                query = parts[0].replace("Q:", "").strip()
                response_text = parts[1].strip()
                print(f"ID: {chunk_id} 处理成功。")
                return {"id": chunk_id, "chunk_text": chunk_text, "query": query, "response": response_text}
            else:
                print(f"ID: {chunk_id} 处理失败：模型输出格式不符合预期。")
                return {"id": chunk_id, "chunk_text": chunk_text, "query": "解析失败", "response": f"模型原始输出: {generated_text}"}

        except Exception as e:
            print(f"ID: {chunk_id} 处理时发生错误: {e}")
            return {"id": chunk_id, "chunk_text": chunk_text, "query": "生成失败", "response": f"错误信息: {str(e)}"}

async def generate_qa_pairs(config):
    """主执行函数，读取文档，并发生成QA对，并保存结果。"""
    print("--- 开始批量生成QA数据 ---")
    if not config.DEEPSEEK_API_KEY or not config.DEEPSEEK_BASE_URL:
        raise ValueError("错误：请在 .env 文件中设置 DEEPSEEK_API_KEY 和 DEEPSEEK_BASE_URL。")

    text_units = pd.read_parquet(config.RAW_TEXT_DATA_PATH)
    document_chunks = text_units["text"].values.tolist()
    print(f"文档一共有 {len(document_chunks)} 个chunk。")

    semaphore = asyncio.Semaphore(config.QA_GEN_CONCURRENCY)
    
    model_config = {
        'name': config.QA_GEN_MODEL_NAME,
        'base_url': config.DEEPSEEK_BASE_URL,
        'api_key': config.DEEPSEEK_API_KEY,
        'temperature': config.QA_GEN_TEMPERATURE,
        'max_tokens': config.QA_GEN_MAX_TOKENS
    }
    
    tasks = [
        _generate_qa_for_chunk(semaphore, i, chunk, model_config)
        for i, chunk in enumerate(document_chunks)
    ]
    all_results = await asyncio.gather(*tasks)

    # 过滤掉生成失败的条目
    successful_results = [res for res in all_results if res['query'] not in ("解析失败", "生成失败")]
    
    with open(config.GENERATED_QA_PATH, "w", encoding="utf-8") as f:
        json.dump(successful_results, f, indent=4, ensure_ascii=False)
        
    print(f"\n成功生成 {len(successful_results)} 条QA对，已保存到: {config.GENERATED_QA_PATH}")
    return successful_results


# --- 评估数据集生成 ---

def _generate_uuid_from_string(text: str) -> str:
    """基于输入字符串生成确定性 UUID (版本5)。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, text))

def create_evaluation_dataset(config):
    """根据生成的QA对，创建用于InformationRetrievalEvaluator的评估数据集。"""
    print("\n--- 开始创建评估数据集 ---")
    with open(config.GENERATED_QA_PATH, 'r', encoding="utf8") as f:
        generated_qa_data = json.load(f)

    queries = {}
    corpus = {}
    relevant_docs = {}

    for i, element in enumerate(generated_qa_data):
        idx = element.get("id", i)
        chunk_text = element.get("chunk_text")
        query = element.get("query")
        
        query_uuid = _generate_uuid_from_string(query)
        corpus_id = f"doc_{idx}"

        queries[query_uuid] = query
        corpus[corpus_id] = chunk_text
        relevant_docs[query_uuid] = [corpus_id]

    dataset_test_json = {
        "queries": queries,
        "corpus": corpus,
        "relevant_docs": relevant_docs
    }

    with open(config.EVAL_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset_test_json, f, ensure_ascii=False, indent=4)
        
    print(f"评估数据集创建完毕，已保存到: {config.EVAL_DATA_PATH}")