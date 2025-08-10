# -*- coding: utf-8 -*-

from swift.llm import SftArguments, sft_main

def run_finetuning(config):
    """
    使用SWIFT框架和准备好的训练数据来微调Embedding模型。
    """
    print("\n--- 开始模型微调 ---")
    
    # 1. 定义SWIFT训练参数
    args = SftArguments(
        # 模型和数据集
        model_type=config.TARGET_EMBEDDING_MODEL_ID,
        model_id_or_path=config.TARGET_EMBEDDING_MODEL_PATH,
        dataset=config.TRAINING_DATA_PATH,
        
        # 训练策略
        sft_type='lora',
        output_dir=config.OUTPUT_DIR,
        
        # Embedding模型专用参数
        loss_type='infonce',
        
        # 训练超参数
        num_train_epochs=config.FINETUNE_EPOCHS,
        batch_size=config.FINETUNE_BATCH_SIZE,
        learning_rate=config.FINETUNE_LEARNING_RATE,
        max_length=512,
        
        # LoRA 配置
        lora_target_modules=['query_key_value'],
        lora_rank=8,
        lora_alpha=32,
        
        # 其他配置
        gradient_accumulation_steps=2,
        eval_steps=100,
        save_steps=100,
        logging_steps=10,
        save_only_model=True
    )
    
    # 2. 启动训练
    # sft_main会自动处理所有事情，并返回一个包含最佳模型路径的字典
    output = sft_main(args)
    
    best_model_checkpoint = output.get('best_model_checkpoint')
    if best_model_checkpoint:
        print(f"\n微调完成！最佳模型已保存至: {best_model_checkpoint}")
        return best_model_checkpoint
    else:
        print("\n微调过程中未找到最佳模型检查点。")
        return None