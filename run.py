import torch
import os
from llm_finetune import FastLanguageModel, FastTrainer, FastInference, create_data_loader, save_as_safetensors
from llm_finetune.core.optimizer import OptimizerConfig
from llm_finetune.core.data_loader import DataPreprocessor
from llm_finetune.config.hardware_config import auto_detect_hardware, optimize_for_hardware
from datasets import load_dataset

# 导入增强的保存功能
try:
    from llm_finetune.utils import (
        save_lora_adapters,
        save_merged_16bit,
        save_merged_4bit,
        save_model_and_tokenizer,
        export_to_enhanced_gguf,
        batch_export_gguf,
        enhanced_saving_available,
        upgrade_to_enhanced
    )
    ENHANCED_SAVING_AVAILABLE = True
except ImportError:
    ENHANCED_SAVING_AVAILABLE = False
    print("⚠️ 增强保存功能不可用，将使用基础保存功能")

def demo_model_loading():
    """演示模型加载功能"""
    print("=" * 50)
    print("演示模型加载功能")
    print("=" * 50)
    
    try:
        # 加载模型（使用小模型进行演示）
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/Qwen3-14B-bnb-4bit",  # 使用model
            max_seq_length=2048 ,
            load_in_4bit=True,  # 启用4-bit量化
            use_flash_attention=True,
            device_map="auto",
           
        )
        
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_alpha=32
        )
        
        print("[OK] 模型加载成功")
        print(f"模型类型: {model.config.model_type}")
        print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        return model, tokenizer 
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        # 返回模拟对象用于后续演示
        return None, None
   
def demo_data_loading(tokenizer):
    dataset=load_dataset("Conard/fortune-telling", split = "train")
    def formatting_qwen3_prompts_func(examples):
       questions = examples["Question"]
       cots = examples["Complex_CoT"]
       responses = examples["Response"]
       texts=[]
       for question,cot,response in zip(questions,cots,responses):
           texts.append("<|im_start|>user\n"+question+"<|im_end|>\n"+"<|im_start|>assistant\n"+"<think>"+cot+"</think>\n"+response+"<|im_end|>\n"+tokenizer.eos_token)

       return { "text" : texts, }

    data=dataset.map(formatting_qwen3_prompts_func, batched = True)["text"]
    # 创建数据加载器
    dataloader = create_data_loader(
        data=data,
        tokenizer=tokenizer,
        data_type="text",
        batch_size=2,
        max_length=2048,
        shuffle=True
    )
    
    print(f"创建数据加载器: {len(dataloader)} 个批次")
    
    # 显示一个批次的数据
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= 1:  # 只显示第一个批次
            break
        print(f"批次 {batch_idx + 1}:")
        for key, value in batch.items():
            print(f"  {key}: shape {value.shape}")
    
    return dataloader   
def demo_training(model, tokenizer, dataloader):
    """演示训练功能"""
    print("\n" + "=" * 50)
    print("演示训练功能")
    print("=" * 50)
    
    if model is None or tokenizer is None:
        print("❌ 模型或分词器不可用，跳过训练演示")
        return None
    
    try:
        # 创建训练器配置 - 针对4-bit量化模型调整参数
        optimizer_config = OptimizerConfig(
            learning_rate=2e-4,  # 对于4-bit模型，学习率可以稍高一些
            total_steps=800,     # 增加总步数
            warmup_steps=10,     # 增加预热步数
            optimizer_type="adamw",
            max_grad_norm=0.5    # 减小梯度裁剪阈值，防止梯度爆炸
        )
        
        # 创建训练器
        trainer = FastTrainer(model, tokenizer, optimizer_config)
        
        print("[OK] 训练器创建成功")
        print(f"学习率: {optimizer_config.learning_rate}")
        print(f"总步数: {optimizer_config.total_steps}")
        print(f"预热步数: {optimizer_config.warmup_steps}")
        print(f"梯度裁剪: {optimizer_config.max_grad_norm}")
        
        # 演示训练（使用小批量数据）
        if dataloader:
            print("\n开始训练演示...")
            
            for epoch in range(3):
                stats = trainer.train_epoch(dataloader, max_steps=100) # 每个epoch只训练20步
            
                print(f"Epoch {epoch + 1} 统计:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")

        return trainer
        
    except Exception as e:
        print(f"[ERROR] 训练演示失败: {e}")
        return None
def demo_enhanced_saving(model, tokenizer):
    """演示增强的保存功能 - 三种保存模式"""
    print("\n" + "=" * 60)
    print("演示增强保存功能 - 三种保存模式")
    print("=" * 60)
    
    if not ENHANCED_SAVING_AVAILABLE:
        print("[FAIL] 增强保存功能不可用，使用基础保存功能")
        print("\n=== 基础Safetensors格式支持演示 ===")
        save_as_safetensors(model, r"E:\lp-llmfine\outputs\qwen3", split_chunks=True)
        print("模型已导出为safetensors格式: qwen3-8b.safetensors")
        return
    
    # 检查增强功能可用性
    if enhanced_saving_available():
        print("[OK] 增强保存功能可用")
        upgrade_info = upgrade_to_enhanced()
        print("可用功能:")
        for cap, available in upgrade_info['capabilities'].items():
            status = "[OK]" if available else "[FAIL]"
            print(f"  {status} {cap}")
    else:
        print("[FAIL] 增强保存功能不可用，使用基础保存功能")
        print("\n=== 基础Safetensors格式支持演示 ===")
        save_as_safetensors(model, r"E:\lp-llmfine\outputs\qwen3", split_chunks=True)
        print("模型已导出为safetensors格式: qwen3-8b.safetensors")
        return
    
    # 创建输出目录
    output_base = r"E:\lp-llmfine\outputs\qwen3"
    os.makedirs(output_base, exist_ok=True)
    
    print("\n=== 模式1: LoRA适配器保存 ===")
    print("[FILE] 仅保存LoRA适配器参数（最小存储空间）")
    try:
        lora_output = os.path.join(output_base, "lora_adapters")
        result = save_model_and_tokenizer(model, tokenizer, lora_output, mode='lora')
        print(f"[OK] LoRA适配器保存成功: {len(result['model_files'])} 个模型文件, {len(result['config_files'])} 个配置文件, {len(result['tokenizer_files'])} 个tokenizer文件")
        print(f"   模型文件: {result['model_files']}")
        print(f"   配置文件: {result['config_files']}")
        print(f"   Tokenizer文件: {result['tokenizer_files']}")
    except Exception as e:
        print(f"[FAIL] LoRA适配器保存失败: {e}")
    
    print("\n=== 模式2: 16位合并保存 ===")
    print("[FILE] 将LoRA合并到基础模型（16位精度，最高质量）")
    # 检查是否为4-bit量化模型
    is_4bit_model = FastLanguageModel._is_4bit_quantized(model)
    
    if not is_4bit_model:
        print("[WARN] 当前模型不是4位量化模型，16位合并保存")
        try:
            merged_16bit_output = os.path.join(output_base, "merged_16bit")
            result = save_model_and_tokenizer(model, tokenizer, merged_16bit_output, mode='merged_16bit')
            print(f"[OK] 16位合并保存成功: {len(result['model_files'])} 个模型文件, {len(result['config_files'])} 个配置文件, {len(result['tokenizer_files'])} 个tokenizer文件")
            print(f"   模型文件: {result['model_files']}")
            print(f"   配置文件: {result['config_files']}")
            print(f"   Tokenizer文件: {result['tokenizer_files']}")
        except Exception as e:
            print(f"[FAIL] 16位合并保存失败: {e}")
    else:
        print("\n=== 模式3: 4位合并保存 ===")
        print("[FILE] 将LoRA合并到基础模型（4位量化，内存高效）")
        try:
            merged_4bit_output = os.path.join(output_base, "merged_4bit")
            result = save_model_and_tokenizer(model, tokenizer, merged_4bit_output, mode='merged_4bit')
            print(f"[OK] 4位合并保存成功: {len(result['model_files'])} 个模型文件, {len(result['config_files'])} 个配置文件, {len(result['tokenizer_files'])} 个tokenizer文件")
            print(f"   模型文件: {result['model_files']}")
            print(f"   配置文件: {result['config_files']}")
            print(f"   Tokenizer文件: {result['tokenizer_files']}")
        except Exception as e:
            print(f"[FAIL] 4位合并保存失败: {e}")
    """
    print("\n=== 批量GGUF转换演示 ===")
    print("[CONVERT] 批量转换为多种量化级别的GGUF格式")
    
    try:
        gguf_output_dir = os.path.join(output_base, "gguf_models")
        results = batch_export_gguf(
            model, tokenizer, gguf_output_dir,
            quantizations=['q8_0', 'tq2_0'],  # 使用两种量化级别进行演示
            mode="merged_16bit"
        )
        
        successful = results.get('successful', 0)
        total = results.get('total_conversions', 0)
        print(f"[OK] GGUF批量转换完成: {successful}/{total} 个转换成功")
        
        if 'details' in results:
            for method, result in results['details'].items():
                status = "[OK]" if result.get('success') else "[FAIL]"
                path = result.get('path', result.get('error', '未知'))
                print(f"   {status} {method}: {path}")
    except Exception as e:
        print(f"[FAIL] GGUF批量转换失败: {e}")
    """
    print("\n=== 保存模式对比总结 ===")
    print("[STATS] 三种保存模式的特点:")
    print("   1. LoRA适配器模式: 最小存储，适合适配器共享")
    print("   2. 16位合并模式: 最高质量，适合生产部署")
    print("   3. 4位合并模式: 内存高效，适合资源受限环境")
    print("   4. GGUF批量转换: 多格式支持，适合不同部署场景")


def main():
    model, tokenizer = demo_model_loading()
    dataloader = demo_data_loading(tokenizer)
    trainer = demo_training(model, tokenizer, dataloader)
    
    if model is None or tokenizer is None:
        print("模型加载失败，无法继续演示。")
        return
    
    # 演示增强的保存功能
    demo_enhanced_saving(model, tokenizer)
    #save_as_safetensors(model, r"E:\lp-llmfine\outputs\qwen3", split_chunks=True)  
    #trainer.save_checkpoint(r"E:\lp-llmfine\models\qwen3", use_safetensors=True, split_chunks=True)
    # 保存训练器检查点（保持原有功能）
    print("\n=== 训练器检查点保存 ===")
   
if __name__ == "__main__":
    main()