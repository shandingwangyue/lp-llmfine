"""
高性能大语言模型微调优化框架

提供2倍训练速度提升和50%内存使用减少的优化功能，
支持Qwen3、QVQ、Gemma3等最新模型。
"""

__version__ = "0.1.0"
__author__ = "Developer"
__email__ = "developer@example.com"

from .core.model_loader import FastLanguageModel
from .core.optimizer import OptimizerConfig
from .core.trainer import FastTrainer, create_trainer
from .core.inference import FastInference
from .core.data_loader import (
    TextDataset,
    ConversationDataset,
    DataLoaderFactory,
    DataPreprocessor,
    create_data_loader
)
from .core.hf_datasets import (
    HFDatasetAdapter,
    HFDataLoaderFactory,
    DatasetTemplate,
    load_hf_dataset,
    load_hf_hub
)
from .core.model_templates import (
    ModelTemplateFactory,
    ModelTemplateConfig,
    get_model_template,
    format_chat_messages,
    format_instruction_data,
    detect_model_type
)
from .utils.gguf_utils import (
    export_to_gguf,
    load_from_gguf,
    get_gguf_info,
    GGUFExporter,
    GGUFLoader
)
from .utils.safetensors_utils import (
    save_as_safetensors,
    load_from_safetensors,
    save_lora_only,
    save_merged_16bit_model,
    save_merged_4bit_model,
    save_complete_model
)


# 导入内核优化函数
from .kernels.attention import apply_attention_optimizations
from .kernels.lora import apply_lora_optimizations

# 导出主要接口
__all__ = [
    "FastLanguageModel",
    "OptimizerConfig",
    "FastTrainer",
    "FastInference",
    "TextDataset",
    "ConversationDataset",
    "DataLoaderFactory",
    "DataPreprocessor",
    "create_data_loader",
    "HFDatasetAdapter",
    "HFDataLoaderFactory",
    "DatasetTemplate",
    "load_hf_dataset",
    "load_hf_hub",
    "export_to_gguf",
    "load_from_gguf",
    "get_gguf_info",
    "GGUFExporter",
    "GGUFLoader",
    "create_trainer",
    "save_as_safetensors",
    "load_from_safetensors",
    "save_lora_only",
    "save_merged_16bit_model",
    "save_merged_4bit_model",
    "save_complete_model",
    "ModelTemplateFactory",
    "ModelTemplateConfig",
    "get_model_template",
    "format_chat_messages",
    "format_instruction_data",
    "detect_model_type",
    "apply_attention_optimizations",
    "apply_lora_optimizations"
]

# 添加便捷函数
def load_model_with_lora(
    model_name: str,
    max_seq_length: int = 2048,
    load_in_4bit: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    **kwargs
):
    """
    便捷函数：加载模型并应用LoRA微调
    
    Args:
        model_name: 模型名称或路径
        max_seq_length: 最大序列长度
        load_in_4bit: 是否使用4-bit量化
        lora_r: LoRA秩
        lora_alpha: LoRA alpha参数
        lora_dropout: LoRA dropout率
        **kwargs: 其他参数
        
    Returns:
        Tuple[model, tokenizer]: LoRA配置的模型和分词器
    """
    return FastLanguageModel.from_pretrained_with_lora(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        **kwargs
    )

# 版本兼容性检查
import torch
import transformers
import triton

def check_compatibility():
    """检查依赖库版本兼容性"""
    required_versions = {
        "torch": (2, 0, 0),
        "transformers": (4, 37, 0),
        "triton": (2, 1, 0),
    }
    
    for lib, (min_major, min_minor, min_patch) in required_versions.items():
        try:
            # 处理版本字符串中的额外信息（如+cu121）
            version_str = globals()[lib].__version__.split('+')[0]
            version_parts = version_str.split('.')
            
            # 确保有足够的部分
            while len(version_parts) < 3:
                version_parts.append('0')
                
            major, minor, patch = int(version_parts[0]), int(version_parts[1]), int(version_parts[2])
            
            if (major, minor, patch) < (min_major, min_minor, min_patch):
                raise ImportError(
                    f"{lib} version {version_str} is too old. "
                    f"Required >= {min_major}.{min_minor}.{min_patch}"
                )
                
            # 特殊处理：Triton在Windows上需要额外检查
            if lib == "triton" and hasattr(triton, 'is_linux') and not triton.is_linux():
                print(f"⚠️  Triton {version_str} on Windows: Some features may be limited")
                
        except (ImportError, AttributeError, IndexError, ValueError) as e:
            raise ImportError(f"Failed to check {lib} version compatibility: {e}")

# 初始化时检查兼容性
check_compatibility()

print(f"llm-finetune-optim v{__version__} loaded successfully")
print("Features: 2x training speed, 50% memory reduction")
print("Supported models: Qwen3, QVQ, Gemma3, Llama, etc.")