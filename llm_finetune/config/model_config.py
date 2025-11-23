"""
模型配置文件 - 定义不同模型的配置参数
"""
import warnings
MODEL_CONFIGS = {
    "qwen3": {
        "architecture": "transformer",
        "attention_type": "grouped_query",
        "rope_type": "dynamic",
        "quantization_support": True,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        "optimization_priority": [
            "attention", "mlp", "rope", "memory"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 131072,  # Qwen3支持长上下文
        "special_tokens": {
            "pad_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "bos_token": "<|endoftext|>"
        }
    },
    "qvq": {
        "architecture": "transformer", 
        "attention_type": "multi_head",
        "rope_type": "static",
        "quantization_support": True,
        "lora_targets": [
            "query", "key", "value", "dense",
            "intermediate", "output"
        ],
        "optimization_priority": [
            "attention", "memory", "mlp"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 4096,
        "special_tokens": {
            "pad_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>"
        }
    },
    "gemma3": {
        "architecture": "transformer",
        "attention_type": "multi_head", 
        "rope_type": "dynamic",
        "quantization_support": True,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        "optimization_priority": [
            "mlp", "attention", "activation"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 8192,
        "special_tokens": {
            "pad_token": "<end_of_turn>",
            "eos_token": "<end_of_turn>",
            "bos_token": "<begin_of_turn>"
        }
    },
    "llama": {
        "architecture": "transformer",
        "attention_type": "multi_head",
        "rope_type": "dynamic",
        "quantization_support": True,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        "optimization_priority": [
            "attention", "rope", "mlp"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 4096,
        "special_tokens": {
            "pad_token": "</s>",
            "eos_token": "</s>",
            "bos_token": "<s>"
        }
    },
    "mistral": {
        "architecture": "transformer",
        "attention_type": "sliding_window",
        "rope_type": "dynamic",
        "quantization_support": True,
        "lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        "optimization_priority": [
            "attention", "window", "memory"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 32768,
        "special_tokens": {
            "pad_token": "</s>",
            "eos_token": "</s>",
            "bos_token": "<s>"
        }
    },
    "gpt_oss": {
        "architecture": "transformer",
        "attention_type": "causal",
        "rope_type": "none",
        "quantization_support": True,
        "lora_targets": [
            "c_attn", "c_proj", "c_fc",
            "q_proj", "k_proj", "v_proj", "o_proj",
            "query", "key", "value", "dense"
        ],
        "optimization_priority": [
            "attention", "mlp", "memory"
        ],
        "recommended_r": 16,
        "recommended_alpha": 32,
        "max_seq_length": 2048,
        "special_tokens": {
            "pad_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "bos_token": "<|endoftext|>"
        }
    }
}

# 模型类型映射（用于自动检测）
MODEL_TYPE_MAPPING = {
    "qwen": "qwen3",
    "qvq": "qvq",
    "gemma": "gemma3",
    "llama": "llama",
    "mistral": "mistral",
    "gpt": "gpt_oss",
    "codegen": "gpt_oss",
    "pythia": "gpt_oss",
    "phi": "llama",  # 使用llama配置
    "bloom": "llama",  # 使用llama配置
}

def get_model_config(model_type: str) -> dict:
    """
    获取模型配置
    
    Args:
        model_type: 模型类型标识
        
    Returns:
        dict: 模型配置字典
    """
    # 处理模型类型映射
    normalized_type = MODEL_TYPE_MAPPING.get(model_type.lower(), model_type.lower())
    
    if normalized_type not in MODEL_CONFIGS:
        # 使用默认配置
        warnings.warn(f"Unknown model type: {model_type}, using default configuration")
        return MODEL_CONFIGS["llama"]
    
    return MODEL_CONFIGS[normalized_type]

def get_lora_targets(model_type: str) -> list:
    """
    获取模型推荐的LoRA目标模块
    
    Args:
        model_type: 模型类型标识
        
    Returns:
        list: LoRA目标模块列表
    """
    config = get_model_config(model_type)
    return config.get("lora_targets", [])