"""
训练配置文件 - 定义训练参数和优化配置
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import torch


@dataclass
class TrainConfig:
    """
    训练配置数据类
    """
    # 基础训练参数
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    num_epochs: int = 3
    max_seq_length: int = 2048
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: Optional[int] = None
    
    # LoRA配置
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: Optional[List[str]] = None
    bias: str = "none"
    
    # 优化配置
    use_4bit: bool = True
    gradient_checkpointing: bool = True
    mixed_precision: str = "bf16"  # "fp16", "bf16", "no"
    use_flash_attention: bool = True
    use_triton_kernels: bool = True
    
    # 内存优化
    enable_memory_optimization: bool = True
    gradient_accumulation: bool = True
    offload_to_cpu: bool = False
    
    # 设备配置
    device_map: str = "auto"
    use_cuda: bool = True
    
    # 高级配置
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"  # "linear", "cosine", "constant"
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            k: v for k, v in self.__dict__.items() 
            if not k.startswith('_') and v is not None
        }
    
    def update(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainConfig':
        """从字典创建配置实例"""
        valid_keys = {field.name for field in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_keys}
        return cls(**filtered_dict)
    
    def get_compute_dtype(self) -> torch.dtype:
        """获取计算数据类型"""
        if self.mixed_precision == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        elif self.mixed_precision == "fp16":
            return torch.float16
        else:
            return torch.float32
    
    def validate(self):
        """验证配置有效性"""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        
        if self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive")
        
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")
        
        if self.lora_dropout < 0 or self.lora_dropout >= 1:
            raise ValueError("lora_dropout must be between 0 and 1")
        
        valid_precision = ["fp16", "bf16", "no"]
        if self.mixed_precision not in valid_precision:
            raise ValueError(f"mixed_precision must be one of {valid_precision}")


# 预设配置模板
PRESET_CONFIGS = {
    "high_performance": TrainConfig(
        batch_size=16,
        gradient_accumulation_steps=1,
        learning_rate=3e-4,
        use_4bit=True,
        gradient_checkpointing=True,
        mixed_precision="bf16",
        use_flash_attention=True,
    ),
    "memory_efficient": TrainConfig(
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        use_4bit=True,
        gradient_checkpointing=True,
        mixed_precision="fp16",
        use_flash_attention=False,
    ),
    "fast_training": TrainConfig(
        batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        use_4bit=False,
        gradient_checkpointing=False,
        mixed_precision="no",
        use_flash_attention=True,
    ),
}


def get_preset_config(preset_name: str) -> TrainConfig:
    """
    获取预设配置
    
    Args:
        preset_name: 预设配置名称
        
    Returns:
        TrainConfig: 训练配置实例
    """
    if preset_name not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(PRESET_CONFIGS.keys())}")
    
    return PRESET_CONFIGS[preset_name]