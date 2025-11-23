"""
配置文件模块 - 模型配置、训练配置和硬件配置
"""

from .model_config import MODEL_CONFIGS
from .train_config import TrainConfig
from .hardware_config import HardwareConfig

__all__ = [
    "MODEL_CONFIGS",
    "TrainConfig",
    "HardwareConfig",
]