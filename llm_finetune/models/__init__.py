"""
模型适配器模块 - 提供不同模型的特定优化实现
"""

from .base import BaseModelAdapter
from .llama import LlamaAdapter
from .qwen3 import Qwen3Adapter
from .qvq import QVQAdapter
from .gemma3 import Gemma3Adapter
from .gpt_oss import GPTOSSAdapter

# 模型适配器映射
MODEL_ADAPTERS = {
    "llama": LlamaAdapter,
    "qwen3": Qwen3Adapter,
    "qvq": QVQAdapter,
    "gemma3": Gemma3Adapter,
    "gpt_oss": GPTOSSAdapter,
}


def get_model_adapter(model_type: str) -> BaseModelAdapter:
    """
    获取模型适配器实例
    
    Args:
        model_type: 模型类型标识
        
    Returns:
        BaseModelAdapter: 模型适配器实例
        
    Raises:
        ValueError: 如果模型类型不支持
    """
    if model_type not in MODEL_ADAPTERS:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported types: {list(MODEL_ADAPTERS.keys())}"
        )
    
    return MODEL_ADAPTERS[model_type]()


def register_model_adapter(model_type: str, adapter_class: type):
    """
    注册新的模型适配器
    
    Args:
        model_type: 模型类型标识
        adapter_class: 适配器类
    """
    if not issubclass(adapter_class, BaseModelAdapter):
        raise ValueError("Adapter class must inherit from BaseModelAdapter")
    
    MODEL_ADAPTERS[model_type] = adapter_class


def list_supported_models() -> list:
    """
    获取支持的模型列表
    
    Returns:
        list: 支持的模型类型列表
    """
    return list(MODEL_ADAPTERS.keys())


__all__ = [
    "BaseModelAdapter",
    "LlamaAdapter",
    "Qwen3Adapter",
    "QVQAdapter",
    "Gemma3Adapter",
    "GPTOSSAdapter",
    "get_model_adapter",
    "register_model_adapter",
    "list_supported_models",
]