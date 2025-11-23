"""
Safetensors工具 - 基于增强版Safetensors工具的向后兼容包装器
注意：此模块已标记为弃用，请使用 enhanced_safetensors 模块
"""

import warnings
import torch
from typing import Dict, Any, Optional, List, Union

from ..utils.logging import get_logger

logger = get_logger(__name__)

# 发出弃用警告
warnings.warn(
    "safetensors_utils 模块已弃用，请使用 enhanced_safetensors 模块以获得更完整的功能",
    DeprecationWarning,
    stacklevel=2
)

# 导入增强版功能
try:
    from .enhanced_safetensors import (
        EnhancedSafetensorsExporter as SafetensorsExporter,
        save_enhanced_safetensors as _save_as_safetensors,
        load_enhanced_safetensors as _load_from_safetensors,
        save_lora_adapters,
        save_merged_16bit,
        save_merged_4bit,
        save_model_and_tokenizer
    )
    ENHANCED_AVAILABLE = True
except ImportError as e:
    ENHANCED_AVAILABLE = False
    logger.warning(f"Enhanced safetensors utilities not available: {e}")
    
    # 回退到原始实现（如果增强版不可用）
    class SafetensorsExporter:
        """回退的Safetensors导出器"""
        def __init__(self, chunk_size_mb: int = 2000):
            warnings.warn("使用回退的Safetensors导出器，功能受限", UserWarning)
            
        def export_model(self, model, output_path, dtype=None, metadata=None, split_chunks=True):
            raise ImportError("Enhanced safetensors utilities not available")
    
    def _save_as_safetensors(model, output_path, dtype=None, **kwargs):
        raise ImportError("Enhanced safetensors utilities not available")
    
    def _load_from_safetensors(chunk_dir, base_name='model'):
        raise ImportError("Enhanced safetensors utilities not available")


def save_as_safetensors(model: Any,
                       output_path: str,
                       dtype: Optional[Any] = None,
                       chunk_size_mb: int = 5000,
                       metadata: Optional[Dict[str, Any]] = None,
                       split_chunks: bool = True) -> List[str]:
    """
    保存模型为safetensors格式的便捷函数（向后兼容）

    Args:
        model: 模型
        output_path: 输出路径
        dtype: 数据类型，默认为bfloat16
        chunk_size_mb: 分块大小（MB）
        metadata: 元数据
        split_chunks: 是否分块存储

    Returns:
        List[str]: 导出的文件路径列表
    """
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    
    # 使用增强版功能，但保持相同的函数签名
    # 增强版使用mode参数而不是dtype，这里进行适配
    mode = "merged_16bit"  # 默认模式，保持向后兼容
    
    # 如果指定了dtype，转换为相应的模式
    if dtype is not None:
        if hasattr(dtype, '__name__'):
            if '4' in dtype.__name__:
                mode = "merged_4bit"
            elif '16' in dtype.__name__:
                mode = "merged_16bit"
    
    # 创建EnhancedSafetensorsExporter实例，不传递metadata参数
    exporter = SafetensorsExporter(chunk_size_mb=chunk_size_mb)
    
    # 使用export_model方法，传递metadata参数
    return exporter.export_model(
        model,
        output_path,
        mode=mode,
        dtype=dtype or torch.bfloat16,
        metadata=metadata,
        split_chunks=split_chunks
    )


def load_from_safetensors(chunk_dir: str, base_name: str = 'model') -> Dict[str, Any]:
    """
    从safetensors分块文件加载模型的便捷函数（向后兼容）
    
    Args:
        chunk_dir: 分块文件目录
        base_name: 基础文件名
        
    Returns:
        Dict[str, Any]: 完整的状态字典
    """
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    
    return _load_from_safetensors(chunk_dir, base_name)


# 导出增强版功能作为额外选项
def save_lora_only(model: Any, output_path: str, **kwargs) -> List[str]:
    """保存LoRA适配器（增强版功能）"""
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    return save_lora_adapters(model, output_path, **kwargs)


def save_merged_16bit_model(model: Any, output_path: str, **kwargs) -> List[str]:
    """保存16位合并模型（增强版功能）"""
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    return save_merged_16bit(model, output_path, **kwargs)


def save_merged_4bit_model(model: Any, output_path: str, **kwargs) -> List[str]:
    """保存4位合并模型（增强版功能）"""
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    return save_merged_4bit(model, output_path, **kwargs)


def save_complete_model(model: Any, tokenizer: Any, output_dir: str, **kwargs) -> Dict[str, List[str]]:
    """保存完整模型和分词器（增强版功能）"""
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced safetensors utilities not available")
    return save_model_and_tokenizer(model, tokenizer, output_dir, **kwargs)