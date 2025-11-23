"""
GGUF格式工具 - 基于增强版GGUF工具的向后兼容包装器
注意：此模块已标记为弃用，请使用 enhanced_gguf 模块
"""

import os
import warnings
from typing import Dict, Any, Optional, List, Union

from ..utils.logging import get_logger

logger = get_logger(__name__)

# 发出弃用警告
warnings.warn(
    "gguf_utils 模块已弃用，请使用 enhanced_gguf 模块以获得更完整的功能",
    DeprecationWarning,
    stacklevel=2
)

# 导入增强版功能
try:
    from .enhanced_gguf import (
        EnhancedGGUFExporter as GGUFExporter,
        export_to_enhanced_gguf as _export_to_gguf,
        QuantizationManager,
        LlamaCppIntegrator
    )
    ENHANCED_AVAILABLE = True
    
    # 为增强版添加缺失的函数
    def _load_from_gguf(gguf_path: str, **kwargs) -> Any:
        """从GGUF文件加载模型（增强版包装）"""
        try:
            from llama_cpp import Llama
            return Llama(model_path=gguf_path, **kwargs)
        except ImportError:
            raise ImportError("llama-cpp-python not installed")
    
    def _get_gguf_info(gguf_path: str) -> Dict[str, Any]:
        """获取GGUF模型信息（增强版包装）"""
        try:
            from llama_cpp import Llama
            model = Llama(model_path=gguf_path, verbose=False)
            info = {
                'n_vocab': model.n_vocab(),
                'n_ctx': model.n_ctx(),
                'n_embd': model.n_embd(),
                'model_type': getattr(model, 'model_type', 'unknown'),
                'file_size': os.path.getsize(gguf_path),
            }
            del model
            return info
        except ImportError:
            raise ImportError("llama-cpp-python not installed")
    
    class GGUFLoader:
        """GGUF格式加载器（增强版包装）"""
        def __init__(self):
            pass
            
        def load_model(self, gguf_path, **kwargs):
            return _load_from_gguf(gguf_path, **kwargs)
            
        def get_model_info(self, gguf_path):
            return _get_gguf_info(gguf_path)
            
except ImportError as e:
    ENHANCED_AVAILABLE = False
    logger.warning(f"Enhanced GGUF utilities not available: {e}")
    
    # 回退到原始实现（如果增强版不可用）
    class GGUFExporter:
        """回退的GGUF导出器"""
        def __init__(self):
            warnings.warn("使用回退的GGUF导出器，功能受限", UserWarning)
            
        def export_model(self, model, tokenizer, output_path, quantization='q4_0', **kwargs):
            raise ImportError("Enhanced GGUF utilities not available")
    
    class GGUFLoader:
        """回退的GGUF加载器"""
        def __init__(self):
            warnings.warn("使用回退的GGUF加载器，功能受限", UserWarning)
            
        def load_model(self, gguf_path, **kwargs):
            raise ImportError("Enhanced GGUF utilities not available")
        
        def get_model_info(self, gguf_path):
            raise ImportError("Enhanced GGUF utilities not available")


def export_to_gguf(model: Any,
                  tokenizer: Any,
                  output_path: str,
                  quantization: str = 'q4_0',
                  **kwargs) -> str:
    """
    导出模型到GGUF格式的便捷函数（向后兼容）
    
    Args:
        model: 模型
        tokenizer: 分词器
        output_path: 输出路径
        quantization: 量化类型
        **kwargs: 其他参数
        
    Returns:
        str: 导出的文件路径
    """
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced GGUF utilities not available")
    
    # 使用增强版功能，但保持相同的函数签名
    return _export_to_gguf(model, tokenizer, output_path, quantization, **kwargs)


def load_from_gguf(gguf_path: str, **kwargs) -> Any:
    """
    从GGUF文件加载模型的便捷函数（向后兼容）
    
    Args:
        gguf_path: GGUF文件路径
        **kwargs: 其他参数
        
    Returns:
        Any: 加载的模型
    """
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced GGUF utilities not available")
    
    return _load_from_gguf(gguf_path, **kwargs)


def get_gguf_info(gguf_path: str) -> Dict[str, Any]:
    """
    获取GGUF模型信息的便捷函数（向后兼容）
    
    Args:
        gguf_path: GGUF文件路径
        
    Returns:
        Dict: 模型信息
    """
    if not ENHANCED_AVAILABLE:
        raise ImportError("Enhanced GGUF utilities not available")
    
    return _get_gguf_info(gguf_path)


# 支持的量化类型（保持向后兼容）
SUPPORTED_QUANTIZATIONS = [
    'q4_0', 'q4_1', 'q5_0', 'q5_1', 'q8_0',
    'q2_k', 'q3_k', 'q4_k', 'q5_k', 'q6_k', 'q8_k'
]