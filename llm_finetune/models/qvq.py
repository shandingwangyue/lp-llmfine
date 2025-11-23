"""
QVQ模型适配器 - 提供QVQ模型的特定优化实现
"""

from typing import Any, List, Dict
import torch

from .base import BaseModelAdapter
from ..utils.logging import get_logger

logger = get_logger(__name__)


class QVQAdapter(BaseModelAdapter):
    """
    QVQ模型适配器，提供针对QVQ架构的优化
    """
    
    def get_model_type(self) -> str:
        return "qvq"
    
    def get_supported_architectures(self) -> List[str]:
        return [
            "QVQForCausalLM",
            "QVQModel",
            "QwenForCausalLM",  # QVQ可能基于Qwen架构
            "QwenModel"
        ]
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用QVQ特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info("Applying QVQ-specific optimizations")
        
        # 优化注意力机制
        model = self.optimize_attention(model)
        
        # 优化MLP层
        model = self.optimize_mlp(model)
        
        # 优化内存使用
        model = self.optimize_memory(model)
        
        # 配置QVQ特定参数
        model = self._configure_qvq_specifics(model, **kwargs)
        
        return model
    
    def _configure_qvq_specifics(self, model: Any, **kwargs) -> Any:
        """
        配置QVQ特定参数
        
        Args:
            model: 模型实例
            **kwargs: 配置参数
            
        Returns:
            Any: 配置后的模型
        """
        if not hasattr(model, 'config'):
            return model
        
        # 设置序列长度
        max_seq_length = kwargs.get('max_seq_length', 4096)
        if hasattr(model.config, 'max_position_embeddings'):
            model.config.max_position_embeddings = max_seq_length
        if hasattr(model.config, 'max_seq_length'):
            model.config.max_seq_length = max_seq_length
        
        # QVQ可能使用特殊的注意力配置
        if hasattr(model.config, 'attention_type'):
            # 确保注意力类型兼容
            pass
        
        logger.debug("QVQ-specific configuration applied")
        return model
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化QVQ的注意力机制
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.attention import optimize_multi_head_attention
            model = optimize_multi_head_attention(model)
            logger.info("Multi-head attention optimization applied")
        except ImportError as e:
            logger.warning(f"Multi-head attention optimization not available: {e}")
        
        # 应用Flash Attention
        try:
            from ..kernels.attention import enable_flash_attention
            model = enable_flash_attention(model)
            logger.info("Flash attention enabled for QVQ")
        except ImportError as e:
            logger.warning(f"Flash attention not available: {e}")
        
        return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化QVQ的MLP层
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.mlp import optimize_geglu
            model = optimize_geglu(model)
            logger.info("GEGLU activation optimization applied")
        except ImportError as e:
            logger.warning(f"GEGLU optimization not available: {e}")
        
        # QVQ可能使用特殊的激活函数
        try:
            from ..kernels.mlp import optimize_custom_activations
            model = optimize_custom_activations(model)
            logger.info("Custom activation optimization applied for QVQ")
        except ImportError as e:
            logger.debug(f"Custom activation optimization not available: {e}")
        
        return model
    
    def optimize_memory(self, model: Any) -> Any:
        """
        优化QVQ的内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.memory import optimize_attention_memory
            model = optimize_attention_memory(model)
            logger.info("Attention memory optimization applied for QVQ")
        except ImportError as e:
            logger.warning(f"Attention memory optimization not available: {e}")
        
        # 应用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled for QVQ")
        
        return model
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取QVQ的LoRA目标模块
        
        Returns:
            List[str]: LoRA目标模块列表
        """
        # QVQ可能使用不同的模块命名
        return [
            "query", "key", "value", "dense",
            "intermediate", "output",
            "q_proj", "k_proj", "v_proj", "o_proj",  # 备用名称
            "gate_proj", "up_proj", "down_proj",
        ]
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取QVQ的推荐配置
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        base_config = super().get_recommended_config()
        
        # QVQ特定的推荐配置
        qvq_config = {
            "max_seq_length": 4096,
            "use_flash_attention": True,
            "lora_rank": 16,
            "gradient_checkpointing": True,
            "lora_alpha": 32,
        }
        
        return {**base_config, **qvq_config}
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否为QVQ架构
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为QVQ模型
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        if 'qvq' in model_name:
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if 'QVQ' in arch:
                return True
        
        # 检查配置特征
        config = model.config
        # QVQ可能有特殊的配置参数
        
        # 检查是否基于Qwen架构
        if (hasattr(config, 'model_type') and 
            config.model_type.lower() in ['qwen', 'qvq']):
            return True
        
        return False
    
    def optimize_quantization(self, model: Any) -> Any:
        """
        优化QVQ的量化支持
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.quantization import optimize_4bit_quantization
            model = optimize_4bit_quantization(model)
            logger.info("4-bit quantization optimization applied for QVQ")
        except ImportError as e:
            logger.warning(f"Quantization optimization not available: {e}")
        
        return model