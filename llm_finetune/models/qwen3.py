"""
Qwen3模型适配器 - 提供Qwen3模型的特定优化实现
"""

from typing import Any, List, Dict
import torch
import warnings

from .base import BaseModelAdapter
from ..utils.logging import get_logger

logger = get_logger(__name__)


class Qwen3Adapter(BaseModelAdapter):
    """
    Qwen3模型适配器，提供针对Qwen3架构的优化
    """
    
    def get_model_type(self) -> str:
        return "qwen3"
    
    def get_supported_architectures(self) -> List[str]:
        return [
            "Qwen2ForCausalLM",
            "Qwen2Model",
            "Qwen3ForCausalLM", 
            "Qwen3Model"
        ]
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用Qwen3特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info("Applying Qwen3-specific optimizations")
        
        # 优化注意力机制
        model = self.optimize_attention(model)
        
        # 优化MLP层
        model = self.optimize_mlp(model)
        
        # 优化内存使用
        model = self.optimize_memory(model)
        
        # 配置Qwen3特定参数
        model = self._configure_qwen3_specifics(model, **kwargs)
        
        return model
    
    def _configure_qwen3_specifics(self, model: Any, **kwargs) -> Any:
        """
        配置Qwen3特定参数
        
        Args:
            model: 模型实例
            **kwargs: 配置参数
            
        Returns:
            Any: 配置后的模型
        """
        if not hasattr(model, 'config'):
            return model
        
        # 设置序列长度（Qwen3支持长上下文）
        max_seq_length = kwargs.get('max_seq_length', 131072)
        if hasattr(model.config, 'max_position_embeddings'):
            model.config.max_position_embeddings = max_seq_length
        if hasattr(model.config, 'max_seq_length'):
            model.config.max_seq_length = max_seq_length
        
        # 配置分组查询注意力
        if hasattr(model.config, 'num_key_value_heads'):
            # 确保KV头数合理
            if (hasattr(model.config, 'num_attention_heads') and 
                model.config.num_key_value_heads > model.config.num_attention_heads):
                model.config.num_key_value_heads = model.config.num_attention_heads
        
        # 配置动态RoPE
        if hasattr(model.config, 'rope_scaling'):
            # Qwen3使用动态RoPE缩放
            model.config.rope_scaling = {
                "type": "dynamic",
                "factor": 2.0
            }
        
        logger.debug("Qwen3-specific configuration applied")
        return model
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化Qwen3的注意力机制
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.attention import optimize_grouped_query_attention
            model = optimize_grouped_query_attention(model)
            logger.info("Grouped query attention optimization applied")
        except ImportError as e:
            logger.warning(f"Grouped query attention optimization not available: {e}")
        
        # 应用Flash Attention
        try:
            from ..kernels.attention import enable_flash_attention
            model = enable_flash_attention(model)
            logger.info("Flash attention enabled for Qwen3")
        except ImportError as e:
            logger.warning(f"Flash attention not available: {e}")
        
        return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化Qwen3的MLP层
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.mlp import optimize_swiglu
            model = optimize_swiglu(model)
            logger.info("SwiGLU activation optimization applied")
        except ImportError as e:
            logger.warning(f"SwiGLU optimization not available: {e}")
        
        return model
    
    def optimize_memory(self, model: Any) -> Any:
        """
        优化Qwen3的内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.memory import optimize_kv_cache
            model = optimize_kv_cache(model)
            logger.info("KV cache optimization applied for Qwen3")
        except ImportError as e:
            logger.warning(f"KV cache optimization not available: {e}")
        
        # 应用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled for Qwen3")
        
        return model
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取Qwen3的LoRA目标模块
        
        Returns:
            List[str]: LoRA目标模块列表
        """
        return [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "qkv_proj",  # Qwen3可能有合并的QKV投影
        ]
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取Qwen3的推荐配置
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        base_config = super().get_recommended_config()
        
        # Qwen3特定的推荐配置
        qwen3_config = {
            "max_seq_length": 131072,  # Qwen3支持长上下文
            "use_flash_attention": True,
            "lora_rank": 32,  # Qwen3可能受益于更大的秩
            "gradient_checkpointing": True,
        }
        
        return {**base_config, **qwen3_config}
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否为Qwen3架构
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为Qwen3模型
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        if 'qwen' in model_name and '3' in model_name:
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if 'Qwen3' in arch or 'Qwen2' in arch:
                return True
        
        # 检查配置特征
        config = model.config
        if (hasattr(config, 'num_key_value_heads') and 
            hasattr(config, 'rope_scaling') and
            hasattr(config, 'vocab_size') and
            config.vocab_size == 152064):  # Qwen3的词汇表大小
            return True
        
        return False