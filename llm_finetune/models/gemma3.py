"""
Gemma3模型适配器 - 提供Gemma3模型的特定优化实现
"""

from typing import Any, List, Dict
import torch

from .base import BaseModelAdapter
from ..utils.logging import get_logger

logger = get_logger(__name__)


class Gemma3Adapter(BaseModelAdapter):
    """
    Gemma3模型适配器，提供针对Gemma3架构的优化
    """
    
    def get_model_type(self) -> str:
        return "gemma3"
    
    def get_supported_architectures(self) -> List[str]:
        return [
            "Gemma3ForCausalLM",
            "Gemma3Model",
            "GemmaForCausalLM",  # 向后兼容
            "GemmaModel"
        ]
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用Gemma3特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info("Applying Gemma3-specific optimizations")
        
        # 优化注意力机制
        model = self.optimize_attention(model)
        
        # 优化MLP层
        model = self.optimize_mlp(model)
        
        # 优化内存使用
        model = self.optimize_memory(model)
        
        # 配置Gemma3特定参数
        model = self._configure_gemma3_specifics(model, **kwargs)
        
        return model
    
    def _configure_gemma3_specifics(self, model: Any, **kwargs) -> Any:
        """
        配置Gemma3特定参数
        
        Args:
            model: 模型实例
            **kwargs: 配置参数
            
        Returns:
            Any: 配置后的模型
        """
        if not hasattr(model, 'config'):
            return model
        
        # 设置序列长度
        max_seq_length = kwargs.get('max_seq_length', 8192)
        if hasattr(model.config, 'max_position_embeddings'):
            model.config.max_position_embeddings = max_seq_length
        if hasattr(model.config, 'max_seq_length'):
            model.config.max_seq_length = max_seq_length
        
        # 配置Gemma3特定的参数
        if hasattr(model.config, 'hidden_activation'):
            # Gemma3可能使用特殊的激活函数
            pass
        
        # 配置RoPE参数
        if hasattr(model.config, 'rope_theta'):
            # Gemma3可能使用特定的RoPE基础频率
            model.config.rope_theta = 10000.0
        
        logger.debug("Gemma3-specific configuration applied")
        return model
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化Gemma3的注意力机制
        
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
            logger.info("Flash attention enabled for Gemma3")
        except ImportError as e:
            logger.warning(f"Flash attention not available: {e}")
        
        return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化Gemma3的MLP层
        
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
        
        # Gemma3可能使用特殊的激活函数
        try:
            from ..kernels.mlp import optimize_gelu
            model = optimize_gelu(model)
            logger.info("GeLU activation optimization applied for Gemma3")
        except ImportError as e:
            logger.debug(f"GeLU optimization not available: {e}")
        
        return model
    
    def optimize_memory(self, model: Any) -> Any:
        """
        优化Gemma3的内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.memory import optimize_gradient_checkpointing
            model = optimize_gradient_checkpointing(model)
            logger.info("Advanced gradient checkpointing applied for Gemma3")
        except ImportError as e:
            logger.warning(f"Advanced gradient checkpointing not available: {e}")
        
        # 优化KV缓存
        try:
            from ..kernels.memory import optimize_kv_cache
            model = optimize_kv_cache(model)
            logger.info("KV cache optimization applied for Gemma3")
        except ImportError as e:
            logger.warning(f"KV cache optimization not available: {e}")
        
        return model
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取Gemma3的LoRA目标模块
        
        Returns:
            List[str]: LoRA目标模块列表
        """
        return [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",
        ]
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取Gemma3的推荐配置
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        base_config = super().get_recommended_config()
        
        # Gemma3特定的推荐配置
        gemma3_config = {
            "max_seq_length": 8192,
            "use_flash_attention": True,
            "lora_rank": 16,
            "gradient_checkpointing": True,
            "mixed_precision": "bf16",  # Gemma3对bfloat16支持良好
        }
        
        return {**base_config, **gemma3_config}
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否为Gemma3架构
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为Gemma3模型
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        if 'gemma' in model_name and ('3' in model_name or '2' in model_name):
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if 'Gemma' in arch:
                return True
        
        # 检查配置特征
        config = model.config
        # Gemma模型有特定的配置特征
        if (hasattr(config, 'model_type') and 
            config.model_type.lower() == 'gemma'):
            return True
        
        # 检查词汇表大小（Gemma通常有256000的词汇表）
        if (hasattr(config, 'vocab_size') and
            config.vocab_size == 256000):
            return True
        
        return False
    
    def optimize_quantization(self, model: Any) -> Any:
        """
        优化Gemma3的量化支持
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.quantization import optimize_4bit_quantization
            model = optimize_4bit_quantization(model)
            logger.info("4-bit quantization optimization applied for Gemma3")
        except ImportError as e:
            logger.warning(f"Quantization optimization not available: {e}")
        
        # Gemma3对量化有特殊支持
        try:
            from ..kernels.quantization import optimize_gemma_quantization
            model = optimize_gemma_quantization(model)
            logger.info("Gemma-specific quantization optimization applied")
        except ImportError as e:
            logger.debug(f"Gemma-specific quantization not available: {e}")
        
        return model