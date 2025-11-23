"""
Llama模型适配器 - 提供Llama模型的特定优化实现
"""

from typing import Any, List, Dict
import torch

from .base import BaseModelAdapter
from ..utils.logging import get_logger

logger = get_logger(__name__)


class LlamaAdapter(BaseModelAdapter):
    """
    Llama模型适配器，提供针对Llama架构的优化
    """
    
    def get_model_type(self) -> str:
        return "llama"
    
    def get_supported_architectures(self) -> List[str]:
        return [
            "LlamaForCausalLM",
            "LlamaModel",
            "Llama3ForCausalLM",
            "Llama3Model",
            "Llama2ForCausalLM",
            "Llama2Model"
        ]
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用Llama特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info("Applying Llama-specific optimizations")
        
        # 优化注意力机制
        model = self.optimize_attention(model)
        
        # 优化MLP层
        model = self.optimize_mlp(model)
        
        # 优化内存使用
        model = self.optimize_memory(model)
        
        # 配置Llama特定参数
        model = self._configure_llama_specifics(model, **kwargs)
        
        return model
    
    def _configure_llama_specifics(self, model: Any, **kwargs) -> Any:
        """
        配置Llama特定参数
        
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
        
        # 配置RoPE参数
        if hasattr(model.config, 'rope_theta'):
            # Llama使用特定的RoPE基础频率
            model.config.rope_theta = 10000.0
        
        # Llama 3可能有特殊的配置
        if hasattr(model.config, 'num_key_value_heads'):
            # 确保KV头数合理
            if (hasattr(model.config, 'num_attention_heads') and 
                model.config.num_key_value_heads > model.config.num_attention_heads):
                model.config.num_key_value_heads = model.config.num_attention_heads
        
        logger.debug("Llama-specific configuration applied")
        return model
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化Llama的注意力机制
        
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
            logger.info("Flash attention enabled for Llama")
        except ImportError as e:
            logger.warning(f"Flash attention not available: {e}")
        
        # 优化RoPE
        try:
            from ..kernels.rope import optimize_rope_embedding
            model = optimize_rope_embedding(model)
            logger.info("RoPE optimization applied for Llama")
        except ImportError as e:
            logger.warning(f"RoPE optimization not available: {e}")
        
        return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化Llama的MLP层
        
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
        优化Llama的内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.memory import optimize_kv_cache
            model = optimize_kv_cache(model)
            logger.info("KV cache optimization applied for Llama")
        except ImportError as e:
            logger.warning(f"KV cache optimization not available: {e}")
        
        # 应用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled for Llama")
        
        return model
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取Llama的LoRA目标模块
        
        Returns:
            List[str]: LoRA目标模块列表
        """
        return [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取Llama的推荐配置
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        base_config = super().get_recommended_config()
        
        # Llama特定的推荐配置
        llama_config = {
            "max_seq_length": 4096,
            "use_flash_attention": True,
            "lora_rank": 16,
            "gradient_checkpointing": True,
            "mixed_precision": "bf16",
        }
        
        return {**base_config, **llama_config}
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否为Llama架构
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为Llama模型
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        if any(name in model_name for name in ['llama', 'llama2', 'llama3']):
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if 'Llama' in arch:
                return True
        
        # 检查配置特征
        config = model.config
        if (hasattr(config, 'model_type') and 
            config.model_type.lower() == 'llama'):
            return True
        
        # 检查是否使用SwiGLU激活
        if (hasattr(config, 'hidden_act') and
            config.hidden_act == 'silu'):  # Llama使用SwiGLU (silu)
            return True
        
        return False
    
    def optimize_quantization(self, model: Any) -> Any:
        """
        优化Llama的量化支持
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.quantization import optimize_4bit_quantization
            model = optimize_4bit_quantization(model)
            logger.info("4-bit quantization optimization applied for Llama")
        except ImportError as e:
            logger.warning(f"Quantization optimization not available: {e}")
        
        return model