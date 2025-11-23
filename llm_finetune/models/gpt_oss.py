"""
GPT-OSS模型适配器 - 提供GPT-OSS模型的特定优化实现
"""

from typing import Any, List, Dict
import torch
import warnings

from .base import BaseModelAdapter
from ..utils.logging import get_logger

logger = get_logger(__name__)


class GPTOSSAdapter(BaseModelAdapter):
    """
    GPT-OSS模型适配器，提供针对GPT-OSS架构的优化
    """
    
    def get_model_type(self) -> str:
        return "gpt_oss"
    
    def get_supported_architectures(self) -> List[str]:
        return [
            "GPT2LMHeadModel",
            "GPT2Model",
            "GPTNeoXForCausalLM",
            "GPTNeoXModel",
            "GPTJForCausalLM",
            "GPTJModel",
            "CodeGenForCausalLM",
            "CodeGenModel"
        ]
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用GPT-OSS特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info("Applying GPT-OSS-specific optimizations")
        
        # 优化注意力机制
        model = self.optimize_attention(model)
        
        # 优化MLP层
        model = self.optimize_mlp(model)
        
        # 优化内存使用
        model = self.optimize_memory(model)
        
        # 配置GPT-OSS特定参数
        model = self._configure_gpt_oss_specifics(model, **kwargs)
        
        return model
    
    def _configure_gpt_oss_specifics(self, model: Any, **kwargs) -> Any:
        """
        配置GPT-OSS特定参数
        
        Args:
            model: 模型实例
            **kwargs: 配置参数
            
        Returns:
            Any: 配置后的模型
        """
        if not hasattr(model, 'config'):
            return model
        
        # 设置序列长度
        max_seq_length = kwargs.get('max_seq_length', 2048)
        if hasattr(model.config, 'max_position_embeddings'):
            model.config.max_position_embeddings = max_seq_length
        if hasattr(model.config, 'max_seq_length'):
            model.config.max_seq_length = max_seq_length
        
        # 配置注意力机制
        if hasattr(model.config, 'n_positions'):
            model.config.n_positions = max_seq_length
        
        # 配置层归一化
        if hasattr(model.config, 'layer_norm_epsilon'):
            # 确保层归一化稳定性
            model.config.layer_norm_epsilon = 1e-5
        
        # 配置激活函数
        if hasattr(model.config, 'activation_function'):
            # GPT-OSS通常使用GELU激活
            model.config.activation_function = "gelu_new"
        
        logger.debug("GPT-OSS-specific configuration applied")
        return model
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化GPT-OSS的注意力机制
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        # 应用GPT特定的注意力优化
        try:
            from ..kernels.attention import optimize_gpt_attention
            model = optimize_gpt_attention(model)
            logger.info("GPT-specific attention optimizations applied")
        except ImportError as e:
            logger.warning(f"GPT attention optimization not available: {e}")
        
        # 应用Flash Attention
        try:
            from ..kernels.attention import enable_flash_attention
            model = enable_flash_attention(model)
            logger.info("Flash attention enabled for GPT-OSS")
        except ImportError as e:
            logger.warning(f"Flash attention not available: {e}")
        
        return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化GPT-OSS的MLP层
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.mlp import optimize_gelu
            model = optimize_gelu(model)
            logger.info("GELU activation optimization applied")
        except ImportError as e:
            logger.warning(f"GELU optimization not available: {e}")
        
        return model
    
    def optimize_memory(self, model: Any) -> Any:
        """
        优化GPT-OSS的内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        try:
            from ..kernels.memory import optimize_attention_memory
            model = optimize_attention_memory(model)
            logger.info("Attention memory optimization applied for GPT-OSS")
        except ImportError as e:
            logger.warning(f"Attention memory optimization not available: {e}")
        
        # 应用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled for GPT-OSS")
        
        return model
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取GPT-OSS的LoRA目标模块
        
        Returns:
            List[str]: LoRA目标模块列表
        """
        return [
            "c_attn",  # GPT-2风格的注意力投影
            "c_proj",  # 输出投影
            "c_fc",    # 前馈网络第一层
            "c_proj",  # 前馈网络第二层
            "q_proj", "k_proj", "v_proj", "o_proj",  # 现代GPT风格
            "query", "key", "value", "dense",        # 通用名称
            "attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj",  # 模块化名称
        ]
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取GPT-OSS的推荐配置
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        base_config = super().get_recommended_config()
        
        # GPT-OSS特定的推荐配置
        gpt_oss_config = {
            "max_seq_length": 2048,
            "use_flash_attention": True,
            "lora_rank": 16,
            "gradient_checkpointing": True,
            "learning_rate": 1e-4,
            "batch_size": 4,
        }
        
        return {**base_config, **gpt_oss_config}
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否为GPT-OSS架构
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为GPT-OSS模型
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        gpt_keywords = ['gpt', 'codegen', 'pythia', 'cerebras']
        if any(keyword in model_name for keyword in gpt_keywords):
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if any(keyword in arch for keyword in ['GPT', 'CodeGen']):
                return True
        
        # 检查配置特征
        config = model.config
        if (hasattr(config, 'n_layer') and 
            hasattr(config, 'n_head') and
            hasattr(config, 'n_embd')):
            # 典型的GPT架构特征
            return True
        
        return False