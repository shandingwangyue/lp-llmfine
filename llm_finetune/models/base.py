"""
基础模型适配器 - 定义模型优化的统一接口
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import torch
import warnings

from ..utils.logging import get_logger

logger = get_logger(__name__)


class BaseModelAdapter(ABC):
    """
    基础模型适配器抽象类，定义统一的优化接口
    """
    
    def __init__(self):
        self.model_type = self.get_model_type()
        self.supported_architectures = self.get_supported_architectures()
    
    @abstractmethod
    def get_model_type(self) -> str:
        """
        获取模型类型标识
        
        Returns:
            str: 模型类型标识
        """
        pass
    
    @abstractmethod
    def get_supported_architectures(self) -> List[str]:
        """
        获取支持的模型架构列表
        
        Returns:
            List[str]: 支持的架构名称列表
        """
        pass
    
    def optimize(self, model: Any, **kwargs) -> Any:
        """
        应用模型优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        logger.info(f"Applying optimizations for {self.model_type}")
        
        # 检查模型架构是否支持
        if not self._check_architecture_support(model):
            warnings.warn(
                f"Model architecture {model.config.architectures} may not be fully "
                f"supported by {self.model_type} adapter. Using generic optimizations."
            )
        
        # 应用通用优化
        model = self._apply_general_optimizations(model, **kwargs)

        # 应用特定优化
        model = self._apply_specific_optimizations(model, **kwargs)
        
        # 应用LoRA优化（如果适用）
        model = self.optimize_lora(model)

        logger.info(f"Optimizations applied successfully for {self.model_type}")
        return model
    
    def _check_architecture_support(self, model: Any) -> bool:
        """
        检查模型架构是否支持
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否支持该架构
        """
        if not hasattr(model, 'config') or not hasattr(model.config, 'architectures'):
            return False
        
        model_architectures = model.config.architectures or []
        for arch in model_architectures:
            if arch in self.supported_architectures:
                return True
        
        return False
    
    def _apply_general_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用通用优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        # 启用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.debug("Gradient checkpointing enabled")
        
        # 配置模型参数
        if hasattr(model, 'config'):
            # 设置序列长度
            max_seq_length = kwargs.get('max_seq_length', 2048)
            if hasattr(model.config, 'max_position_embeddings'):
                model.config.max_position_embeddings = max_seq_length
            if hasattr(model.config, 'max_seq_length'):
                model.config.max_seq_length = max_seq_length
        
        return model
    
    @abstractmethod
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        """
        应用模型特定的优化
        
        Args:
            model: 原始模型
            **kwargs: 优化参数
            
        Returns:
            Any: 优化后的模型
        """
        pass
    
    def get_lora_target_modules(self) -> List[str]:
        """
        获取LoRA目标模块列表
        
        Returns:
            List[str]: LoRA目标模块名称列表
        """
        from ..config.model_config import get_lora_targets
        return get_lora_targets(self.model_type)
    
    def optimize_attention(self, model: Any) -> Any:
        """
        优化注意力机制

        Args:
            model: 原始模型

        Returns:
            Any: 优化后的模型
        """
        # 默认实现，子类可以重写
        try:
            from ..kernels.attention import apply_attention_optimizations
            return apply_attention_optimizations(model)
        except ImportError:
            logger.warning("Attention optimization not available")
            return model
    
    def optimize_mlp(self, model: Any) -> Any:
        """
        优化MLP层

        Args:
            model: 原始模型

        Returns:
            Any: 优化后的模型
        """
        # 默认实现，子类可以重写
        try:
            from ..kernels.mlp import optimize_swiglu
            return optimize_swiglu(model)
        except ImportError:
            logger.warning("MLP optimization not available")
            return model

    def optimize_lora(self, model: Any) -> Any:
        """
        优化LoRA计算

        Args:
            model: 原始模型

        Returns:
            Any: 优化后的模型
        """
        # 默认实现，子类可以重写
        try:
            from ..kernels.lora import apply_lora_optimizations
            return apply_lora_optimizations(model)
        except ImportError:
            logger.warning("LoRA optimization not available")
            return model
    
    def optimize_memory(self, model: Any) -> Any:
        """
        优化内存使用
        
        Args:
            model: 原始模型
            
        Returns:
            Any: 优化后的模型
        """
        # 默认实现，子类可以重写
        try:
            from ..kernels.memory import optimize_memory_usage
            return optimize_memory_usage(model)
        except ImportError:
            logger.warning("Memory optimization not available")
            return model
    
    def get_recommended_config(self) -> Dict[str, Any]:
        """
        获取推荐的配置参数
        
        Returns:
            Dict[str, Any]: 推荐配置字典
        """
        from ..config.model_config import get_model_config
        config = get_model_config(self.model_type)
        
        return {
            "lora_rank": config.get("recommended_r", 16),
            "lora_alpha": config.get("recommended_alpha", 32),
            "max_seq_length": config.get("max_seq_length", 2048),
            "target_modules": config.get("lora_targets", []),
        }
    
    def validate_model(self, model: Any) -> bool:
        """
        验证模型是否适合该适配器
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否适合
        """
        if not hasattr(model, 'config'):
            return False
        
        # 检查模型名称
        model_name = getattr(model.config, '_name_or_path', '').lower()
        if self.model_type in model_name:
            return True
        
        # 检查架构
        architectures = getattr(model.config, 'architectures', [])
        for arch in architectures:
            if any(supported in arch.lower() for supported in self.supported_architectures):
                return True
        
        return False


class GenericAdapter(BaseModelAdapter):
    """
    通用模型适配器，用于不支持的模型类型
    """
    
    def get_model_type(self) -> str:
        return "generic"
    
    def get_supported_architectures(self) -> List[str]:
        return ["*"]  # 支持所有架构
    
    def _apply_specific_optimizations(self, model: Any, **kwargs) -> Any:
        # 通用模型只应用基本优化
        logger.info("Using generic optimizations")
        return model