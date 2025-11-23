"""
优化引擎 - 提供高效的优化器配置和梯度管理
"""

import torch
from typing import Any, Optional, Dict
from dataclasses import dataclass

from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizerConfig:
    """
    优化器配置类
    """
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    use_8bit_optimizer: bool = True
    optimizer_type: str = "adamw"  # adamw, adam, sgd, etc.
    warmup_steps: int = 100
    total_steps: int = 1000
    scheduler_type: str = "cosine"  # cosine, linear, constant


class FastOptimizer:
    """
    快速优化器，提供内存高效的优化实现
    """
    
    def __init__(self, model: Any, config: OptimizerConfig):
        """
        初始化优化器
        
        Args:
            model: 要优化的模型
            config: 优化器配置
        """
        self.model = model
        self.config = config
        self.optimizer = None
        self.scheduler = None
        
        self._setup_optimizer()
        self._setup_scheduler()
    
    def _setup_optimizer(self):
        """设置优化器"""
        try:
            # 尝试使用8-bit优化器（如果可用）
            if self.config.use_8bit_optimizer:
                try:
                    import bitsandbytes as bnb
                    # 获取需要训练的参数
                    params = [p for p in self.model.parameters() if p.requires_grad]
                    
                    if self.config.optimizer_type == "adamw":
                        self.optimizer = bnb.optim.AdamW8bit(
                            params,
                            lr=self.config.learning_rate,
                            betas=(self.config.beta1, self.config.beta2),
                            eps=self.config.epsilon,
                            weight_decay=self.config.weight_decay
                        )
                    elif self.config.optimizer_type == "adam":
                        self.optimizer = bnb.optim.Adam8bit(
                            params,
                            lr=self.config.learning_rate,
                            betas=(self.config.beta1, self.config.beta2),
                            eps=self.config.epsilon,
                            weight_decay=self.config.weight_decay
                        )
                    else:
                        # 回退到标准优化器
                        self._setup_standard_optimizer()
                    
                    logger.info("8-bit optimizer initialized")
                    return
                    
                except ImportError:
                    logger.warning("BitsAndBytes not available, using standard optimizer")
            
            # 使用标准优化器
            self._setup_standard_optimizer()
            
        except Exception as e:
            logger.error(f"Failed to setup optimizer: {e}")
            raise
    
    def _setup_standard_optimizer(self):
        """设置标准优化器"""
        params = [p for p in self.model.parameters() if p.requires_grad]
        
        if self.config.optimizer_type == "adamw":
            self.optimizer = torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                betas=(self.config.beta1, self.config.beta2),
                eps=self.config.epsilon,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer_type == "adam":
            self.optimizer = torch.optim.Adam(
                params,
                lr=self.config.learning_rate,
                betas=(self.config.beta1, self.config.beta2),
                eps=self.config.epsilon,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer_type == "sgd":
            self.optimizer = torch.optim.SGD(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {self.config.optimizer_type}")
        
        logger.info(f"Standard {self.config.optimizer_type} optimizer initialized")
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        if self.config.scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.total_steps - self.config.warmup_steps
            )
        elif self.config.scheduler_type == "linear":
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.1,
                total_iters=self.config.total_steps - self.config.warmup_steps
            )
        elif self.config.scheduler_type == "constant":
            self.scheduler = torch.optim.lr_scheduler.ConstantLR(
                self.optimizer,
                factor=1.0
            )
        else:
            logger.warning(f"Unknown scheduler type: {self.config.scheduler_type}, using constant")
            self.scheduler = None
    
    def step(self, loss: torch.Tensor, grad_norm_clip: Optional[float] = None):
        """
        执行优化步骤
        
        Args:
            loss: 损失值
            grad_norm_clip: 梯度裁剪阈值，如果为None则使用配置中的值
        """
        # 清零梯度
        self.optimizer.zero_grad()
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        clip_value = grad_norm_clip if grad_norm_clip is not None else self.config.max_grad_norm
        if clip_value > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_value)
        
        # 更新参数
        self.optimizer.step()
        
        # 更新学习率
        if self.scheduler is not None:
            self.scheduler.step()
    
    def get_learning_rate(self) -> float:
        """
        获取当前学习率
        
        Returns:
            float: 当前学习率
        """
        for param_group in self.optimizer.param_groups:
            return param_group['lr']
        return self.config.learning_rate
    
    def state_dict(self) -> Dict:
        """
        获取优化器状态
        
        Returns:
            Dict: 优化器状态
        """
        return {
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler else None,
            'config': self.config.__dict__
        }
    
    def load_state_dict(self, state_dict: Dict):
        """
        加载优化器状态
        
        Args:
            state_dict: 优化器状态
        """
        self.optimizer.load_state_dict(state_dict['optimizer'])
        if self.scheduler and state_dict['scheduler']:
            self.scheduler.load_state_dict(state_dict['scheduler'])


def create_optimizer_config(learning_rate: float = 2e-4, 
                           total_steps: int = 1000,
                           warmup_steps: int = 100) -> OptimizerConfig:
    """
    创建优化器配置
    
    Args:
        learning_rate: 学习率
        total_steps: 总步数
        warmup_steps: 预热步数
        
    Returns:
        OptimizerConfig: 优化器配置
    """
    return OptimizerConfig(
        learning_rate=learning_rate,
        total_steps=total_steps,
        warmup_steps=warmup_steps
    )


def check_optimizer_compatibility() -> bool:
    """
    检查优化器兼容性
    
    Returns:
        bool: 是否兼容8-bit优化器
    """
    try:
        import bitsandbytes as bnb
        return True
    except ImportError:
        logger.warning("BitsAndBytes not available, 8-bit optimizer disabled")
        return False


def get_optimizer_memory_usage(model: Any, use_8bit: bool = True) -> float:
    """
    估算优化器内存使用
    
    Args:
        model: 模型实例
        use_8bit: 是否使用8-bit优化器
        
    Returns:
        float: 内存使用量（GB）
    """
    # 计算可训练参数数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if use_8bit:
        # 8-bit优化器：每个参数约2字节（参数+梯度+优化器状态）
        memory_bytes = trainable_params * 2
    else:
        # 32-bit优化器：每个参数约12字节（参数4 + 梯度4 + 动量4）
        memory_bytes = trainable_params * 12
    
    return memory_bytes / (1024 ** 3)  # 转换为GB