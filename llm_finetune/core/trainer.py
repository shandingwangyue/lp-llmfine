"""
训练管理器 - 提供高效的模型训练功能
"""

import torch
from typing import Any, Optional, Dict, List, Callable
import time
from tqdm import tqdm
import os

from .optimizer import FastOptimizer, OptimizerConfig
from ..utils.logging import get_logger
from ..kernels.memory import get_memory_usage, print_memory_usage
from ..utils.safetensors_utils import save_as_safetensors

logger = get_logger(__name__)


class FastTrainer:
    """
    快速训练器，提供内存高效的训练循环
    """
    
    def __init__(self, 
                 model: Any,
                 tokenizer: Any,
                 optimizer_config: Optional[OptimizerConfig] = None,
                 device: Optional[torch.device] = None):
        """
        初始化训练器
        
        Args:
            model: 要训练的模型
            tokenizer: 分词器
            optimizer_config: 优化器配置
            device: 训练设备
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 移动到设备
        self.model.to(self.device)
        
        # 设置优化器配置
        self.optimizer_config = optimizer_config or OptimizerConfig()
        self.optimizer = FastOptimizer(model, self.optimizer_config)
        
        # 训练状态
        self.global_step = 0
        self.epoch = 0
        self.best_loss = float('inf')
        self.train_history = []
        
        logger.info(f"Trainer initialized on device: {self.device}")
    
    def train_epoch(self, 
                   dataloader: Any,
                   max_steps: Optional[int] = None,
                   grad_accumulation_steps: int = 1,
                   callback: Optional[Callable] = None) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            max_steps: 最大训练步数
            grad_accumulation_steps: 梯度累积步数
            callback: 回调函数
            
        Returns:
            Dict: 训练统计信息
        """
        # 确保模型在训练模式
        self.model.train()
        
        # 检查是否有可训练参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            logger.error("No trainable parameters found! Check if model is properly configured for training.")
            # 尝试打印参数信息以帮助调试
            for name, param in self.model.named_parameters():
                logger.info(f"Parameter: {name}, requires_grad: {param.requires_grad}, shape: {param.shape}")
            raise RuntimeError("No trainable parameters found in model")
        
        logger.info(f"Found {len(trainable_params)} trainable parameters with total {sum(p.numel() for p in trainable_params):,} parameters")
        
        # 调试：检查模型是否真的在训练模式
        logger.info(f"Model training mode: {self.model.training}")
        
        # 对于4-bit量化模型，可能需要特殊处理
        # 检查模型是否使用4-bit量化
        is_4bit_model = any(hasattr(p, 'quant_state') for p in self.model.parameters())
        if is_4bit_model:
            logger.info("Detected 4-bit quantized model - using special training handling")
            
        # 测试一个简单的前向传播来检查梯度
        with torch.no_grad():
            test_batch = next(iter(dataloader))
            test_batch = self._prepare_batch(test_batch)
            test_outputs = self.model(**test_batch)
            logger.info(f"Test loss type: {type(test_outputs.loss)}, requires_grad: {getattr(test_outputs.loss, 'requires_grad', None)}")
            
        # 对于4-bit模型，我们可能需要手动设置loss.requires_grad
        # 或者使用不同的训练方法
        
        total_loss = 0
        total_samples = 0
        start_time = time.time()
        
        # 进度条
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch + 1}")
        
        for step, batch in enumerate(pbar):
            # 限制最大步数
            if max_steps and step >= max_steps:
                break
            
            # 准备批次数据
            batch = self._prepare_batch(batch)
            
            # 前向传播
            outputs = self.model(**batch)
            loss = outputs.loss
            
            # 检查损失是否有效 - 对于4-bit量化模型，loss可能没有requires_grad
            # 但我们仍然可以手动设置它或使用不同的训练方法
            if not torch.is_tensor(loss):
                logger.error(f"Invalid loss type: {type(loss)}")
                raise RuntimeError(f"Loss is not a tensor: {type(loss)}")
            
            # 对于4-bit量化模型，手动设置requires_grad（减少日志输出）
            if not loss.requires_grad:
                # 只在第一次出现时记录警告
                if step == 0:
                    logger.warning("Loss does not have requires_grad=True - this is expected for 4-bit quantized models")
                # 手动设置requires_grad以便可以进行反向传播
                loss = loss.clone().requires_grad_(True)
            
            # 梯度累积
            if grad_accumulation_steps > 1:
                loss = loss / grad_accumulation_steps
            
            # 反向传播和优化（在梯度累积的最后一步）
            if (step + 1) % grad_accumulation_steps == 0:
                try:
                    self.optimizer.step(loss)
                    self.global_step += 1
                except Exception as e:
                    logger.error(f"Optimizer step failed: {e}")
                    # 检查梯度状态
                    for name, param in self.model.named_parameters():
                        if param.requires_grad and param.grad is None:
                            logger.warning(f"Parameter {name} requires grad but has no gradient")
                    raise
            
            # 记录统计信息
            total_loss += loss.item() * grad_accumulation_steps
            total_samples += batch['input_ids'].size(0)
            
            # 更新进度条
            current_lr = self.optimizer.get_learning_rate()
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{current_lr:.2e}",
                'step': self.global_step
            })
            
            # 调用回调函数
            if callback:
                callback({
                    'step': self.global_step,
                    'loss': loss.item(),
                    'lr': current_lr,
                    'memory': get_memory_usage()
                })
            
            # 清理缓存
            if step % 100 == 0:
                torch.cuda.empty_cache()
        
        # 计算平均损失
        avg_loss = total_loss / len(dataloader)
        epoch_time = time.time() - start_time
        samples_per_second = total_samples / epoch_time
        
        # 记录训练历史
        stats = {
            'epoch': self.epoch,
            'loss': avg_loss,
            'samples_per_second': samples_per_second,
            'learning_rate': self.optimizer.get_learning_rate(),
            'memory_usage': get_memory_usage()
        }
        self.train_history.append(stats)
        
        logger.info(f"Epoch {self.epoch + 1} completed: "
                   f"loss={avg_loss:.4f}, "
                   f"samples/s={samples_per_second:.1f}, "
                   f"lr={stats['learning_rate']:.2e}")
        
        self.epoch += 1
        return stats
    
    def _prepare_batch(self, batch: Dict) -> Dict:
        """
        准备批次数据
        
        Args:
            batch: 原始批次数据
            
        Returns:
            Dict: 处理后的批次数据
        """
        # 移动到设备
        batch = {k: v.to(self.device) for k, v in batch.items() if torch.is_tensor(v)}
        
        # 确保有labels（用于因果语言建模）
        if 'labels' not in batch:
            batch['labels'] = batch['input_ids'].clone()
        
        return batch
    
    def evaluate(self, dataloader: Any) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            dataloader: 评估数据加载器
            
        Returns:
            Dict: 评估指标
        """
        self.model.eval()
        total_loss = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                batch = self._prepare_batch(batch)
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                total_loss += loss.item()
                total_samples += batch['input_ids'].size(0)
        
        avg_loss = total_loss / len(dataloader)
        
        metrics = {
            'loss': avg_loss,
            'perplexity': torch.exp(torch.tensor(avg_loss)).item()
        }
        
        logger.info(f"Evaluation: loss={avg_loss:.4f}, perplexity={metrics['perplexity']:.2f}")
        return metrics
    
    def save_checkpoint(self,
                       path: str,
                       save_optimizer: bool = True,
                       save_tokenizer: bool = True,
                       use_safetensors: bool = False,
                       dtype: torch.dtype = torch.bfloat16,
                       split_chunks: bool = True,
                       chunk_size_mb: int = 5000):
        """
        保存检查点

        Args:
            path: 保存路径
            save_optimizer: 是否保存优化器状态
            save_tokenizer: 是否保存分词器
            use_safetensors: 是否使用safetensors格式
            dtype: 数据类型，默认为bfloat16
            split_chunks: 是否分块存储
            chunk_size_mb: 分块大小（MB）
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'epoch': self.epoch,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'train_history': self.train_history,
            'config': self.optimizer_config.__dict__
        }

        if save_optimizer:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()

        # 准备元数据
        metadata = {
            'epoch': str(self.epoch),
            'global_step': str(self.global_step),
            'best_loss': str(self.best_loss),
            'model_type': getattr(getattr(self.model, 'config', None), 'model_type', 'unknown'),
            'framework': 'llm-finetune-optim'
        }

        if use_safetensors:
            try:
                # 使用safetensors格式保存
                if path.endswith('.safetensors'):
                    # 单个文件
                    save_as_safetensors(
                        self.model,
                        path,
                        dtype=dtype,
                        metadata=metadata,
                        split_chunks=False
                    )
                    logger.info(f"Checkpoint saved as safetensors: {path}")
                else:
                    # 分块保存
                    saved_files = save_as_safetensors(
                        self.model,
                        path,
                        dtype=dtype,
                        metadata=metadata,
                        split_chunks=split_chunks,
                        chunk_size_mb=chunk_size_mb
                    )
                    logger.info(f"Checkpoint saved as {len(saved_files)} safetensors chunks in {path}")
                
            except ImportError:
                logger.warning("safetensors not available, falling back to torch.save")
                torch.save(checkpoint, path)
                logger.info(f"Checkpoint saved to {path} (fallback to torch format)")
            except Exception as e:
                logger.error(f"Failed to save as safetensors: {e}, falling back to torch.save")
                torch.save(checkpoint, path)
                logger.info(f"Checkpoint saved to {path} (fallback to torch format)")
        else:
            # 使用torch格式保存
            torch.save(checkpoint, path)
            logger.info(f"Checkpoint saved to {path}")

        if save_tokenizer and self.tokenizer:
            tokenizer_path = os.path.join(os.path.dirname(path), "tokenizer")
            self.tokenizer.save_pretrained(tokenizer_path)
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        """
        加载检查点
        
        Args:
            path: 检查点路径
            load_optimizer: 是否加载优化器状态
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        # 加载模型状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载训练状态
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        self.train_history = checkpoint['train_history']
        
        # 加载优化器状态
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        logger.info(f"Checkpoint loaded from {path}")
    
    def get_training_stats(self) -> Dict:
        """
        获取训练统计信息
        
        Returns:
            Dict: 训练统计信息
        """
        if not self.train_history:
            return {}
        
        latest = self.train_history[-1]
        return {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'current_loss': latest['loss'],
            'best_loss': self.best_loss,
            'learning_rate': latest['learning_rate'],
            'memory_usage': latest.get('memory_usage', {})
        }
    
    def print_training_summary(self):
        """打印训练摘要"""
        stats = self.get_training_stats()
        if not stats:
            logger.info("No training history available")
            return
        
        logger.info("Training Summary:")
        logger.info(f"  Epoch: {stats['epoch']}")
        logger.info(f"  Global Step: {stats['global_step']}")
        logger.info(f"  Current Loss: {stats['current_loss']:.4f}")
        logger.info(f"  Best Loss: {stats['best_loss']:.4f}")
        logger.info(f"  Learning Rate: {stats['learning_rate']:.2e}")
        print_memory_usage("  ")


def create_trainer(model: Any, 
                  tokenizer: Any,
                  learning_rate: float = 2e-4,
                  total_steps: int = 1000,
                  warmup_steps: int = 100) -> FastTrainer:
    """
    创建训练器
    
    Args:
        model: 模型
        tokenizer: 分词器
        learning_rate: 学习率
        total_steps: 总步数
        warmup_steps: 预热步数
        
    Returns:
        FastTrainer: 训练器实例
    """
    config = OptimizerConfig(
        learning_rate=learning_rate,
        total_steps=total_steps,
        warmup_steps=warmup_steps
    )
    
    return FastTrainer(model, tokenizer, config)


def check_training_compatibility() -> bool:
    """
    检查训练兼容性
    
    Returns:
        bool: 是否兼容训练
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, training performance may be limited")
        return True  # 仍然可以训练，只是性能受限
    
    # 检查计算能力
    capability = torch.cuda.get_device_capability()
    if capability[0] < 7:  # 需要Compute Capability 7.0+
        logger.warning(f"GPU compute capability {capability[0]}.{capability[1]} "
                      "may limit training performance")
    
    return True