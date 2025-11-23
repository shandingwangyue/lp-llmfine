"""
日志工具 - 提供统一的日志配置和管理
"""

import logging
import sys
from typing import Optional
from datetime import datetime
import os


def setup_logger(
    name: str = "llm_finetune",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    console: bool = True,
    format_str: Optional[str] = None
) -> logging.Logger:
    """
    设置和配置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径，如果为None则不写入文件
        console: 是否在控制台输出
        format_str: 日志格式字符串
        
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除现有的处理器
    logger.handlers.clear()
    
    # 设置日志格式
    if format_str is None:
        format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    formatter = logging.Formatter(format_str)
    
    # 添加控制台处理器
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # 添加文件处理器
    if log_file:
        # 确保日志目录存在
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # 防止日志传递给父记录器
    logger.propagate = False
    
    return logger


def get_logger(name: str = "llm_finetune") -> logging.Logger:
    """
    获取日志记录器，如果不存在则创建
    
    Args:
        name: 日志记录器名称
        
    Returns:
        logging.Logger: 日志记录器实例
    """
    logger = logging.getLogger(name)
    
    # 如果记录器没有处理器，则进行配置
    if not logger.handlers:
        # 默认配置：控制台输出，INFO级别
        setup_logger(name, logging.INFO, console=True)
    
    return logger


class TrainingLogger:
    """
    训练过程专用日志记录器
    """
    
    def __init__(self, log_dir: Optional[str] = None, experiment_name: Optional[str] = None):
        """
        初始化训练日志记录器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
        """
        self.log_dir = log_dir or "./logs"
        self.experiment_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 创建实验目录
        self.experiment_dir = os.path.join(self.log_dir, self.experiment_name)
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # 设置日志文件
        log_file = os.path.join(self.experiment_dir, "training.log")
        
        # 创建日志记录器
        self.logger = setup_logger(
            name=f"training_{self.experiment_name}",
            level=logging.INFO,
            log_file=log_file,
            console=True,
            format_str="%(asctime)s - %(levelname)s - %(message)s"
        )
        
        # 创建指标文件
        self.metrics_file = os.path.join(self.experiment_dir, "metrics.csv")
        self._init_metrics_file()
    
    def _init_metrics_file(self):
        """初始化指标CSV文件"""
        with open(self.metrics_file, 'w', encoding='utf-8') as f:
            f.write("epoch,step,loss,learning_rate,perplexity,tokens_per_second,gpu_memory\n")
    
    def log_metrics(self, epoch: int, step: int, metrics: dict):
        """
        记录训练指标
        
        Args:
            epoch: 当前epoch
            step: 当前step
            metrics: 指标字典
        """
        # 写入CSV文件
        line = f"{epoch},{step},{metrics.get('loss', '')},{metrics.get('learning_rate', '')},"
        line += f"{metrics.get('perplexity', '')},{metrics.get('tokens_per_second', '')},"
        line += f"{metrics.get('gpu_memory', '')}\n"
        
        with open(self.metrics_file, 'a', encoding='utf-8') as f:
            f.write(line)
        
        # 记录到日志
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))])
        self.logger.info(f"Epoch {epoch}, Step {step} - {metrics_str}")
    
    def log_info(self, message: str):
        """记录信息日志"""
        self.logger.info(message)
    
    def log_warning(self, message: str):
        """记录警告日志"""
        self.logger.warning(message)
    
    def log_error(self, message: str):
        """记录错误日志"""
        self.logger.error(message)
    
    def log_debug(self, message: str):
        """记录调试日志"""
        self.logger.debug(message)
    
    def get_experiment_dir(self) -> str:
        """获取实验目录"""
        return self.experiment_dir


# 全局默认日志记录器
default_logger = get_logger()


def log_info(message: str):
    """记录信息日志"""
    default_logger.info(message)


def log_warning(message: str):
    """记录警告日志"""
    default_logger.warning(message)


def log_error(message: str):
    """记录错误日志"""
    default_logger.error(message)


def log_debug(message: str):
    """记录调试日志"""
    default_logger.debug(message)