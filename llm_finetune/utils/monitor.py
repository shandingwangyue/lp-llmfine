"""
性能监控模块 - 提供训练和推理性能监控功能
"""

import time
import psutil
import torch
from typing import Dict, Any, Optional
from dataclasses import dataclass

from .logging import get_logger

logger = get_logger(__name__)


@dataclass
class PerformanceMetrics:
    """性能指标数据类"""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    gpu_memory_used: Optional[float] = None  # MB
    gpu_utilization: Optional[float] = None  # %
    samples_per_second: Optional[float] = None
    tokens_per_second: Optional[float] = None


class PerformanceMonitor:
    """
    性能监控器，用于跟踪训练和推理性能
    """
    
    def __init__(self, interval: float = 1.0):
        """
        初始化性能监控器
        
        Args:
            interval: 监控间隔（秒）
        """
        self.interval = interval
        self.metrics_history = []
        self.start_time = time.time()
        self.last_check = self.start_time
        
    def record_metrics(self, 
                      samples_processed: Optional[int] = None,
                      tokens_processed: Optional[int] = None) -> PerformanceMetrics:
        """
        记录性能指标
        
        Args:
            samples_processed: 处理的样本数量
            tokens_processed: 处理的token数量
            
        Returns:
            PerformanceMetrics: 性能指标
        """
        current_time = time.time()
        elapsed = current_time - self.last_check
        
        if elapsed < self.interval:
            # 还未到记录间隔
            return None
        
        # 获取系统指标
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        
        metrics = PerformanceMetrics(
            timestamp=current_time,
            cpu_percent=cpu_percent,
            memory_percent=memory_percent
        )
        
        # 获取GPU指标（如果可用）
        if torch.cuda.is_available():
            try:
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024  # MB
                metrics.gpu_memory_used = gpu_memory
                
                # 注意：GPU利用率需要额外库支持，这里简化处理
                metrics.gpu_utilization = 0.0  # 占位符
                
            except Exception as e:
                logger.warning(f"Failed to get GPU metrics: {e}")
        
        # 计算吞吐量
        if samples_processed is not None and elapsed > 0:
            metrics.samples_per_second = samples_processed / elapsed
        
        if tokens_processed is not None and elapsed > 0:
            metrics.tokens_per_second = tokens_processed / elapsed
        
        self.metrics_history.append(metrics)
        self.last_check = current_time
        
        return metrics
    
    def get_summary(self) -> Dict[str, Any]:
        """
        获取性能摘要
        
        Returns:
            Dict: 性能摘要
        """
        if not self.metrics_history:
            return {}
        
        # 计算平均值
        avg_cpu = sum(m.cpu_percent for m in self.metrics_history) / len(self.metrics_history)
        avg_memory = sum(m.memory_percent for m in self.metrics_history) / len(self.metrics_history)
        
        summary = {
            'total_time': time.time() - self.start_time,
            'avg_cpu_percent': avg_cpu,
            'avg_memory_percent': avg_memory,
            'total_measurements': len(self.metrics_history)
        }
        
        # 添加GPU统计（如果可用）
        gpu_metrics = [m for m in self.metrics_history if m.gpu_memory_used is not None]
        if gpu_metrics:
            avg_gpu_memory = sum(m.gpu_memory_used for m in gpu_metrics) / len(gpu_metrics)
            summary['avg_gpu_memory_mb'] = avg_gpu_memory
        
        # 添加吞吐量统计
        sps_metrics = [m for m in self.metrics_history if m.samples_per_second is not None]
        if sps_metrics:
            avg_sps = sum(m.samples_per_second for m in sps_metrics) / len(sps_metrics)
            summary['avg_samples_per_second'] = avg_sps
        
        tps_metrics = [m for m in self.metrics_history if m.tokens_per_second is not None]
        if tps_metrics:
            avg_tps = sum(m.tokens_per_second for m in tps_metrics) / len(tps_metrics)
            summary['avg_tokens_per_second'] = avg_tps
        
        return summary
    
    def print_summary(self, prefix: str = ""):
        """
        打印性能摘要
        
        Args:
            prefix: 前缀信息
        """
        summary = self.get_summary()
        if not summary:
            logger.info(f"{prefix}No performance data available")
            return
        
        logger.info(f"{prefix}Performance Summary:")
        logger.info(f"{prefix}  Total Time: {summary['total_time']:.2f}s")
        logger.info(f"{prefix}  Avg CPU: {summary['avg_cpu_percent']:.1f}%")
        logger.info(f"{prefix}  Avg Memory: {summary['avg_memory_percent']:.1f}%")
        
        if 'avg_gpu_memory_mb' in summary:
            logger.info(f"{prefix}  Avg GPU Memory: {summary['avg_gpu_memory_mb']:.1f}MB")
        
        if 'avg_samples_per_second' in summary:
            logger.info(f"{prefix}  Avg Samples/s: {summary['avg_samples_per_second']:.1f}")
        
        if 'avg_tokens_per_second' in summary:
            logger.info(f"{prefix}  Avg Tokens/s: {summary['avg_tokens_per_second']:.1f}")
    
    def reset(self):
        """重置监控器"""
        self.metrics_history.clear()
        self.start_time = time.time()
        self.last_check = self.start_time


class MemoryMonitor:
    """
    内存监控器，专门用于跟踪内存使用情况
    """
    
    def __init__(self):
        self.memory_stats = []
        self.start_time = time.time()
    
    def record_memory_usage(self) -> Dict[str, float]:
        """
        记录当前内存使用情况
        
        Returns:
            Dict: 内存使用统计
        """
        memory = psutil.virtual_memory()
        stats = {
            'timestamp': time.time(),
            'total_memory_gb': memory.total / (1024 ** 3),
            'available_memory_gb': memory.available / (1024 ** 3),
            'used_memory_gb': memory.used / (1024 ** 3),
            'memory_percent': memory.percent
        }
        
        # 记录GPU内存（如果可用）
        if torch.cuda.is_available():
            try:
                stats['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
                stats['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
                stats['gpu_memory_cached_mb'] = torch.cuda.memory_cached() / 1024 / 1024 if hasattr(torch.cuda, 'memory_cached') else 0
            except Exception as e:
                logger.warning(f"Failed to get GPU memory stats: {e}")
        
        self.memory_stats.append(stats)
        return stats
    
    def get_memory_leak_suspicion(self) -> bool:
        """
        检查是否有内存泄漏嫌疑
        
        Returns:
            bool: 是否怀疑有内存泄漏
        """
        if len(self.memory_stats) < 10:
            return False
        
        # 检查内存使用趋势
        recent_stats = self.memory_stats[-10:]
        memory_values = [s['used_memory_gb'] for s in recent_stats]
        
        # 简单趋势检测：如果最近10次记录中内存持续增长
        if all(memory_values[i] < memory_values[i+1] for i in range(len(memory_values)-1)):
            return True
        
        return False
    
    def print_current_memory(self, prefix: str = ""):
        """打印当前内存使用情况"""
        stats = self.record_memory_usage()
        logger.info(f"{prefix}Memory Usage:")
        logger.info(f"{prefix}  Used: {stats['used_memory_gb']:.2f}GB / {stats['total_memory_gb']:.2f}GB ({stats['memory_percent']:.1f}%)")
        
        if 'gpu_memory_allocated_mb' in stats:
            logger.info(f"{prefix}  GPU Allocated: {stats['gpu_memory_allocated_mb']:.1f}MB")


def create_performance_monitor(interval: float = 1.0) -> PerformanceMonitor:
    """
    创建性能监控器
    
    Args:
        interval: 监控间隔
        
    Returns:
        PerformanceMonitor: 性能监控器实例
    """
    return PerformanceMonitor(interval)


def create_memory_monitor() -> MemoryMonitor:
    """
    创建内存监控器
    
    Returns:
        MemoryMonitor: 内存监控器实例
    """
    return MemoryMonitor()


def get_memory_usage() -> Dict[str, float]:
    """
    获取当前内存使用情况
    
    Returns:
        Dict: 内存使用统计
    """
    memory = psutil.virtual_memory()
    stats = {
        'total_memory_gb': memory.total / (1024 ** 3),
        'available_memory_gb': memory.available / (1024 ** 3),
        'used_memory_gb': memory.used / (1024 ** 3),
        'memory_percent': memory.percent
    }
    
    # 获取GPU内存（如果可用）
    if torch.cuda.is_available():
        try:
            stats['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
            stats['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
        except Exception as e:
            logger.warning(f"Failed to get GPU memory stats: {e}")
    
    return stats


def print_memory_usage(prefix: str = ""):
    """
    打印当前内存使用情况
    
    Args:
        prefix: 前缀信息
    """
    stats = get_memory_usage()
    logger.info(f"{prefix}Memory Usage:")
    logger.info(f"{prefix}  Used: {stats['used_memory_gb']:.2f}GB / {stats['total_memory_gb']:.2f}GB ({stats['memory_percent']:.1f}%)")
    
    if 'gpu_memory_allocated_mb' in stats:
        logger.info(f"{prefix}  GPU Allocated: {stats['gpu_memory_allocated_mb']:.1f}MB")