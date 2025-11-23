"""
工具函数 - 提供Triton内核的辅助功能和工具
"""

import triton
import triton.language as tl
import torch
from typing import Tuple, Optional
import math
from packaging import version

from ..utils.logging import get_logger

logger = get_logger(__name__)


# Triton版本兼容性处理
if version.Version(triton.__version__) >= version.Version("3.0.0"):
    from triton.language.extra import libdevice
    triton_tanh = libdevice.tanh
    triton_cast = tl.cast
else:
    triton_tanh = tl.math.tanh
    triton_cast = tl.cast


def calculate_optimal_settings(n: int) -> Tuple[int, int]:
    """
    计算最优的Triton设置
    
    Args:
        n: 元素数量
        
    Returns:
        Tuple: (BLOCK_SIZE, num_warps)
    """
    # 计算最接近的2的幂次方
    BLOCK_SIZE = next_power_of_2(n)
    num_warps = 4
    
    # 根据块大小调整warp数量
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    
    return BLOCK_SIZE, num_warps


def next_power_of_2(n: int) -> int:
    """
    计算大于等于n的最小的2的幂次方
    
    Args:
        n: 输入数值
        
    Returns:
        int: 2的幂次方
    """
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n += 1
    return n


def check_triton_compatibility() -> bool:
    """
    检查Triton兼容性
    
    Returns:
        bool: 是否兼容
    """
    try:
        # 检查Triton是否可用
        import triton
        # 检查CUDA是否可用
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, Triton optimizations disabled")
            return False
        
        # 检查计算能力
        capability = torch.cuda.get_device_capability()
        if capability[0] < 7:  # 需要Compute Capability 7.0+
            logger.warning(f"GPU compute capability {capability[0]}.{capability[1]} "
                          "is too low for Triton optimizations")
            return False
        
        return True
        
    except ImportError:
        logger.warning("Triton not available, using fallback implementations")
        return False


def get_gpu_capability() -> Optional[Tuple[int, int]]:
    """
    获取GPU计算能力
    
    Returns:
        Optional[Tuple]: (major, minor)版本号
    """
    if torch.cuda.is_available():
        return torch.cuda.get_device_capability()
    return None


def is_ampere_or_newer() -> bool:
    """
    检查是否是Ampere架构或更新
    
    Returns:
        bool: 是否是Ampere+
    """
    capability = get_gpu_capability()
    if capability:
        # Ampere是8.0, Ada Lovelace是8.9, Hopper是9.0
        return capability[0] >= 8
    return False


def supports_bf16() -> bool:
    """
    检查是否支持bfloat16
    
    Returns:
        bool: 是否支持bfloat16
    """
    if not torch.cuda.is_available():
        return False
    
    capability = get_gpu_capability()
    if capability:
        # Ampere架构（8.0+）支持bfloat16
        return capability[0] >= 8
    return False


def get_optimal_dtype() -> torch.dtype:
    """
    获取最优的计算数据类型
    
    Returns:
        torch.dtype: 最优数据类型
    """
    if supports_bf16():
        return torch.bfloat16
    elif torch.cuda.is_available():
        return torch.float16
    else:
        return torch.float32


def calculate_matmul_settings(m: int, n: int, k: int) -> dict:
    """
    计算矩阵乘法的最优设置
    
    Args:
        m: 矩阵A的行数
        n: 矩阵B的列数
        k: 矩阵A的列数/矩阵B的行数
        
    Returns:
        dict: 优化设置
    """
    settings = {
        'BLOCK_SIZE_M': 64,
        'BLOCK_SIZE_N': 64,
        'BLOCK_SIZE_K': 32,
        'num_warps': 4,
        'num_stages': 3,
    }
    
    # 根据矩阵大小调整设置
    if m >= 4096 or n >= 4096:
        settings['BLOCK_SIZE_M'] = 128
        settings['BLOCK_SIZE_N'] = 128
        settings['num_warps'] = 8
    elif m >= 2048 or n >= 2048:
        settings['BLOCK_SIZE_M'] = 96
        settings['BLOCK_SIZE_N'] = 96
        settings['num_warps'] = 6
    
    if k >= 4096:
        settings['BLOCK_SIZE_K'] = 64
    elif k >= 2048:
        settings['BLOCK_SIZE_K'] = 48
    
    return settings


def get_triton_version() -> str:
    """
    获取Triton版本
    
    Returns:
        str: Triton版本号
    """
    try:
        return triton.__version__
    except AttributeError:
        return "unknown"


def check_cuda_version() -> Tuple[int, int]:
    """
    检查CUDA版本
    
    Returns:
        Tuple: (major, minor)版本号
    """
    if not torch.cuda.is_available():
        return (0, 0)
    
    cuda_version = torch.version.cuda
    if cuda_version:
        parts = cuda_version.split('.')
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]))
    
    return (0, 0)


def is_cuda_version_supported(min_major: int = 11, min_minor: int = 7) -> bool:
    """
    检查CUDA版本是否支持
    
    Args:
        min_major: 最小主版本
        min_minor: 最小次版本
        
    Returns:
        bool: 是否支持
    """
    major, minor = check_cuda_version()
    if major == 0:
        return False
    
    return (major > min_major) or (major == min_major and minor >= min_minor)


def get_available_memory() -> float:
    """
    获取可用GPU内存（GB）
    
    Returns:
        float: 可用内存（GB）
    """
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        
        available = total_memory - allocated - (reserved - allocated)
        return available / (1024 ** 3)  # 转换为GB
    
    return 0.0


def estimate_model_memory(params: int, dtype: torch.dtype, seq_len: int = 2048, 
                         batch_size: int = 1) -> float:
    """
    估算模型内存使用
    
    Args:
        params: 参数量
        dtype: 数据类型
        seq_len: 序列长度
        batch_size: 批处理大小
        
    Returns:
        float: 预估内存使用（GB）
    """
    # 参数内存
    if dtype == torch.float32:
        param_memory = params * 4
    elif dtype == torch.float16 or dtype == torch.bfloat16:
        param_memory = params * 2
    elif dtype == torch.int8:
        param_memory = params * 1
    else:
        param_memory = params * 4  # 默认按float32估算
    
    # 梯度内存（训练时）
    grad_memory = param_memory
    
    # 优化器状态内存（Adam优化器）
    optimizer_memory = 2 * param_memory  # 一阶矩和二阶矩
    
    # 激活内存（粗略估算）
    activation_memory = params * seq_len * batch_size * 2 / 1000  # 简化估算
    
    total_memory = param_memory + grad_memory + optimizer_memory + activation_memory
    return total_memory / (1024 ** 3)  # 转换为GB


def get_performance_metrics() -> dict:
    """
    获取性能指标
    
    Returns:
        dict: 性能指标
    """
    metrics = {
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': None,
        'compute_capability': None,
        'total_memory_gb': 0,
        'available_memory_gb': 0,
        'triton_version': get_triton_version(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
    }
    
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        metrics.update({
            'gpu_name': props.name,
            'compute_capability': f"{props.major}.{props.minor}",
            'total_memory_gb': props.total_memory / (1024 ** 3),
            'available_memory_gb': get_available_memory(),
        })
    
    return metrics


def print_performance_metrics():
    """打印性能指标"""
    metrics = get_performance_metrics()
    
    logger.info("Performance Metrics:")
    logger.info(f"  CUDA Available: {metrics['cuda_available']}")
    
    if metrics['cuda_available']:
        logger.info(f"  GPU: {metrics['gpu_name']}")
        logger.info(f"  Compute Capability: {metrics['compute_capability']}")
        logger.info(f"  Total Memory: {metrics['total_memory_gb']:.2f} GB")
        logger.info(f"  Available Memory: {metrics['available_memory_gb']:.2f} GB")
        logger.info(f"  CUDA Version: {metrics['cuda_version']}")
    
    logger.info(f"  Triton Version: {metrics['triton_version']}")


def optimize_for_current_hardware() -> dict:
    """
    根据当前硬件优化配置
    
    Returns:
        dict: 优化配置
    """
    config = {
        'use_triton': check_triton_compatibility(),
        'use_bf16': supports_bf16(),
        'use_4bit_quantization': True,
        'max_batch_size': 1,
        'max_sequence_length': 2048,
    }
    
    # 根据可用内存调整配置
    available_memory = get_available_memory()
    
    if available_memory >= 16:  # 16GB+ 内存
        config['max_batch_size'] = 8
        config['max_sequence_length'] = 4096
    elif available_memory >= 8:  # 8GB+ 内存
        config['max_batch_size'] = 4
        config['max_sequence_length'] = 2048
    elif available_memory >= 4:  # 4GB+ 内存
        config['max_batch_size'] = 2
        config['max_sequence_length'] = 1024
    else:  # 内存紧张
        config['max_batch_size'] = 1
        config['max_sequence_length'] = 512
        config['use_4bit_quantization'] = True
    
    return config