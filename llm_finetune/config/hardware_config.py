"""
硬件配置文件 - 定义硬件相关的配置参数
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any
import torch


@dataclass
class HardwareConfig:
    """
    硬件配置类
    """
    device: str = "auto"  # auto, cuda, cpu, cuda:0, etc.
    dtype: str = "auto"   # auto, float32, float16, bfloat16
    use_cuda_graph: bool = True
    memory_limit: Optional[float] = None  # GB
    enable_tensor_cores: bool = True
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False
    max_threads: Optional[int] = None


def auto_detect_hardware() -> HardwareConfig:
    """
    自动检测硬件配置
    
    Returns:
        HardwareConfig: 自动检测的硬件配置
    """
    config = HardwareConfig()
    
    # 自动检测设备
    if torch.cuda.is_available():
        config.device = "cuda"
        # 自动选择最佳数据类型
        if torch.cuda.is_bf16_supported():
            config.dtype = "bfloat16"
        else:
            config.dtype = "float16"
    else:
        config.device = "cpu"
        config.dtype = "float32"
    
    # 设置内存限制（如果可用）
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
        config.memory_limit = total_memory * 0.8  # 使用80%的显存
    
    return config


def get_optimal_batch_size(model_size_gb: float, 
                          seq_length: int = 2048,
                          config: Optional[HardwareConfig] = None) -> int:
    """
    计算最优批处理大小
    
    Args:
        model_size_gb: 模型大小（GB）
        seq_length: 序列长度
        config: 硬件配置
        
    Returns:
        int: 推荐的批处理大小
    """
    if config is None:
        config = auto_detect_hardware()
    
    if config.device == "cpu":
        # CPU内存优化
        import psutil
        available_memory = psutil.virtual_memory().available / (1024 ** 3)  # GB
        memory_per_sample = model_size_gb * (1 + seq_length / 2048)  # 估算每个样本的内存
        
        batch_size = int(available_memory * 0.7 / memory_per_sample)  # 使用70%的内存
        return max(1, min(batch_size, 32))  # 限制最大批处理大小
        
    else:
        # GPU内存优化
        if config.memory_limit:
            available_memory = config.memory_limit
        else:
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
            available_memory = total_memory * 0.8  # 使用80%的显存
        
        # 估算每个样本的内存使用
        memory_per_sample = model_size_gb * (1 + seq_length / 2048)
        
        batch_size = int(available_memory / memory_per_sample)
        return max(1, min(batch_size, 128))  # 限制最大批处理大小


def optimize_for_hardware(config: HardwareConfig):
    """
    根据硬件配置优化环境
    
    Args:
        config: 硬件配置
    """
    # 设置设备
    if config.device != "auto":
        torch.set_default_device(config.device)
    
    # 设置数据类型
    if config.dtype != "auto":
        if config.dtype == "float32":
            torch.set_default_dtype(torch.float32)
        elif config.dtype == "float16":
            torch.set_default_dtype(torch.float16)
        elif config.dtype == "bfloat16":
            torch.set_default_dtype(torch.bfloat16)
    
    # 设置CUDA配置
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = config.cudnn_benchmark
        torch.backends.cudnn.deterministic = config.cudnn_deterministic
        
        # 启用Tensor Cores（如果可用）
        if config.enable_tensor_cores:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    
    # 设置线程数
    if config.max_threads:
        torch.set_num_threads(config.max_threads)
        if torch.cuda.is_available():
            torch.cuda.set_device(torch.device(config.device))


def get_hardware_info() -> Dict[str, Any]:
    """
    获取硬件信息
    
    Returns:
        Dict: 硬件信息字典
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_devices': [],
        'cpu_info': {},
        'memory_info': {}
    }
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info['cuda_devices'].append({
                'name': props.name,
                'compute_capability': f"{props.major}.{props.minor}",
                'total_memory_gb': props.total_memory / (1024 ** 3),
                'multi_processor_count': props.multi_processor_count
            })
    
    # CPU信息
    import psutil
    info['cpu_info'] = {
        'physical_cores': psutil.cpu_count(logical=False),
        'logical_cores': psutil.cpu_count(logical=True),
        'max_frequency': psutil.cpu_freq().max if psutil.cpu_freq() else None
    }
    
    # 内存信息
    vm = psutil.virtual_memory()
    info['memory_info'] = {
        'total_gb': vm.total / (1024 ** 3),
        'available_gb': vm.available / (1024 ** 3),
        'used_gb': vm.used / (1024 ** 3)
    }
    
    return info


def check_hardware_compatibility(min_compute_capability: float = 7.0) -> bool:
    """
    检查硬件兼容性
    
    Args:
        min_compute_capability: 最小计算能力要求
        
    Returns:
        bool: 是否兼容
    """
    if not torch.cuda.is_available():
        return True  # CPU模式总是兼容
    
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        compute_capability = props.major + props.minor / 10.0
        if compute_capability >= min_compute_capability:
            return True
    
    return False