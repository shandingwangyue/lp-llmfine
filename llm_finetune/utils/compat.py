"""
兼容性处理模块 - 提供硬件和软件兼容性检查功能
"""

import torch
import sys
import platform
from typing import Dict, Any, Tuple
import warnings

from .logging import get_logger

logger = get_logger(__name__)


def check_cuda_compatibility() -> Tuple[bool, str]:
    """
    检查CUDA兼容性
    
    Returns:
        Tuple[bool, str]: (是否兼容, 详细信息)
    """
    if not torch.cuda.is_available():
        return False, "CUDA is not available"
    
    try:
        # 检查CUDA版本
        cuda_version = torch.version.cuda
        if not cuda_version:
            return False, "CUDA version not detected"
        
        # 检查计算能力
        capability = torch.cuda.get_device_capability()
        if capability[0] < 7:  # 需要Compute Capability 7.0+
            return False, f"GPU compute capability {capability[0]}.{capability[1]} is too low (requires 7.0+)"
        
        # 检查驱动版本
        driver_version = torch.cuda.get_driver_version()
        
        return True, f"CUDA {cuda_version}, Compute Capability {capability[0]}.{capability[1]}, Driver {driver_version}"
        
    except Exception as e:
        return False, f"CUDA compatibility check failed: {e}"


def check_triton_compatibility() -> Tuple[bool, str]:
    """
    检查Triton兼容性
    
    Returns:
        Tuple[bool, str]: (是否兼容, 详细信息)
    """
    try:
        import triton
        
        # 检查Triton版本
        triton_version = triton.__version__
        
        # 检查平台兼容性
        system = platform.system().lower()
        if system != 'linux':
            return True, f"Triton {triton_version} on {system} (some features may be limited)"
        
        # 检查CUDA可用性（Triton需要CUDA）
        cuda_available, cuda_msg = check_cuda_compatibility()
        if not cuda_available:
            return False, f"Triton requires CUDA: {cuda_msg}"
        
        return True, f"Triton {triton_version} with CUDA support"
        
    except ImportError:
        return False, "Triton is not installed"
    except Exception as e:
        return False, f"Triton compatibility check failed: {e}"


def check_python_compatibility() -> Tuple[bool, str]:
    """
    检查Python兼容性
    
    Returns:
        Tuple[bool, str]: (是否兼容, 详细信息)
    """
    python_version = sys.version_info
    required_version = (3, 8, 0)
    
    if python_version < required_version:
        return False, f"Python {python_version[0]}.{python_version[1]}.{python_version[2]} is too old (requires 3.8+)"
    
    return True, f"Python {python_version[0]}.{python_version[1]}.{python_version[2]}"


def check_os_compatibility() -> Tuple[bool, str]:
    """
    检查操作系统兼容性
    
    Returns:
        Tuple[bool, str]: (是否兼容, 详细信息)
    """
    system = platform.system().lower()
    release = platform.release()
    
    # 所有主要操作系统都支持，但某些功能可能受限
    supported_systems = ['linux', 'windows', 'darwin']
    
    if system not in supported_systems:
        return False, f"Unsupported operating system: {system}"
    
    warnings = []
    if system == 'windows':
        warnings.append("Windows support: Some Triton features may be limited")
    elif system == 'darwin':
        warnings.append("macOS support: GPU acceleration requires Metal backend")
    
    message = f"{system.capitalize()} {release}"
    if warnings:
        message += f" ({'; '.join(warnings)})"
    
    return True, message


def check_hardware_compatibility() -> Dict[str, Any]:
    """
    检查硬件兼容性
    
    Returns:
        Dict: 硬件兼容性报告
    """
    report = {}
    
    # Python兼容性
    python_ok, python_msg = check_python_compatibility()
    report['python'] = {'compatible': python_ok, 'message': python_msg}
    
    # 操作系统兼容性
    os_ok, os_msg = check_os_compatibility()
    report['os'] = {'compatible': os_ok, 'message': os_msg}
    
    # CUDA兼容性
    cuda_ok, cuda_msg = check_cuda_compatibility()
    report['cuda'] = {'compatible': cuda_ok, 'message': cuda_msg}
    
    # Triton兼容性
    triton_ok, triton_msg = check_triton_compatibility()
    report['triton'] = {'compatible': triton_ok, 'message': triton_msg}
    
    # 总体兼容性
    all_compatible = all([
        python_ok,
        os_ok,
        # CUDA和Triton不是严格必需的（可以在CPU模式下运行）
        True
    ])
    
    report['overall'] = {
        'compatible': all_compatible,
        'message': "System is compatible" if all_compatible else "System has compatibility issues"
    }
    
    return report


def print_compatibility_report():
    """打印兼容性报告"""
    report = check_hardware_compatibility()
    
    logger.info("Compatibility Report:")
    logger.info("=" * 50)
    
    for component, info in report.items():
        status = "✅" if info['compatible'] else "❌"
        logger.info(f"{status} {component.upper():<10} {info['message']}")
    
    # 提供建议
    if not report['overall']['compatible']:
        logger.info("\n💡 Recommendations:")
        if not report['python']['compatible']:
            logger.info("  - Upgrade to Python 3.8 or newer")
        if not report['cuda']['compatible'] and report['cuda']['message'] != "CUDA is not available":
            logger.info("  - Check NVIDIA driver and CUDA installation")
        if not report['triton']['compatible']:
            logger.info("  - Install Triton: pip install triton")


def get_recommended_settings() -> Dict[str, Any]:
    """
    获取推荐的设置基于硬件能力
    
    Returns:
        Dict: 推荐设置
    """
    settings = {
        'use_triton': False,
        'use_4bit_quantization': True,
        'use_flash_attention': False,
        'max_batch_size': 1,
        'max_sequence_length': 1024,
        'device': 'cpu'
    }
    
    # 检查CUDA可用性
    cuda_available, _ = check_cuda_compatibility()
    if cuda_available:
        settings['device'] = 'cuda'
        settings['use_flash_attention'] = True
        
        # 根据GPU内存调整设置
        try:
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
            if total_memory >= 16:
                settings['max_batch_size'] = 8
                settings['max_sequence_length'] = 4096
            elif total_memory >= 8:
                settings['max_batch_size'] = 4
                settings['max_sequence_length'] = 2048
            elif total_memory >= 4:
                settings['max_batch_size'] = 2
                settings['max_sequence_length'] = 1024
        except:
            pass
    
    # 检查Triton可用性
    triton_available, _ = check_triton_compatibility()
    if triton_available:
        settings['use_triton'] = True
    
    return settings


def ensure_compatibility():
    """
    确保系统兼容性，如果不兼容则抛出异常
    """
    report = check_hardware_compatibility()
    
    if not report['python']['compatible']:
        raise RuntimeError(f"Python compatibility issue: {report['python']['message']}")
    
    if not report['os']['compatible']:
        raise RuntimeError(f"OS compatibility issue: {report['os']['message']}")
    
    # 记录警告但不阻止运行
    if not report['cuda']['compatible'] and report['cuda']['message'] != "CUDA is not available":
        logger.warning(f"CUDA compatibility warning: {report['cuda']['message']}")
    
    if not report['triton']['compatible']:
        logger.warning(f"Triton compatibility warning: {report['triton']['message']}")


def check_compatibility() -> Dict[str, Any]:
    """
    检查系统兼容性（兼容性检查的别名函数）
    
    Returns:
        Dict: 兼容性报告
    """
    return check_hardware_compatibility()