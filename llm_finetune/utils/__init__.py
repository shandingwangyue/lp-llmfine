"""
LLM Finetune Utilities Package
Enhanced saving utilities with Unsloth-style LoRA merging capabilities
"""

from typing import Dict, Any, Union, List

# Import common utilities first
from .logging import get_logger, setup_logger
from .monitor import get_memory_usage, print_memory_usage
from .compat import check_compatibility

# Import enhanced utilities
try:
    from .enhanced_safetensors import (
        EnhancedSafetensorsExporter,
        save_enhanced_safetensors,
        save_lora_adapters,
        save_merged_16bit,
        save_merged_4bit,
        save_model_and_tokenizer,
        load_enhanced_safetensors,
        LoRAMerger,
        MemoryManager
    )
    ENHANCED_SAFETENSORS_AVAILABLE = True
except ImportError as e:
    ENHANCED_SAFETENSORS_AVAILABLE = False
    logger = get_logger(__name__)
    logger.warning(f"Enhanced safetensors not available: {e}")

try:
    from .enhanced_gguf import (
        EnhancedGGUFExporter,
        export_to_enhanced_gguf,
        batch_export_gguf,
        get_supported_quantizations,
        validate_quantization_method,
        detect_llama_cpp,
        LlamaCppIntegrator,
        QuantizationManager
    )
    ENHANCED_GGUF_AVAILABLE = True
except ImportError as e:
    ENHANCED_GGUF_AVAILABLE = False
    logger = get_logger(__name__)
    logger.warning(f"Enhanced GGUF not available: {e}")

# Original utilities (for backward compatibility)
from .safetensors_utils import (
    SafetensorsExporter,
    save_as_safetensors,
    load_from_safetensors
)

from .gguf_utils import (
    GGUFExporter,
    export_to_gguf,
    load_from_gguf,
    get_gguf_info
)

# Enhanced functionality availability
def enhanced_saving_available() -> bool:
    """Check if enhanced saving utilities are available"""
    return ENHANCED_SAFETENSORS_AVAILABLE and ENHANCED_GGUF_AVAILABLE

def get_enhanced_capabilities() -> Dict[str, bool]:
    """Get availability status of enhanced capabilities"""
    return {
        'enhanced_safetensors': ENHANCED_SAFETENSORS_AVAILABLE,
        'enhanced_gguf': ENHANCED_GGUF_AVAILABLE,
        'lora_merging': ENHANCED_SAFETENSORS_AVAILABLE,
        'batch_conversion': ENHANCED_GGUF_AVAILABLE,
        'memory_optimization': ENHANCED_SAFETENSORS_AVAILABLE
    }

# Enhanced convenience functions
def export_model_enhanced(model: Any, output_path: str, 
                         format_type: str = "safetensors",
                         mode: str = "merged_16bit",
                         **kwargs) -> Union[str, List[str]]:
    """
    Enhanced model export with unified interface
    
    Args:
        model: Model to export
        output_path: Output path
        format_type: Export format ('safetensors' or 'gguf')
        mode: LoRA mode ('lora', 'merged_16bit', 'merged_4bit')
        **kwargs: Additional arguments
        
    Returns:
        Export result (file path or list of paths)
    """
    if not enhanced_saving_available():
        raise ImportError("Enhanced saving utilities not available")
    
    if format_type == "safetensors":
        return save_enhanced_safetensors(model, output_path, mode=mode, **kwargs)
    elif format_type == "gguf":
        # For GGUF, we need tokenizer - try to extract from kwargs
        tokenizer = kwargs.get('tokenizer')
        if tokenizer is None:
            raise ValueError("Tokenizer required for GGUF export")
        
        quantization = kwargs.get('quantization', 'q4_0')
        return export_to_enhanced_gguf(model, tokenizer, output_path, 
                                     quantization=quantization, mode=mode, **kwargs)
    else:
        raise ValueError(f"Unsupported format: {format_type}")


# Backward compatibility layer
def upgrade_to_enhanced() -> Dict[str, Any]:
    """
    Provide upgrade guidance from basic to enhanced utilities
    
    Returns:
        Dictionary with upgrade information and recommendations
    """
    capabilities = get_enhanced_capabilities()
    
    upgrade_info = {
        'enhanced_available': enhanced_saving_available(),
        'capabilities': capabilities,
        'recommendations': [],
        'migration_examples': []
    }
    
    if enhanced_saving_available():
        upgrade_info['recommendations'].extend([
            "Use save_enhanced_safetensors() instead of save_as_safetensors()",
            "Use export_to_enhanced_gguf() instead of export_to_gguf()",
            "Consider batch_export_gguf() for multiple quantization levels",
            "Use memory-optimized modes for large models"
        ])
        
        upgrade_info['migration_examples'].extend([
            {
                'old': 'save_as_safetensors(model, "model.safetensors")',
                'new': 'save_enhanced_safetensors(model, "model.safetensors", mode="merged_16bit")'
            },
            {
                'old': 'export_to_gguf(model, tokenizer, "model.gguf")',
                'new': 'export_to_enhanced_gguf(model, tokenizer, "model.gguf", quantization="q4_0")'
            }
        ])
    else:
        upgrade_info['recommendations'].append(
            "Enhanced utilities not available. Check dependencies and installation."
        )
    
    return upgrade_info


# Export all symbols for public API
__all__ = [
    # Enhanced utilities
    'EnhancedSafetensorsExporter',
    'save_enhanced_safetensors',
    'save_lora_adapters',
    'save_merged_16bit',
    'save_merged_4bit',
    'save_model_and_tokenizer',
    'load_enhanced_safetensors',
    'LoRAMerger',
    'MemoryManager',
    
    'EnhancedGGUFExporter',
    'export_to_enhanced_gguf',
    'batch_export_gguf',
    'get_supported_quantizations',
    'validate_quantization_method',
    'detect_llama_cpp',
    'LlamaCppIntegrator',
    'QuantizationManager',
    
    # Original utilities
    'SafetensorsExporter',
    'save_as_safetensors',
    'load_from_safetensors',
    'GGUFExporter',
    'export_to_gguf',
    'load_from_gguf',
    'get_gguf_info',
    
    # Common utilities
    'get_logger',
    'setup_logger',
    'get_memory_usage',
    'print_memory_usage',
    'check_compatibility',
    
    # Enhanced functionality
    'enhanced_saving_available',
    'get_enhanced_capabilities',
    'export_model_enhanced',
    'upgrade_to_enhanced'
]