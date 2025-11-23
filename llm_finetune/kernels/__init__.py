"""
Triton内核模块 - 提供GPU加速的优化计算内核
"""

from .attention import (
    enable_flash_attention,
    optimize_multi_head_attention,
    optimize_grouped_query_attention,
    optimize_attention_memory,
    apply_attention_optimizations
)

from .mlp import (
    optimize_swiglu,
    optimize_geglu,
    optimize_gelu,
    optimize_custom_activations
)

from .memory import (
    optimize_memory_usage,
    optimize_kv_cache,
    optimize_gradient_checkpointing,
    optimize_attention_memory
)

from .rope import (
    optimize_rope_embedding,
    apply_rotary_pos_emb
)

from .quantization import (
    optimize_4bit_quantization,
    optimize_gemma_quantization,
    fast_dequantize
)

from .lora import (
    optimize_lora_computation,
    enable_fast_lora,
    optimized_lora_forward,
    apply_lora_optimizations
)

from .utils import (
    calculate_optimal_settings,
    check_triton_compatibility,
    get_gpu_capability
)

__all__ = [
    # 注意力优化
    "enable_flash_attention",
    "optimize_multi_head_attention",
    "optimize_grouped_query_attention",
    "optimize_attention_memory",
    "apply_attention_optimizations",
    
    # MLP优化
    "optimize_swiglu",
    "optimize_geglu",
    "optimize_gelu",
    "optimize_custom_activations",
    
    # 内存优化
    "optimize_memory_usage",
    "optimize_kv_cache",
    "optimize_gradient_checkpointing",
    
    # RoPE优化
    "optimize_rope_embedding",
    "apply_rotary_pos_emb",
    
    # 量化优化
    "optimize_4bit_quantization",
    "optimize_gemma_quantization",
    "fast_dequantize",
    
    # LoRA优化
    "optimize_lora_computation",
    "enable_fast_lora",
    "optimized_lora_forward",
    "apply_lora_optimizations",
    
    # 工具函数
    "calculate_optimal_settings",
    "check_triton_compatibility",
    "get_gpu_capability",
]