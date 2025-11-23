"""
模型加载器 - 智能模型分发和优化配置
"""

import torch
import warnings
from typing import Optional, Tuple, Dict, Any, Union
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

from ..config.model_config import MODEL_CONFIGS
from ..utils.logging import setup_logger

logger = setup_logger(__name__)

class FastLanguageModel:
    """
    快速语言模型加载器，提供智能优化和配置管理
    """
    
    @staticmethod
    def from_pretrained(
        model_name: str,
        max_seq_length: int = 2048,
        dtype: Optional[torch.dtype] = None,
        load_in_4bit: bool = True,
        use_flash_attention: bool = True,
        device_map: Optional[Union[str, Dict]] = "auto",
        **kwargs
    ) -> Tuple[Any, Any]:
        """
        加载预训练模型并应用优化
        
        Args:
            model_name: 模型名称或路径
            max_seq_length: 最大序列长度
            dtype: 计算数据类型
            load_in_4bit: 是否使用4-bit量化
            use_flash_attention: 是否使用Flash Attention
            device_map: 设备映射配置
            **kwargs: 其他参数
            
        Returns:
            Tuple[model, tokenizer]: 优化后的模型和分词器
        """
        logger.info(f"Loading model: {model_name}")
        
        # 自动检测模型类型
        model_type = FastLanguageModel._detect_model_type(model_name)
        logger.info(f"Detected model type: {model_type}")
        
        # 获取模型配置
        model_config = MODEL_CONFIGS.get(model_type, {})
        
        # 设置默认数据类型
        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        
        # 配置量化参数
        quantization_config = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
        
        # 加载模型
        try:
            # 准备加载参数
            load_kwargs = {
                "device_map": device_map,
                "trust_remote_code": True,
                **kwargs
            }
            
            # 当使用4-bit量化时，不传递torch_dtype
            if quantization_config is not None:
                load_kwargs["quantization_config"] = quantization_config
                # 4-bit量化时，bnb_4bit_compute_dtype已经在quantization_config中设置
            else:
                load_kwargs["torch_dtype"] = dtype
            
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
            
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # 设置分词器填充token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # 应用优化
        model = FastLanguageModel._apply_optimizations(
            model, model_type, max_seq_length, use_flash_attention
        )
        
        # 确保模型配置中包含 generation_config
        FastLanguageModel._ensure_generation_config(model)
        
        logger.info("Model loaded and optimized successfully")
        return model, tokenizer
    
    @staticmethod
    def _detect_model_type(model_name: str) -> str:
        """
        自动检测模型类型
        
        Args:
            model_name: 模型名称或路径
            
        Returns:
            str: 模型类型标识
        """
        model_name_lower = model_name.lower()
        
        if "qwen3" in model_name_lower:
            return "qwen3"
        elif "qvq" in model_name_lower:
            return "qvq"
        elif "gemma3" in model_name_lower:
            return "gemma3"
        elif "llama" in model_name_lower:
            return "llama"
        elif "mistral" in model_name_lower:
            return "mistral"
        else:
            # 默认使用llama配置
            warnings.warn(f"Unknown model type: {model_name}, using default configuration")
            return "llama"
    
    @staticmethod
    def _apply_optimizations(
        model: Any,
        model_type: str,
        max_seq_length: int,
        use_flash_attention: bool
    ) -> Any:
        """
        应用模型优化

        Args:
            model: 原始模型
            model_type: 模型类型
            max_seq_length: 最大序列长度
            use_flash_attention: 是否使用Flash Attention

        Returns:
            Any: 优化后的模型
        """
        logger.info(f"Applying optimizations for {model_type}")

        # 设置模型配置
        model.config.max_seq_length = max_seq_length

        # 启用梯度检查点
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled")

        # 应用内存优化
        try:
            from ..kernels.memory import optimize_memory_usage
            model = optimize_memory_usage(model)
            logger.info("Memory optimization applied")
        except ImportError as e:
            logger.warning(f"Memory optimization not available: {e}")

        # 配置Flash Attention
        if use_flash_attention:
            try:
                from ..kernels.attention import enable_flash_attention
                model = enable_flash_attention(model)
                logger.info("Flash attention enabled")
            except ImportError:
                logger.warning("Flash attention not available, using default attention")

        # 应用RoPE优化
        try:
            from ..kernels.rope import optimize_rope_embedding
            model = optimize_rope_embedding(model)
            logger.info("RoPE optimization applied")
        except ImportError as e:
            logger.warning(f"RoPE optimization not available: {e}")

        # 应用MLP优化
        try:
            from ..kernels.mlp import optimize_swiglu
            model = optimize_swiglu(model)
            logger.info("MLP optimization applied")
        except ImportError as e:
            logger.warning(f"MLP optimization not available: {e}")

        # 应用量化优化
        try:
            from ..kernels.quantization import optimize_4bit_quantization
            model = optimize_4bit_quantization(model)
            logger.info("Quantization optimization applied")
        except ImportError as e:
            logger.warning(f"Quantization optimization not available: {e}")

        # 应用模型特定的优化
        try:
            from ..models import get_model_adapter
            adapter = get_model_adapter(model_type)
            model = adapter.optimize(model)
            logger.info(f"Model-specific optimizations applied for {model_type}")
        except ImportError:
            logger.warning(f"No specific optimizer found for {model_type}")

        return model
    
    @staticmethod
    def get_peft_model(
        model: Any,
        r: int = 16,
        target_modules: Optional[list] = None,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        bias: str = "none"
    ) -> Any:
        """
        配置LoRA微调
        
        Args:
            model: 基础模型
            r: LoRA秩
            target_modules: 目标模块列表
            lora_alpha: LoRA alpha参数
            lora_dropout: LoRA dropout率
            bias: 偏置配置
            
        Returns:
            Any: LoRA配置的模型
        """
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            
            # 获取模型类型特定的目标模块
            model_type = FastLanguageModel._detect_model_type(model.config._name_or_path)
            model_config = MODEL_CONFIGS.get(model_type, {})
            
            if target_modules is None:
                target_modules = model_config.get("lora_targets", [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ])
            
            # 检查是否为4-bit量化模型
            is_4bit_model = FastLanguageModel._is_4bit_quantized(model)
            
            if is_4bit_model:
                logger.info("Detected 4-bit quantized model - preparing for k-bit training")
                # 为4-bit模型准备训练
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=False  # 已经在优化中启用
                )
            
            # 创建LoRA配置
            lora_config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias=bias,
                task_type="CAUSAL_LM",
            )
            
            # 应用LoRA
            model = get_peft_model(model, lora_config)
            logger.info(f"LoRA configured with r={r}, target_modules={target_modules}")
            
            return model
            
        except ImportError:
            raise ImportError(
                "PEFT library is required for LoRA configuration. "
                "Please install it with: pip install peft>=0.6.0"
            )
    
    @staticmethod
    def for_training(model: Any) -> Any:
        """切换到训练模式"""
        model.train()
        logger.info("Model switched to training mode")
        return model
    
    @staticmethod
    def for_inference(model: Any) -> Any:
        """切换到推理模式"""
        model.eval()
        logger.info("Model switched to inference mode")
        return model

    @staticmethod
    def _ensure_generation_config(model: Any) -> None:
        """
        确保模型配置中包含 generation_config
        如果不存在，则根据模型类型创建一个默认的 generation_config
        """
        if not hasattr(model.config, 'generation_config') or model.config.generation_config is None:
            from transformers import GenerationConfig
            from ..config.model_config import MODEL_CONFIGS
            
            # 尝试从模型类型获取特殊token信息
            model_type = FastLanguageModel._detect_model_type(model.config._name_or_path)
            model_config = MODEL_CONFIGS.get(model_type, {})
            
            # 获取token ID（如果可能）
            try:
                # 尝试从tokenizer获取token IDs
                # 这里我们先创建一个临时的generation config
                gen_config_dict = {
                    "bos_token_id": getattr(model.config, 'bos_token_id', 1),
                    "eos_token_id": getattr(model.config, 'eos_token_id', 2),
                    "pad_token_id": getattr(model.config, 'pad_token_id', None),
                    "max_length": 2048,
                    "min_length": 0,
                    "do_sample": True,
                    "early_stopping": False,
                    "num_beams": 1,
                    "temperature": 0.9,
                    "top_k": 50,
                    "top_p": 0.95,
                    "typical_p": 1.0,
                    "repetition_penalty": 1.0,
                    "length_penalty": 1.0,
                    "no_repeat_ngram_size": 0,
                    "encoder_no_repeat_ngram_size": 0,
                    "bad_words_ids": None,
                    "num_return_sequences": 1,
                    "output_scores": False,
                    "return_dict_in_generate": False,
                    "forced_bos_token_id": None,
                    "forced_eos_token_id": None,
                    "remove_invalid_values": False,
                    "exponential_decay_length_penalty": None,
                    "suppress_tokens": None,
                    "begin_suppress_tokens": None,
                    "num_beam_groups": 1,
                    "diversity_penalty": 0.0
                }
                
                # 创建并设置 generation_config
                model.config.generation_config = GenerationConfig(**gen_config_dict)
                logger.info("Added default generation_config to model")
            except Exception as e:
                logger.warning(f"Failed to create generation_config: {e}")
                # 如果无法创建完整的GenerationConfig，至少设置基本属性
                model.config.generation_config = type('GenerationConfig', (), {
                    'bos_token_id': getattr(model.config, 'bos_token_id', 1),
                    'eos_token_id': getattr(model.config, 'eos_token_id', 2),
                    'pad_token_id': getattr(model.config, 'pad_token_id', None),
                    'max_length': 2048,
                    'min_length': 0,
                    'do_sample': True,
                    'early_stopping': False,
                    'num_beams': 1,
                    'temperature': 0.9,
                    'top_k': 50,
                    'top_p': 0.95,
                    'typical_p': 1.0,
                    'repetition_penalty': 1.0,
                    'length_penalty': 1.0,
                    'no_repeat_ngram_size': 0,
                    'encoder_no_repeat_ngram_size': 0,
                    'bad_words_ids': None,
                    'num_return_sequences': 1,
                    'output_scores': False,
                    'return_dict_in_generate': False,
                    'forced_bos_token_id': None,
                    'forced_eos_token_id': None,
                    'remove_invalid_values': False,
                    'exponential_decay_length_penalty': None,
                    'suppress_tokens': None,
                    'begin_suppress_tokens': None,
                    'num_beam_groups': 1,
                    'diversity_penalty': 0.0
                })()
                logger.info("Added basic generation_config to model")
    
    @staticmethod
    def _is_4bit_quantized(model: Any) -> bool:
        """
        检查模型是否使用4-bit量化
        
        Args:
            model: 模型实例
            
        Returns:
            bool: 是否为4-bit量化模型
        """
        # 检查是否有量化配置
        if hasattr(model.config, 'quantization_config'):
            quant_config = model.config.quantization_config
            if isinstance(quant_config, dict):
                if quant_config.get('load_in_4bit', False):
                    return True
            elif hasattr(quant_config, 'load_in_4bit'):
                if quant_config.load_in_4bit:
                    return True
        
        # 检查参数是否为4-bit量化类型
        try:
            import bitsandbytes as bnb
            for param in model.parameters():
                if isinstance(param, bnb.nn.Params4bit):
                    return True
        except ImportError:
            pass
        
        # 检查是否有量化状态
        for param in model.parameters():
            if hasattr(param, 'quant_state'):
                return True
        
        return False