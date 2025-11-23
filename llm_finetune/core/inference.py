"""
推理服务 - 提供高效的模型推理功能
"""

import torch
from typing import Any, Optional, Dict, List, Union
import time
from tqdm import tqdm

from ..utils.logging import get_logger
from ..kernels.memory import optimize_for_inference, get_memory_usage

logger = get_logger(__name__)


class FastInference:
    """
    快速推理服务，提供内存高效的推理功能
    """
    
    def __init__(self, 
                 model: Any,
                 tokenizer: Any,
                 device: Optional[torch.device] = None,
                 max_length: int = 2048):
        """
        初始化推理服务
        
        Args:
            model: 推理模型
            tokenizer: 分词器
            device: 推理设备
            max_length: 最大生成长度
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_length = max_length
        
        # 优化推理配置
        self.model = optimize_for_inference(self.model)
        self.model.to(self.device)
        self.model.eval()
        
        # 推理配置
        self.generation_config = {
            'max_length': max_length,
            'do_sample': True,
            'temperature': 0.7,
            'top_p': 0.9,
            'top_k': 50,
            'repetition_penalty': 1.1,
            'pad_token_id': tokenizer.pad_token_id or tokenizer.eos_token_id
        }
        
        logger.info(f"Inference service initialized on device: {self.device}")
        logger.info(f"Max generation length: {max_length}")
    
    def generate(self, 
                prompt: Union[str, List[str]],
                **generation_kwargs) -> Union[str, List[str]]:
        """
        生成文本
        
        Args:
            prompt: 输入提示
            **generation_kwargs: 生成参数
            
        Returns:
            Union[str, List[str]]: 生成的文本
        """
        # 合并生成配置
        config = {**self.generation_config, **generation_kwargs}
        
        # 编码输入
        if isinstance(prompt, str):
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            is_batch = False
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True).to(self.device)
            is_batch = True
        
        # 生成文本
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **config
            )
        
        # 解码输出
        generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # 移除输入部分（只返回生成的部分）
        if is_batch:
            results = []
            for i, text in enumerate(generated_texts):
                if isinstance(prompt, list) and i < len(prompt):
                    input_text = prompt[i]
                    if text.startswith(input_text):
                        results.append(text[len(input_text):].strip())
                    else:
                        results.append(text.strip())
                else:
                    results.append(text.strip())
            return results
        else:
            if generated_texts and generated_texts[0].startswith(prompt):
                return generated_texts[0][len(prompt):].strip()
            return generated_texts[0].strip() if generated_texts else ""
    
    def batch_generate(self, 
                      prompts: List[str],
                      batch_size: int = 4,
                      **generation_kwargs) -> List[str]:
        """
        批量生成文本
        
        Args:
            prompts: 输入提示列表
            batch_size: 批处理大小
            **generation_kwargs: 生成参数
            
        Returns:
            List[str]: 生成的文本列表
        """
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
            batch_prompts = prompts[i:i + batch_size]
            batch_results = self.generate(batch_prompts, **generation_kwargs)
            results.extend(batch_results)
            
            # 清理缓存
            if (i // batch_size) % 10 == 0:
                torch.cuda.empty_cache()
        
        return results
    
    def get_embeddings(self, 
                      texts: Union[str, List[str]],
                      batch_size: int = 16) -> torch.Tensor:
        """
        获取文本嵌入
        
        Args:
            texts: 输入文本
            batch_size: 批处理大小
            
        Returns:
            torch.Tensor: 文本嵌入
        """
        if isinstance(texts, str):
            texts = [texts]
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # 编码输入
            inputs = self.tokenizer(
                batch_texts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            # 获取嵌入
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
                # 使用最后一层隐藏状态的均值作为嵌入
                embeddings = outputs.hidden_states[-1].mean(dim=1)
                all_embeddings.append(embeddings.cpu())
            
            # 清理缓存
            if (i // batch_size) % 10 == 0:
                torch.cuda.empty_cache()
        
        return torch.cat(all_embeddings, dim=0)
    
    def calculate_perplexity(self, 
                           texts: Union[str, List[str]],
                           batch_size: int = 8) -> float:
        """
        计算文本的困惑度
        
        Args:
            texts: 输入文本
            batch_size: 批处理大小
            
        Returns:
            float: 平均困惑度
        """
        if isinstance(texts, str):
            texts = [texts]
        
        total_loss = 0
        total_tokens = 0
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # 编码输入
            inputs = self.tokenizer(
                batch_texts, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            # 计算损失
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                batch_loss = outputs.loss.item()
                batch_tokens = inputs['input_ids'].numel()
                
                total_loss += batch_loss * batch_tokens
                total_tokens += batch_tokens
            
            # 清理缓存
            if (i // batch_size) % 10 == 0:
                torch.cuda.empty_cache()
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def benchmark(self, 
                 prompt: str = "The future of AI is",
                 num_runs: int = 10,
                 **generation_kwargs) -> Dict[str, float]:
        """
        性能基准测试
        
        Args:
            prompt: 测试提示
            num_runs: 运行次数
            **generation_kwargs: 生成参数
            
        Returns:
            Dict: 性能指标
        """
        config = {**self.generation_config, **generation_kwargs}
        
        # 预热
        self.generate(prompt, **config)
        
        # 基准测试
        times = []
        tokens_generated = []
        
        for _ in tqdm(range(num_runs), desc="Benchmarking"):
            start_time = time.time()
            
            result = self.generate(prompt, **config)
            
            end_time = time.time()
            times.append(end_time - start_time)
            
            # 计算生成的token数量
            if result:
                tokens = len(self.tokenizer.encode(result))
                tokens_generated.append(tokens)
        
        # 计算指标
        avg_time = sum(times) / len(times)
        avg_tokens = sum(tokens_generated) / len(tokens_generated) if tokens_generated else 0
        tokens_per_second = avg_tokens / avg_time if avg_time > 0 else 0
        
        metrics = {
            'average_time': avg_time,
            'average_tokens': avg_tokens,
            'tokens_per_second': tokens_per_second,
            'memory_usage': get_memory_usage(),
            'throughput': 1 / avg_time if avg_time > 0 else 0  # 请求/秒
        }
        
        logger.info(f"Benchmark results: {tokens_per_second:.1f} tokens/s, "
                   f"{metrics['throughput']:.1f} requests/s")
        
        return metrics
    
    def update_generation_config(self, **kwargs):
        """
        更新生成配置
        
        Args:
            **kwargs: 生成参数
        """
        self.generation_config.update(kwargs)
        logger.info(f"Generation config updated: {self.generation_config}")
    
    def get_config(self) -> Dict:
        """
        获取当前配置
        
        Returns:
            Dict: 当前配置
        """
        return {
            'device': str(self.device),
            'max_length': self.max_length,
            'generation_config': self.generation_config,
            'memory_usage': get_memory_usage()
        }


def create_inference_service(model: Any, 
                           tokenizer: Any,
                           max_length: int = 2048) -> FastInference:
    """
    创建推理服务
    
    Args:
        model: 模型
        tokenizer: 分词器
        max_length: 最大生成长度
        
    Returns:
        FastInference: 推理服务实例
    """
    return FastInference(model, tokenizer, max_length=max_length)


def check_inference_compatibility() -> bool:
    """
    检查推理兼容性
    
    Returns:
        bool: 是否兼容推理
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available, inference performance may be limited")
        return True  # 仍然可以推理，只是性能受限
    
    # 检查计算能力
    capability = torch.cuda.get_device_capability()
    if capability[0] < 7:  # 需要Compute Capability 7.0+
        logger.warning(f"GPU compute capability {capability[0]}.{capability[1]} "
                      "may limit inference performance")
    
    return True


def optimize_model_for_inference(model: Any, 
                               quantization: bool = True,
                               use_cache: bool = True) -> Any:
    """
    优化模型用于推理
    
    Args:
        model: 原始模型
        quantization: 是否使用量化
        use_cache: 是否使用KV缓存
        
    Returns:
        Any: 优化后的模型
    """
    # 切换到评估模式
    model.eval()
    
    # 禁用梯度计算
    for param in model.parameters():
        param.requires_grad = False
    
    # 应用量化（如果可用且启用）
    if quantization:
        try:
            from ..kernels.quantization import optimize_4bit_quantization
            model = optimize_4bit_quantization(model)
            logger.info("4-bit quantization applied for inference")
        except ImportError:
            logger.warning("Quantization not available")
    
    # 配置推理优化
    if hasattr(model.config, 'use_cache'):
        model.config.use_cache = use_cache
    
    # 清理缓存
    torch.cuda.empty_cache()
    
    return model