"""
HuggingFace数据集集成模块 - 提供高效的HF数据集加载和处理功能
"""

import torch
from typing import Any, Dict, List, Optional, Union, Iterator
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer
from datasets import Dataset as HFDataset, load_dataset, IterableDataset
import warnings
import logging

from ..utils.logging import get_logger

logger = get_logger(__name__)


class HFDatasetAdapter(Dataset):
    """
    HuggingFace数据集适配器，支持多种HF数据集格式
    """
    
    def __init__(self, 
                 hf_dataset: Union[HFDataset, IterableDataset],
                 tokenizer: PreTrainedTokenizer,
                 text_column: str = "text",
                 max_length: int = 2048,
                 truncation: bool = True,
                 padding: bool = True,
                 formatting_func: Optional[callable] = None):
        """
        初始化HF数据集适配器
        
        Args:
            hf_dataset: HuggingFace数据集实例
            tokenizer: 分词器
            text_column: 文本列名
            max_length: 最大序列长度
            truncation: 是否截断
            padding: 是否填充
            formatting_func: 自定义格式化函数
        """
        self.hf_dataset = hf_dataset
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.max_length = max_length
        self.truncation = truncation
        self.padding = padding
        self.formatting_func = formatting_func
        
        # 检查数据集格式
        self._validate_dataset()
        
        logger.info(f"HFDatasetAdapter initialized with {len(hf_dataset)} samples")
    
    def _validate_dataset(self):
        """验证数据集格式"""
        if not hasattr(self.hf_dataset, self.text_column):
            available_columns = self.hf_dataset.column_names if hasattr(self.hf_dataset, 'column_names') else []
            raise ValueError(
                f"Text column '{self.text_column}' not found in dataset. "
                f"Available columns: {available_columns}"
            )
    
    def __len__(self) -> int:
        return len(self.hf_dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 获取样本
        sample = self.hf_dataset[idx]
        
        # 应用自定义格式化函数
        if self.formatting_func is not None:
            text = self.formatting_func(sample)
        else:
            text = sample[self.text_column]
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors="pt"
        )
        
        # 确保有labels（用于因果语言建模）
        if 'labels' not in encoding:
            encoding['labels'] = encoding['input_ids'].clone()
        
        # 移除batch维度
        return {k: v.squeeze(0) for k, v in encoding.items()}


class HFDataLoaderFactory:
    """
    HuggingFace数据加载器工厂
    """
    
    @staticmethod
    def load_from_hf(
        dataset_name: str,
        tokenizer: PreTrainedTokenizer,
        split: str = "train",
        config_name: Optional[str] = None,
        streaming: bool = False,
        text_column: str = "text",
        max_length: int = 2048,
        batch_size: int = 8,
        shuffle: bool = True,
        num_workers: int = 0,
        **dataset_kwargs
    ) -> DataLoader:
        """
        从HuggingFace加载数据集
        
        Args:
            dataset_name: 数据集名称或路径
            tokenizer: 分词器
            split: 数据集分割
            config_name: 配置名称
            streaming: 是否使用流式加载
            text_column: 文本列名
            max_length: 最大序列长度
            batch_size: 批处理大小
            shuffle: 是否打乱数据
            num_workers: 工作进程数
            **dataset_kwargs: 其他数据集参数
            
        Returns:
            DataLoader: 数据加载器
        """
        logger.info(f"Loading dataset from HuggingFace: {dataset_name}")
        
        try:
            # 加载数据集
            dataset = load_dataset(
                dataset_name,
                name=config_name,
                split=split,
                streaming=streaming,
                **dataset_kwargs
            )
        except Exception as e:
            raise ValueError(f"Failed to load dataset {dataset_name}: {e}")
        
        # 创建适配器
        adapter = HFDatasetAdapter(
            dataset,
            tokenizer,
            text_column=text_column,
            max_length=max_length
        )
        
        # 创建数据加载器
        return DataLoader(
            adapter,
            batch_size=batch_size,
            shuffle=shuffle if not streaming else False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=HFDataLoaderFactory._collate_fn
        )
    
    @staticmethod
    def load_from_hub(
        repo_id: str,
        tokenizer: PreTrainedTokenizer,
        filename: Optional[str] = None,
        **kwargs
    ) -> DataLoader:
        """
        从HuggingFace Hub加载数据集
        
        Args:
            repo_id: 仓库ID
            tokenizer: 分词器
            filename: 文件名（可选）
            **kwargs: 其他参数
            
        Returns:
            DataLoader: 数据加载器
        """
        dataset_kwargs = {}
        if filename:
            dataset_kwargs['data_files'] = filename
            
        return HFDataLoaderFactory.load_from_hf(
            repo_id,
            tokenizer,
            **dataset_kwargs,
            **kwargs
        )
    
    @staticmethod
    def _collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        批处理函数
        
        Args:
            batch: 批次数据
            
        Returns:
            Dict: 批处理后的数据
        """
        # 动态填充批次
        padded_batch = {}
        
        for key in batch[0].keys():
            # 获取该key的所有值
            values = [item[key] for item in batch]
            
            # 如果是张量，进行填充
            if torch.is_tensor(values[0]):
                # 找到最大长度
                max_len = max(v.size(0) for v in values)
                
                # 填充所有张量到最大长度
                padded_values = []
                for v in values:
                    pad_size = max_len - v.size(0)
                    if pad_size > 0:
                        padded_v = torch.cat([v, torch.zeros(pad_size, dtype=v.dtype)], dim=0)
                    else:
                        padded_v = v
                    padded_values.append(padded_v)
                
                padded_batch[key] = torch.stack(padded_values)
            else:
                padded_batch[key] = values
        
        return padded_batch


class DatasetTemplate:
    """
    数据集模板类，提供常见数据集的预处理模板
    """
    
    @staticmethod
    def alpaca_format(sample: Dict) -> str:
        """
        Alpaca指令格式模板
        
        Args:
            sample: 样本数据
            
        Returns:
            str: 格式化后的文本
        """
        instruction = sample.get('instruction', '')
        input_text = sample.get('input', '')
        output = sample.get('output', '')
        
        if input_text:
            return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            return f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
    
    @staticmethod
    def chatml_format(sample: Dict) -> str:
        """
        ChatML格式模板
        
        Args:
            sample: 样本数据
            
        Returns:
            str: 格式化后的文本
        """
        messages = sample.get('messages', [])
        if not messages:
            return sample.get('text', '')
        
        formatted = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            formatted.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        
        return '\n'.join(formatted)
    
    @staticmethod
    def sharegpt_format(sample: Dict) -> str:
        """
        ShareGPT对话格式模板
        
        Args:
            sample: 样本数据
            
        Returns:
            str: 格式化后的文本
        """
        conversations = sample.get('conversations', [])
        if not conversations:
            return sample.get('text', '')
        
        formatted = []
        for conv in conversations:
            role = conv.get('from', 'user')
            content = conv.get('value', '')
            formatted.append(f"{role}: {content}")
        
        return '\n'.join(formatted)
    
    @staticmethod
    def get_template(template_name: str) -> callable:
        """
        获取模板函数
        
        Args:
            template_name: 模板名称
            
        Returns:
            callable: 模板函数
        """
        templates = {
            'alpaca': DatasetTemplate.alpaca_format,
            'chatml': DatasetTemplate.chatml_format,
            'sharegpt': DatasetTemplate.sharegpt_format,
        }
        
        if template_name not in templates:
            raise ValueError(f"Unknown template: {template_name}. Available: {list(templates.keys())}")
        
        return templates[template_name]


# 便捷函数
def load_hf_dataset(dataset_name: str, 
                   tokenizer: PreTrainedTokenizer,
                   **kwargs) -> DataLoader:
    """
    从HuggingFace加载数据集的便捷函数
    
    Args:
        dataset_name: 数据集名称
        tokenizer: 分词器
        **kwargs: 其他参数
        
    Returns:
        DataLoader: 数据加载器
    """
    return HFDataLoaderFactory.load_from_hf(dataset_name, tokenizer, **kwargs)


def load_hf_hub(repo_id: str,
               tokenizer: PreTrainedTokenizer,
               **kwargs) -> DataLoader:
    """
    从HuggingFace Hub加载数据集的便捷函数
    
    Args:
        repo_id: 仓库ID
        tokenizer: 分词器
        **kwargs: 其他参数
        
    Returns:
        DataLoader: 数据加载器
    """
    return HFDataLoaderFactory.load_from_hub(repo_id, tokenizer, **kwargs)