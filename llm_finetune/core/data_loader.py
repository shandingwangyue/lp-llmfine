"""
数据加载模块 - 提供高效的数据处理和加载功能
"""

import torch
from typing import Any, Optional, Dict, List, Union
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer
import json
import os
from tqdm import tqdm

from ..utils.logging import get_logger

logger = get_logger(__name__)


class TextDataset(Dataset):
    """
    文本数据集类，支持多种格式的文本数据
    """
    
    def __init__(self, 
                 texts: List[str],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 2048,
                 truncation: bool = True,
                 padding: bool = True):
        """
        初始化文本数据集
        
        Args:
            texts: 文本列表
            tokenizer: 分词器
            max_length: 最大序列长度
            truncation: 是否截断
            padding: 是否填充
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation = truncation
        self.padding = padding
        
        logger.info(f"TextDataset initialized with {len(texts)} samples")
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        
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


class ConversationDataset(Dataset):
    """
    对话数据集类，支持对话格式的数据
    """
    
    def __init__(self, 
                 conversations: List[List[Dict]],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 2048):
        """
        初始化对话数据集
        
        Args:
            conversations: 对话列表，每个对话是消息字典的列表
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.conversations = conversations
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 预处理对话数据
        self.processed_texts = self._preprocess_conversations()
        
        logger.info(f"ConversationDataset initialized with {len(conversations)} conversations")
    
    def _preprocess_conversations(self) -> List[str]:
        """预处理对话数据为文本格式"""
        processed_texts = []
        
        for conversation in self.conversations:
            text = ""
            for message in conversation:
                role = message.get('role', 'user')
                content = message.get('content', '')
                text += f"{role}: {content}\n"
            processed_texts.append(text.strip())
        
        return processed_texts
    
    def __len__(self) -> int:
        return len(self.processed_texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.processed_texts[idx]
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        encoding['labels'] = encoding['input_ids'].clone()
        
        return {k: v.squeeze(0) for k, v in encoding.items()}


class DataLoaderFactory:
    """
    数据加载器工厂，提供各种数据格式的加载功能
    """
    
    @staticmethod
    def create_text_loader(texts: List[str],
                          tokenizer: PreTrainedTokenizer,
                          batch_size: int = 8,
                          max_length: int = 2048,
                          shuffle: bool = True,
                          num_workers: int = 0) -> DataLoader:
        """
        创建文本数据加载器
        
        Args:
            texts: 文本列表
            tokenizer: 分词器
            batch_size: 批处理大小
            max_length: 最大序列长度
            shuffle: 是否打乱数据
            num_workers: 工作进程数
            
        Returns:
            DataLoader: 数据加载器
        """
        dataset = TextDataset(texts, tokenizer, max_length)
        
        # 当使用device_map="auto"时，数据可能已经在GPU上，此时需要禁用pin_memory
        # 因为pin_memory只能用于CPU张量
        pin_memory_enabled = False
        
        # 创建设备感知的随机采样器（如果需要shuffle）
        sampler = None
        if shuffle:
            # 随机采样器必须在CPU上创建，PyTorch要求generator在CPU设备上
            from torch.utils.data import RandomSampler
            sampler = RandomSampler(dataset, generator=torch.Generator(device='cpu'))
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None and shuffle),  # 如果没有sampler且需要shuffle
            num_workers=num_workers,
            pin_memory=pin_memory_enabled,
            collate_fn=DataLoaderFactory._collate_fn
        )
    
    @staticmethod
    def create_conversation_loader(conversations: List[List[Dict]],
                                  tokenizer: PreTrainedTokenizer,
                                  batch_size: int = 8,
                                  max_length: int = 2048,
                                  shuffle: bool = True,
                                  num_workers: int = 0) -> DataLoader:
        """
        创建对话数据加载器
        
        Args:
            conversations: 对话列表
            tokenizer: 分词器
            batch_size: 批处理大小
            max_length: 最大序列长度
            shuffle: 是否打乱数据
            num_workers: 工作进程数
            
        Returns:
            DataLoader: 数据加载器
        """
        dataset = ConversationDataset(conversations, tokenizer, max_length)
        
        # 当使用device_map="auto"时，数据可能已经在GPU上，此时需要禁用pin_memory
        # 因为pin_memory只能用于CPU张量
        pin_memory_enabled = False
        
        # 创建设备感知的随机采样器（如果需要shuffle）
        sampler = None
        if shuffle:
            # 随机采样器必须在CPU上创建，PyTorch要求generator在CPU设备上
            from torch.utils.data import RandomSampler
            sampler = RandomSampler(dataset, generator=torch.Generator(device='cpu'))
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None and shuffle),  # 如果没有sampler且需要shuffle
            num_workers=num_workers,
            pin_memory=pin_memory_enabled,
            collate_fn=DataLoaderFactory._collate_fn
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
    
    @staticmethod
    def load_from_file(file_path: str,
                      tokenizer: PreTrainedTokenizer,
                      batch_size: int = 8,
                      max_length: int = 2048,
                      format: str = "auto") -> DataLoader:
        """
        从文件加载数据
        
        Args:
            file_path: 文件路径
            tokenizer: 分词器
            batch_size: 批处理大小
            max_length: 最大序列长度
            format: 数据格式（auto, text, json, jsonl）
            
        Returns:
            DataLoader: 数据加载器
        """
        # 自动检测格式
        if format == "auto":
            if file_path.endswith('.json') or file_path.endswith('.jsonl'):
                format = "json"
            else:
                format = "text"
        
        # 加载数据
        if format == "text":
            texts = DataLoaderFactory._load_text_file(file_path)
            return DataLoaderFactory.create_text_loader(
                texts, tokenizer, batch_size, max_length
            )
        elif format == "json":
            data = DataLoaderFactory._load_json_file(file_path)
            if isinstance(data, list) and isinstance(data[0], list):
                # 对话格式
                return DataLoaderFactory.create_conversation_loader(
                    data, tokenizer, batch_size, max_length
                )
            else:
                # 文本格式
                texts = [str(item) for item in data]
                return DataLoaderFactory.create_text_loader(
                    texts, tokenizer, batch_size, max_length
                )
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    @staticmethod
    def _load_text_file(file_path: str) -> List[str]:
        """加载文本文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        return texts
    
    @staticmethod
    def _load_json_file(file_path: str) -> Any:
        """加载JSON文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.endswith('.jsonl'):
                # JSON Lines格式
                data = [json.loads(line) for line in f]
            else:
                # 标准JSON格式
                data = json.load(f)
        return data


class DataPreprocessor:
    """
    数据预处理器，提供数据清洗和预处理功能
    """
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            str: 清理后的文本
        """
        # 移除多余空白
        text = ' '.join(text.split())
        
        # 移除控制字符
        text = ''.join(char for char in text if ord(char) >= 32 or ord(char) == 9)
        
        return text.strip()
    
    @staticmethod
    def filter_by_length(texts: List[str], 
                        min_length: int = 10,
                        max_length: int = 10000) -> List[str]:
        """
        根据长度过滤文本
        
        Args:
            texts: 文本列表
            min_length: 最小长度
            max_length: 最大长度
            
        Returns:
            List[str]: 过滤后的文本
        """
        filtered = []
        for text in texts:
            length = len(text.split())
            if min_length <= length <= max_length:
                filtered.append(text)
        
        logger.info(f"Filtered {len(filtered)}/{len(texts)} texts by length")
        return filtered
    
    @staticmethod
    def deduplicate(texts: List[str]) -> List[str]:
        """
        去重文本
        
        Args:
            texts: 文本列表
            
        Returns:
            List[str]: 去重后的文本
        """
        unique_texts = list(set(texts))
        logger.info(f"Deduplicated: {len(unique_texts)}/{len(texts)} texts remaining")
        return unique_texts
    
    @staticmethod
    def split_train_val(texts: List[str], 
                       val_ratio: float = 0.1,
                       shuffle: bool = True) -> tuple:
        """
        分割训练集和验证集
        
        Args:
            texts: 文本列表
            val_ratio: 验证集比例
            shuffle: 是否打乱
            
        Returns:
            tuple: (train_texts, val_texts)
        """
        if shuffle:
            import random
            random.shuffle(texts)
        
        split_idx = int(len(texts) * (1 - val_ratio))
        train_texts = texts[:split_idx]
        val_texts = texts[split_idx:]
        
        logger.info(f"Split data: {len(train_texts)} train, {len(val_texts)} validation")
        return train_texts, val_texts


def create_data_loader(data: Any,
                      tokenizer: PreTrainedTokenizer,
                      data_type: str = "text",
                      **kwargs) -> DataLoader:
    """
    创建数据加载器（便捷函数）
    
    Args:
        data: 数据（文本列表、对话列表或文件路径）
        tokenizer: 分词器
        data_type: 数据类型（text, conversation, file）
        **kwargs: 其他参数
        
    Returns:
        DataLoader: 数据加载器
    """
    factory = DataLoaderFactory()
    
    if data_type == "text":
        return factory.create_text_loader(data, tokenizer, **kwargs)
    elif data_type == "conversation":
        return factory.create_conversation_loader(data, tokenizer, **kwargs)
    elif data_type == "file":
        return factory.load_from_file(data, tokenizer, **kwargs)
    else:
        raise ValueError(f"Unsupported data type: {data_type}")