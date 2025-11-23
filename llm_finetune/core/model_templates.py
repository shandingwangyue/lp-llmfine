"""
模型特定数据集模板 - 为不同模型架构提供优化的数据格式
"""

from typing import Dict, List, Any, Optional, Callable
import re
from dataclasses import dataclass
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelTemplateConfig:
    """模型模板配置"""
    model_type: str
    chat_template: str
    instruction_template: str
    completion_template: str
    special_tokens: Dict[str, str]
    max_length: int
    recommended_format: str


class ModelTemplateFactory:
    """
    模型模板工厂，为不同模型提供优化的数据格式
    """
    
    def __init__(self):
        self.templates = self._initialize_templates()
    
    def _initialize_templates(self) -> Dict[str, ModelTemplateConfig]:
        """初始化模型模板"""
        return {
            'qwen3': ModelTemplateConfig(
                model_type='qwen3',
                chat_template=(
                    "<|im_start|>system\n{system_prompt}<|im_end|>\n"
                    "<|im_start|>user\n{user_message}<|im_end|>\n"
                    "<|im_start|>assistant\n{assistant_message}<|im_end|>"
                ),
                instruction_template=(
                    "<|im_start|>system\n你是一个有帮助的AI助手。<|im_end|>\n"
                    "<|im_start|>user\n{instruction}\n\n{input}<|im_end|>\n"
                    "<|im_start|>assistant\n{output}<|im_end|>"
                ),
                completion_template="{prompt}",
                special_tokens={
                    'bos_token': '<|im_start|>',
                    'eos_token': '<|im_end|>',
                    'pad_token': '<|extra_0|>',
                },
                max_length=8192,
                recommended_format='chatml'
            ),
            'gemma3': ModelTemplateConfig(
                model_type='gemma3',
                chat_template=(
                    "<start_of_turn>user\n{user_message}<end_of_turn>\n"
                    "<start_of_turn>model\n{assistant_message}<end_of_turn>"
                ),
                instruction_template=(
                    "<start_of_turn>user\n{instruction}\n\n{input}<end_of_turn>\n"
                    "<start_of_turn>model\n{output}<end_of_turn>"
                ),
                completion_template="{prompt}",
                special_tokens={
                    'bos_token': '<bos>',
                    'eos_token': '<eos>',
                    'pad_token': '<pad>',
                },
                max_length=8192,
                recommended_format='turn'
            ),
            'llama': ModelTemplateConfig(
                model_type='llama',
                chat_template=(
                    "[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n"
                    "{user_message} [/INST] {assistant_message}"
                ),
                instruction_template=(
                    "[INST] <<SYS>>\n你是一个有帮助的AI助手。\n<</SYS>>\n\n"
                    "{instruction}\n\n{input} [/INST] {output}"
                ),
                completion_template="{prompt}",
                special_tokens={
                    'bos_token': '<s>',
                    'eos_token': '</s>',
                    'pad_token': '<pad>',
                },
                max_length=4096,
                recommended_format='inst'
            ),
            'qvq': ModelTemplateConfig(
                model_type='qvq',
                chat_template=(
                    "Human: {user_message}\n\nAssistant: {assistant_message}"
                ),
                instruction_template=(
                    "Human: {instruction}\n\n{input}\n\nAssistant: {output}"
                ),
                completion_template="{prompt}",
                special_tokens={
                    'bos_token': '<|endoftext|>',
                    'eos_token': '<|endoftext|>',
                    'pad_token': '<|padding|>',
                },
                max_length=4096,
                recommended_format='human_assistant'
            ),
            'generic': ModelTemplateConfig(
                model_type='generic',
                chat_template=(
                    "用户: {user_message}\n\n助手: {assistant_message}"
                ),
                instruction_template=(
                    "指令: {instruction}\n\n输入: {input}\n\n响应: {output}"
                ),
                completion_template="{prompt}",
                special_tokens={},
                max_length=2048,
                recommended_format='simple'
            ),
            'gpt_oss': ModelTemplateConfig(
                model_type='gpt_oss',
                chat_template=(
                    "User: {user_message}\n\nAssistant: {assistant_message}"
                ),
                instruction_template=(
                    "Instruction: {instruction}\n\nInput: {input}\n\nResponse: {output}"
                ),
                completion_template="{prompt}",
                special_tokens={
                    'bos_token': '<|endoftext|>',
                    'eos_token': '<|endoftext|>',
                    'pad_token': '<|padding|>',
                },
                max_length=2048,
                recommended_format='human_assistant'
            )
        }
    
    def get_template(self, model_type: str) -> ModelTemplateConfig:
        """
        获取模型模板配置
        
        Args:
            model_type: 模型类型
            
        Returns:
            ModelTemplateConfig: 模板配置
        """
        model_type = model_type.lower()
        if model_type not in self.templates:
            logger.warning(f"Template for {model_type} not found, using generic template")
            return self.templates['generic']
        
        return self.templates[model_type]
    
    def format_chat(self, model_type: str, messages: List[Dict[str, str]]) -> str:
        """
        格式化聊天对话
        
        Args:
            model_type: 模型类型
            messages: 消息列表
            
        Returns:
            str: 格式化后的文本
        """
        template = self.get_template(model_type)
        system_prompt = ""
        formatted = []
        
        # 提取系统提示
        if messages and messages[0].get('role') == 'system':
            system_prompt = messages[0].get('content', '')
            messages = messages[1:]
        
        # 处理对话消息
        for i in range(0, len(messages), 2):
            if i + 1 < len(messages):
                user_msg = messages[i].get('content', '')
                assistant_msg = messages[i + 1].get('content', '')
                
                formatted_msg = template.chat_template.format(
                    system_prompt=system_prompt,
                    user_message=user_msg,
                    assistant_message=assistant_msg
                )
                formatted.append(formatted_msg)
        
        return '\n'.join(formatted)
    
    def format_instruction(self, model_type: str, 
                          instruction: str, 
                          input_text: str = "", 
                          output: str = "") -> str:
        """
        格式化指令数据
        
        Args:
            model_type: 模型类型
            instruction: 指令
            input_text: 输入文本
            output: 输出文本
            
        Returns:
            str: 格式化后的文本
        """
        template = self.get_template(model_type)
        
        return template.instruction_template.format(
            instruction=instruction,
            input=input_text,
            output=output
        )
    
    def format_completion(self, model_type: str, prompt: str) -> str:
        """
        格式化补全数据
        
        Args:
            model_type: 模型类型
            prompt: 提示文本
            
        Returns:
            str: 格式化后的文本
        """
        template = self.get_template(model_type)
        return template.completion_template.format(prompt=prompt)
    
    def get_special_tokens(self, model_type: str) -> Dict[str, str]:
        """
        获取特殊令牌
        
        Args:
            model_type: 模型类型
            
        Returns:
            Dict[str, str]: 特殊令牌字典
        """
        template = self.get_template(model_type)
        return template.special_tokens
    
    def get_recommended_max_length(self, model_type: str) -> int:
        """
        获取推荐的最大长度
        
        Args:
            model_type: 模型类型
            
        Returns:
            int: 最大长度
        """
        template = self.get_template(model_type)
        return template.max_length


# 便捷函数
def get_model_template(model_type: str) -> ModelTemplateConfig:
    """
    获取模型模板的便捷函数
    
    Args:
        model_type: 模型类型
        
    Returns:
        ModelTemplateConfig: 模板配置
    """
    factory = ModelTemplateFactory()
    return factory.get_template(model_type)


def format_chat_messages(model_type: str, messages: List[Dict[str, str]]) -> str:
    """
    格式化聊天消息的便捷函数
    
    Args:
        model_type: 模型类型
        messages: 消息列表
        
    Returns:
        str: 格式化后的文本
    """
    factory = ModelTemplateFactory()
    return factory.format_chat(model_type, messages)


def format_instruction_data(model_type: str, 
                           instruction: str, 
                           input_text: str = "", 
                           output: str = "") -> str:
    """
    格式化指令数据的便捷函数
    
    Args:
        model_type: 模型类型
        instruction: 指令
        input_text: 输入文本
        output: 输出文本
        
    Returns:
        str: 格式化后的文本
    """
    factory = ModelTemplateFactory()
    return factory.format_instruction(model_type, instruction, input_text, output)


def detect_model_type(model_name: str) -> str:
    """
    从模型名称检测模型类型
    
    Args:
        model_name: 模型名称
        
    Returns:
        str: 检测到的模型类型
    """
    model_name = model_name.lower()
    
    if 'qwen' in model_name:
        return 'qwen3'
    elif 'gemma' in model_name:
        return 'gemma3'
    elif 'llama' in model_name:
        return 'llama'
    elif 'qvq' in model_name:
        return 'qvq'
    elif any(keyword in model_name for keyword in ['gpt', 'codegen', 'pythia']):
        return 'gpt_oss'
    else:
        return 'generic'