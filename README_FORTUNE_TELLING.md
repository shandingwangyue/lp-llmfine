# Qwen3-4B 算命数据集微调指南

本指南介绍如何使用 `llm_finetune` 框架对 Qwen/Qwen3-4B 模型进行 LoRA 微调，使用 Conard/fortune-telling 数据集。

## 文件说明

### 主要脚本
- **`qwen3_fortune_telling_finetune.py`** - 完整版微调脚本（使用项目完整API）
- **`qwen3_fortune_telling_finetune_simple.py`** - 简化版微调脚本（兼容性更好）

### 输出目录结构
```
outputs/
├── lora/                    # LoRA适配器权重
│   └── qwen3-fortune-lora/
├── 16bit/                   # 16-bit合并模型
│   └── qwen3-fortune-16bit/
└── training/                # 训练过程文件
```

## 环境要求

### 基础依赖
```bash
pip install torch transformers datasets peft
```

### 项目依赖
```bash
# 安装llm_finetune项目
pip install -e .
```

## 使用方法

### 方法一：使用完整版脚本
```bash
python qwen3_fortune_telling_finetune.py
```

### 方法二：使用简化版脚本（推荐）
```bash
python qwen3_fortune_telling_finetune_simple.py
```

## 配置说明

### 模型配置
- **模型**: Qwen/Qwen3-4B
- **量化**: 4-bit量化（减少内存占用）
- **序列长度**: 1024 tokens
- **设备**: 自动检测（支持多GPU）

### LoRA配置
- **秩 (r)**: 16
- **Alpha**: 32
- **目标模块**: 所有注意力层和前馈层
- **Dropout**: 0.1

### 训练配置
- **批量大小**: 2（适应4GB显存）
- **梯度累积**: 4步
- **学习率**: 2e-4
- **训练步数**: 500步
- **预热步数**: 100步

## 数据集说明

### 主数据集
- **名称**: Conard/fortune-telling
- **类型**: 算命/运势预测文本
- **格式**: 文本对话格式

### 备用数据集
如果主数据集不可用，会自动切换到：
- **名称**: timdettmers/openassistant-guanaco
- **类型**: 通用对话数据集

## 输出模型说明

### 1. LoRA适配器
- **路径**: `outputs/lora/qwen3-fortune-lora/`
- **大小**: ~10-50MB
- **用途**: 轻量级适配，可加载到基础模型上

### 2. 16-bit合并模型
- **路径**: `outputs/16bit/qwen3-fortune-16bit/`
- **大小**: ~8GB
- **用途**: 独立运行的完整模型

## 使用微调后的模型

### 加载LoRA适配器
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载基础模型
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

# 加载LoRA适配器
model = PeftModel.from_pretrained(model, "./outputs/lora/qwen3-fortune-lora")
```

### 加载16-bit模型
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 直接加载合并后的模型
model = AutoModelForCausalLM.from_pretrained("./outputs/16bit/qwen3-fortune-16bit")
tokenizer = AutoTokenizer.from_pretrained("./outputs/16bit/qwen3-fortune-16bit")
```

## 推理示例

```python
def fortune_telling(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# 测试
prompt = "请帮我算一下今天的运势"
result = fortune_telling(prompt)
print(result)
```

## 性能优化建议

### 内存优化
- 使用4-bit量化减少内存占用
- 适当减小批量大小和序列长度
- 启用梯度检查点

### 训练速度优化
- 使用Flash Attention加速注意力计算
- 启用混合精度训练（fp16）
- 使用梯度累积模拟更大批量

### 显存不足解决方案
如果遇到显存不足问题，可以：
1. 减小批量大小（batch_size=1）
2. 减小序列长度（max_length=512）
3. 增加梯度累积步数
4. 使用CPU卸载部分计算

## 故障排除

### 常见问题

1. **数据集加载失败**
   - 检查网络连接
   - 尝试使用备用数据集
   - 手动下载数据集到本地

2. **显存不足**
   - 减小批量大小和序列长度
   - 启用4-bit量化
   - 使用梯度累积

3. **模型加载失败**
   - 检查模型名称是否正确
   - 确保有足够的磁盘空间
   - 检查网络连接

### 调试模式
启用详细日志输出：
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 扩展功能

### 自定义数据集
修改 `load_fortune_telling_dataset` 函数支持自定义数据集格式。

### 自定义模型
修改 `configure_lora` 函数调整LoRA参数和目标模块。

### 自定义训练
修改 `train_model` 函数调整训练参数和策略。

## 许可证
本项目基于MIT许可证，请遵守相关模型和数据集的许可证要求。

## 技术支持
如有问题，请提交Issue或联系开发团队。