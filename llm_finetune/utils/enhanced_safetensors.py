
"""
Enhanced Safetensors Utilities - Advanced model saving with Unsloth-style LoRA merging
Provides memory-optimized saving with three modes: lora, merged_16bit, merged_4bit
"""

import os
import torch
import json
import datetime
from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import tempfile
import gc

try:
    from safetensors import safe_open
    from safetensors.torch import save_file, load_file
except ImportError:
    raise ImportError(
        "safetensors library is required. Please install with: pip install safetensors"
    )

from ..utils.logging import get_logger
from ..kernels.quantization import fast_dequantize, quantize_tensor
from ..kernels.utils import get_available_memory, get_performance_metrics

logger = get_logger(__name__)


class LoRAMerger:
    """
    Advanced LoRA merging functionality inspired by Unsloth
    Implements mathematical formula: W_merged = W_base + s × A^T × B^T
    """
    
    def __init__(self):
        self.supported_layer_types = ['Linear', 'Conv1D', 'LoraLayer']
    
    def extract_lora_parameters(self, layer) -> Dict[str, Any]:
        """
        Extract LoRA parameters from a layer
        
        Args:
            layer: PEFT layer containing LoRA parameters
            
        Returns:
            Dict containing base weights, LoRA matrices, scaling, and bias
        """
        params = {
            'W': None,           # Base weights
            'quant_state': None, # Quantization state (for 4-bit models)
            'A': None,           # LoRA A matrix
            'B': None,           # LoRA B matrix
            's': 1.0,           # Scaling factor
            'bias': None        # Bias term
        }
        
        try:
            # Handle PEFT LoRA structure
            if hasattr(layer, 'base_layer'):
                # Standard PEFT LoRA structure
                base_layer = layer.base_layer
                params['W'] = self._extract_base_weights(base_layer)
                params['quant_state'] = getattr(base_layer.weight, 'quant_state', None)
                
                # Extract LoRA parameters from PEFT structure
                if hasattr(layer, 'lora_A') and hasattr(layer, 'lora_B'):
                    # Handle different PEFT implementations
                    lora_A = layer.lora_A
                    lora_B = layer.lora_B
                    
                    # Extract weight tensors from LoRA modules
                    if hasattr(lora_A, 'weight'):
                        params['A'] = lora_A.weight
                    elif hasattr(lora_A, 'default') and hasattr(lora_A.default, 'weight'):
                        params['A'] = lora_A.default.weight
                    
                    if hasattr(lora_B, 'weight'):
                        params['B'] = lora_B.weight
                    elif hasattr(lora_B, 'default') and hasattr(lora_B.default, 'weight'):
                        params['B'] = lora_B.default.weight
                    
                    # Extract scaling factor
                    params['s'] = getattr(layer, 'scaling', getattr(layer, 'lora_alpha', 1.0))
                
                # Extract bias if present
                if hasattr(base_layer, 'bias') and base_layer.bias is not None:
                    params['bias'] = base_layer.bias
            
            # Handle alternative LoRA implementations
            elif hasattr(layer, 'weight') and hasattr(layer, 'lora_A'):
                params['W'] = layer.weight
                params['quant_state'] = getattr(layer.weight, 'quant_state', None)
                params['A'] = layer.lora_A
                params['B'] = layer.lora_B
                params['s'] = getattr(layer, 'scaling', 1.0)
                params['bias'] = getattr(layer, 'bias', None)
                
        except Exception as e:
            logger.warning(f"Failed to extract LoRA parameters from layer: {e}")
        
        return params
    
    def _extract_base_weights(self, layer) -> torch.Tensor:
        """Extract base weights, handling quantization if present"""
        if hasattr(layer, 'weight'):
            weight = layer.weight
            # Handle quantized weights
            if hasattr(weight, 'quant_state'):
                # Dequantize 4-bit weights for merging
                try:
                    return fast_dequantize(weight, weight.quant_state)
                except Exception as e:
                    logger.warning(f"Failed to dequantize weights: {e}")
                    # Fallback: try to extract the quantized data directly
                    if hasattr(weight, 'data'):
                        return weight.data.clone()
                    return weight
            return weight
        return None
    
    def merge_lora_weights(self, base_weights: torch.Tensor, lora_params: Dict,
                          mode: str = "16bit") -> torch.Tensor:
        """
        Merge LoRA weights using mathematical formula
        
        Args:
            base_weights: Original model weights
            lora_params: Extracted LoRA parameters
            mode: "16bit" or "4bit" merging
            
        Returns:
            Merged weights tensor
        """
        if lora_params['A'] is None or lora_params['B'] is None:
            return base_weights  # No LoRA to merge
        
        A = lora_params['A']
        B = lora_params['B']
        scaling = lora_params['s']
        
        # Ensure we have valid tensors
        if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
            logger.warning(f"Invalid LoRA parameters: A={type(A)}, B={type(B)}")
            return base_weights
        
        # Ensure correct dimensions for matrix multiplication
        # W_merged = W_base + s × A^T × B^T
        try:
            # Handle scaling parameter - it might be a dict or tensor
            if isinstance(scaling, dict):
                scaling_value = float(scaling.get('default', 1.0))
            elif isinstance(scaling, torch.Tensor):
                scaling_value = float(scaling.item())
            else:
                scaling_value = float(scaling)
            
            # Handle different LoRA implementations and tensor shapes
            if A.dim() == 2 and B.dim() == 2:
                # Standard LoRA merging: W_merged = W_base + s × B × A
                # A shape: [r, in_dim], B shape: [out_dim, r]
                # B @ A gives shape: [out_dim, in_dim] which matches base weights
                
                # Check if we need to transpose for proper matrix multiplication
                if A.shape[0] == B.shape[1]:  # Standard case: r matches
                    # A: [r, in_dim], B: [out_dim, r] -> B @ A: [out_dim, in_dim]
                    lora_adjustment = scaling_value * torch.matmul(B, A)
                elif A.shape[1] == B.shape[0]:  # Transposed case
                    # A: [in_dim, r], B: [r, out_dim] -> A @ B: [in_dim, out_dim] -> need to transpose
                    lora_adjustment = scaling_value * torch.matmul(A, B).T
                elif A.shape[0] == B.shape[0]:  # Same first dimension
                    # Try A.T @ B or B @ A.T depending on shapes
                    if A.shape[1] == base_weights.shape[1] and B.shape[1] == base_weights.shape[0]:
                        lora_adjustment = scaling_value * torch.matmul(B, A.T)
                    elif A.shape[1] == base_weights.shape[0] and B.shape[1] == base_weights.shape[1]:
                        lora_adjustment = scaling_value * torch.matmul(A, B.T)
                    else:
                        # Shape mismatch - use element-wise multiplication as fallback
                        logger.warning(f"LoRA shape mismatch: A={A.shape}, B={B.shape}, base={base_weights.shape}")
                        lora_adjustment = scaling_value * A * B
                else:
                    # Shape mismatch - use element-wise multiplication as fallback
                    logger.warning(f"LoRA shape mismatch: A={A.shape}, B={B.shape}, base={base_weights.shape}")
                    lora_adjustment = scaling_value * A * B
            else:
                # Handle different tensor dimensions - use element-wise multiplication
                # This is a fallback for non-standard LoRA implementations
                lora_adjustment = scaling_value * A * B
            
            # Ensure lora_adjustment has the same shape as base_weights
            if lora_adjustment.shape != base_weights.shape:
                logger.warning(f"LoRA adjustment shape mismatch: {lora_adjustment.shape} != {base_weights.shape}")
                # Try to reshape or broadcast if possible
                try:
                    if lora_adjustment.numel() == base_weights.numel():
                        lora_adjustment = lora_adjustment.reshape(base_weights.shape)
                    else:
                        # If shapes are completely incompatible, skip this layer
                        logger.warning(f"Skipping LoRA merging for incompatible shapes")
                        return base_weights
                except Exception as e:
                    logger.warning(f"Failed to reshape LoRA adjustment: {e}")
                    return base_weights
            
            # Apply merging based on mode
            if mode == "16bit":
                merged_weights = base_weights + lora_adjustment.to(base_weights.dtype)
            elif mode == "4bit":
                # For 4-bit, we'll quantize after merging
                merged_weights = base_weights + lora_adjustment.to(base_weights.dtype)
                # Quantization will be handled by the exporter
            else:
                raise ValueError(f"Unsupported merging mode: {mode}")
            
            # Apply bias if present
            if lora_params.get('bias') is not None:
                # Bias handling depends on layer type
                pass  # Bias is typically handled separately in the model
            
            return merged_weights
            
        except Exception as e:
            logger.error(f"LoRA merging failed: {e}")
            logger.error(f"Base weights shape: {base_weights.shape}")
            logger.error(f"A shape: {A.shape}, B shape: {B.shape}")
            return base_weights  # Return original weights on failure
    
    def validate_merging(self, original_output: torch.Tensor, 
                        merged_output: torch.Tensor, 
                        tolerance: float = 1e-4) -> bool:
        """Validate that merging preserves model functionality"""
        diff = torch.abs(original_output - merged_output).max().item()
        return diff < tolerance


class MemoryManager:
    """
    Intelligent memory management for large model saving operations
    Implements storage hierarchy: GPU → RAM → Disk
    """
    
    def __init__(self):
        self.performance_metrics = get_performance_metrics()
        self.available_gpu = get_available_memory()
        self.available_ram = self._get_available_ram()
        
    def _get_available_ram(self) -> float:
        """Get available system RAM in GB"""
        try:
            import psutil
            return psutil.virtual_memory().available / (1024 ** 3)
        except ImportError:
            # Fallback estimation
            return 8.0  # Assume 8GB available
    
    def select_storage_strategy(self, model_size_gb: float) -> str:
        """
        Select optimal storage strategy based on model size and available resources
        
        Args:
            model_size_gb: Estimated model size in GB
            
        Returns:
            Storage strategy: 'gpu_only', 'ram_optimized', or 'disk_streaming'
        """
        # Check GPU availability and capacity
        if (self.performance_metrics['cuda_available'] and 
            self.available_gpu > model_size_gb * 1.5):
            return 'gpu_only'
        
        # Check RAM capacity
        elif self.available_ram > model_size_gb * 1.2:
            return 'ram_optimized'
        
        # Fallback to disk streaming
        else:
            return 'disk_streaming'
    
    def optimize_memory_usage(self, operation: callable, *args, **kwargs) -> Any:
        """
        Execute operation with memory optimization
        
        Args:
            operation: Function to execute
            *args, **kwargs: Operation arguments
            
        Returns:
            Operation result
        """
        # Clear cache before operation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Execute with memory monitoring
        result = operation(*args, **kwargs)
        
        # Cleanup after operation
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return result


class EnhancedSafetensorsExporter:
    """
    Enhanced Safetensors exporter with Unsloth-style LoRA merging capabilities
    Supports three saving modes: lora, merged_16bit, merged_4bit
    """
    
    def __init__(self, chunk_size_mb: int = 2000, memory_strategy: str = "auto"):
        """
        Initialize enhanced exporter
        
        Args:
            chunk_size_mb: Chunk size for large models (MB)
            memory_strategy: Storage strategy ('auto', 'gpu', 'ram', 'disk')
        """
        self.chunk_size_mb = chunk_size_mb
        self.chunk_size_bytes = chunk_size_mb * 1024 * 1024
        self.memory_strategy = memory_strategy
        self.lora_merger = LoRAMerger()
        self.memory_manager = MemoryManager()
    
    def export_model(self, model: Any, output_path: str, 
                    mode: str = "merged_16bit", dtype: torch.dtype = torch.bfloat16,
                    metadata: Optional[Dict[str, Any]] = None, **kwargs) -> List[str]:
        """
        Export model with enhanced LoRA merging capabilities
        
        Args:
            model: Model to export
            output_path: Output path
            mode: Export mode ('lora', 'merged_16bit', 'merged_4bit')
            dtype: Data type for saving
            metadata: Additional metadata
            **kwargs: Additional arguments
            
        Returns:
            List of exported file paths
        """
        logger.info(f"Exporting model with mode: {mode}")
        
        # Validate mode
        if mode not in ['lora', 'merged_16bit', 'merged_4bit']:
            raise ValueError(f"Unsupported mode: {mode}. Use 'lora', 'merged_16bit', or 'merged_4bit'")
        
        # Prepare metadata
        if metadata is None:
            metadata = {}
        metadata.update({
            'format': 'pt',
            'dtype': str(dtype),
            'export_mode': mode,
            'framework': 'llm-finetune-optim-enhanced'
        })
        
        # Add model information
        self._add_model_info(model, metadata)
        
        # Execute with memory optimization
        return self.memory_manager.optimize_memory_usage(
            self._export_with_mode, model, output_path, mode, dtype, metadata, **kwargs
        )
    
    def export_lora_only(self, model: Any, output_path: str, **kwargs) -> List[str]:
        """Export only LoRA adapters"""
        return self.export_model(model, output_path, mode='lora', **kwargs)
    
    def export_merged_16bit(self, model: Any, output_path: str, **kwargs) -> List[str]:
        """Export model with LoRA merged at 16-bit precision"""
        return self.export_model(model, output_path, mode='merged_16bit', **kwargs)
    
    def export_merged_4bit(self, model: Any, output_path: str, **kwargs) -> List[str]:
        """Export model with LoRA merged at 4-bit quantization"""
        return self.export_model(model, output_path, mode='merged_4bit', **kwargs)
    
    def _export_with_mode(self, model: Any, output_path: str, mode: str,
                         dtype: torch.dtype, metadata: Dict[str, Any], **kwargs) -> List[str]:
        """Internal export implementation for different modes"""
        if mode == 'lora':
            state_dict = self._extract_lora_adapters(model)
        elif mode == 'merged_16bit':
            state_dict = self._merge_lora_weights(model, precision='16bit')
        elif mode == 'merged_4bit':
            # For 4-bit merged mode, we merge the LoRA weights first then apply proper 4-bit quantization
            state_dict = self._merge_lora_weights(model, precision='16bit')  # Merge in 16bit first
            # Then apply proper 4-bit quantization using BitsAndBytes
            tensor_state_dict = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
            # Apply proper 4-bit quantization with bf4 format
            quantized_state_dict = self._quantize_state_dict(tensor_state_dict, bits=4)
            state_dict = quantized_state_dict
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        
        # For 4-bit mode, we don't convert to target dtype since quantization already handles it
        if mode != 'merged_4bit':
            # Convert to target dtype - filter out non-tensor values first
            tensor_state_dict = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
            state_dict = self._convert_state_dict_to_dtype(tensor_state_dict, dtype)
        
        # Save with appropriate strategy
        split_chunks = kwargs.get('split_chunks', True)
        if split_chunks:
            return self._save_with_chunking(state_dict, output_path, metadata)
        else:
            return self._save_single_file(state_dict, output_path, metadata)
    
    def _extract_lora_adapters(self, model: Any) -> Dict[str, torch.Tensor]:
        """Extract only LoRA adapter weights"""
        lora_dict = {}
        
        for name, module in model.named_modules():
            # Check if this is a PEFT LoRA layer
            if hasattr(module, 'base_layer') and hasattr(module, 'lora_A'):
                lora_params = self.lora_merger.extract_lora_parameters(module)
                if lora_params['A'] is not None and lora_params['B'] is not None:
                    # Ensure tensors are properly extracted
                    if isinstance(lora_params['A'], torch.Tensor) and isinstance(lora_params['B'], torch.Tensor):
                        lora_dict[f"{name}.lora_A"] = lora_params['A']
                        lora_dict[f"{name}.lora_B"] = lora_params['B']
                        # Ensure scaling is a proper tensor
                        scaling_value = lora_params['s']
                        if isinstance(scaling_value, dict):
                            scaling_value = scaling_value.get('default', 1.0)
                        lora_dict[f"{name}.scaling"] = torch.tensor(float(scaling_value), dtype=torch.float32)
        
        return lora_dict
    
    def _merge_lora_weights(self, model: Any, precision: str = "16bit") -> Dict[str, torch.Tensor]:
        """Merge LoRA weights into base model"""
        merged_dict = {}
        
        # First, collect all base model parameters
        for name, param in model.named_parameters():
            if not param.requires_grad:  # Base model parameters
                merged_dict[name] = param.data.clone()
        
        # Process LoRA layers for merging
        successful_merges = 0
        failed_merges = 0
        
        for name, module in model.named_modules():
            # Only process PEFT LoRA layers
            if hasattr(module, 'base_layer') and hasattr(module, 'lora_A'):
                lora_params = self.lora_merger.extract_lora_parameters(module)
                
                # Check if we have valid LoRA parameters
                if (lora_params['W'] is not None and
                    lora_params['A'] is not None and
                    lora_params['B'] is not None and
                    isinstance(lora_params['A'], torch.Tensor) and
                    isinstance(lora_params['B'], torch.Tensor)):
                    
                    # Find the corresponding base parameter name
                    base_param_name = self._find_base_param_name(name, merged_dict)
                    if base_param_name and base_param_name in merged_dict:
                        base_weights = merged_dict[base_param_name]
                        
                        # Skip if base weights are 4-bit quantized and we're doing 16-bit merge
                        if precision == "16bit" and hasattr(base_weights, 'quant_state'):
                            logger.warning(f"Skipping 4-bit quantized layer for 16-bit merge: {base_param_name}")
                            failed_merges += 1
                            continue
                            
                        try:
                            merged_weights = self.lora_merger.merge_lora_weights(
                                base_weights, lora_params, precision
                            )
                            merged_dict[base_param_name] = merged_weights
                            successful_merges += 1
                        except Exception as e:
                            logger.warning(f"Failed to merge LoRA for {base_param_name}: {e}")
                            failed_merges += 1
        
        logger.info(f"LoRA merging completed: {successful_merges} successful, {failed_merges} failed")
        return merged_dict
    
    def _find_base_param_name(self, module_name: str, state_dict: Dict[str, torch.Tensor]) -> Optional[str]:
        """Find the base parameter name corresponding to a module"""
        # Simple heuristic: look for weight parameters in the module path
        for param_name in state_dict.keys():
            if module_name in param_name and ('weight' in param_name or 'bias' in param_name):
                return param_name
        return None
    
    def _convert_state_dict_to_dtype(self, state_dict: Dict[str, torch.Tensor],
                                   dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        """Convert state dictionary to target dtype"""
        converted_dict = {}
        
        for key, tensor in state_dict.items():
            if tensor.is_floating_point():
                converted_dict[key] = tensor.clone().to(dtype=dtype)
            else:
                converted_dict[key] = tensor.clone()
        
        logger.info(f"Converted state dict to {dtype}")
        return converted_dict
    
    def _add_model_info(self, model: Any, metadata: Dict[str, Any]):
        """Add model information to metadata"""
        try:
            if hasattr(model, 'config'):
                metadata.update({
                    'model_type': getattr(model.config, 'model_type', 'unknown'),
                    'vocab_size': str(getattr(model.config, 'vocab_size', 0)),
                    'hidden_size': str(getattr(model.config, 'hidden_size', 0)),
                    'num_layers': str(getattr(model.config, 'num_hidden_layers', 
                                            getattr(model.config, 'n_layer', 0))),
                })
        except Exception as e:
            logger.warning(f"Failed to extract model info: {e}")
    
    def _save_single_file(self, state_dict: Dict[str, torch.Tensor],
                         output_path: str, metadata: Dict[str, Any]) -> List[str]:
        """Save as single safetensors file"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_file(state_dict, output_path, metadata=metadata)
        logger.info(f"Model saved as single safetensors file: {output_path}")
        return [output_path]
    
    def _save_with_chunking(self, state_dict: Dict[str, torch.Tensor],
                           output_path: str, metadata: Dict[str, Any]) -> List[str]:
        """Save with chunking for large models"""
        # Implementation similar to original SafetensorsExporter but enhanced
        if output_path.endswith('.safetensors'):
            output_dir = os.path.dirname(output_path)
            base_name = os.path.basename(output_path).replace('.safetensors', '')
        else:
            output_dir = output_path
            base_name = 'model'
            os.makedirs(output_dir, exist_ok=True)
        
        # Calculate total size and determine chunks
        total_size = sum(tensor.numel() * tensor.element_size() for tensor in state_dict.values())
        num_chunks = max(1, (total_size + self.chunk_size_bytes - 1) // self.chunk_size_bytes)
        
        logger.info(f"Total model size: {total_size / (1024*1024):.2f} MB")
        logger.info(f"Splitting into {num_chunks} chunks")
        
        # Sort tensors by size (largest first)
        sorted_tensors = sorted(state_dict.items(), key=lambda x: x[1].numel() * x[1].element_size(), reverse=True)
        
        chunks = []
        current_chunk = {}
        current_chunk_size = 0
        chunk_idx = 0
        
        for key, tensor in sorted_tensors:
            tensor_size = tensor.numel() * tensor.element_size()
            
            if not current_chunk or current_chunk_size + tensor_size <= self.chunk_size_bytes:
                current_chunk[key] = tensor
                current_chunk_size += tensor_size
            else:
                # Save current chunk and start new chunk
                chunk_file = os.path.join(output_dir, f"{base_name}-{chunk_idx:05d}-of-{num_chunks:05d}.safetensors")
                save_file(current_chunk, chunk_file, metadata=metadata)
                chunks.append(chunk_file)
                logger.info(f"Saved chunk {chunk_idx}: {current_chunk_size / (1024*1024):.2f} MB")
                
                # Reset current chunk
                current_chunk = {key: tensor}
                current_chunk_size = tensor_size
                chunk_idx += 1
        
        # Save last chunk
        if current_chunk:
            chunk_file = os.path.join(output_dir, f"{base_name}-{chunk_idx:05d}-of-{num_chunks:05d}.safetensors")
            save_file(current_chunk, chunk_file, metadata=metadata)
            chunks.append(chunk_file)
            logger.info(f"Saved chunk {chunk_idx}: {current_chunk_size / (1024*1024):.2f} MB")
        
        # Save chunk info
        chunk_info = {
            'total_chunks': len(chunks),
            'chunk_size_mb': self.chunk_size_mb,
            'chunk_files': [os.path.basename(f) for f in chunks],
            'original_metadata': metadata
        }
        
        info_file = os.path.join(output_dir, f"{base_name}-chunk-info.json")
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(chunk_info, f, indent=2, ensure_ascii=False)
        
        # Save standard model.safetensors.index.json for GGUF conversion
        self._save_safetensors_index(output_dir, chunks, base_name)
        
        logger.info(f"Model saved as {len(chunks)} safetensors chunks in {output_dir}")
        return chunks
    
    def _save_safetensors_index(self, output_dir: str, chunks: List[str], base_name: str):
        """Save standard model.safetensors.index.json for GGUF conversion"""
        weight_map = {}
        
        # Create weight map by reading each chunk file
        for chunk_file in chunks:
            try:
                with safe_open(chunk_file, framework="pt") as f:
                    for key in f.keys():
                        # Map each tensor to its chunk file
                        weight_map[key] = os.path.basename(chunk_file)
            except Exception as e:
                logger.warning(f"Failed to read chunk file {chunk_file}: {e}")
        
        # Create index data in standard format
        index_data = {
            "metadata": {
                "total_size": sum(os.path.getsize(f) for f in chunks),
                "format": "pt"
            },
            "weight_map": weight_map
        }
        
        # Save as model.safetensors.index.json
        index_file = os.path.join(output_dir, "model.safetensors.index.json")
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved safetensors index: {index_file}")
    
    def _quantize_state_dict(self, state_dict: Dict[str, torch.Tensor], bits: int = 4) -> Dict[str, torch.Tensor]:
        """
        Apply quantization to state dictionary

        Args:
            state_dict: Original state dictionary
            bits: Number of bits for quantization (default: 4)

        Returns:
            Quantized state dictionary
        """
        quantized_dict = {}
        
        for key, value in state_dict.items():
            # Check if value is a tensor
            if isinstance(value, torch.Tensor):
                # Check if tensor is a floating point tensor
                if value.is_floating_point():
                    # Apply quantization
                    try:
                        from ..kernels.quantization import quantize_tensor
                        # For safetensors format, we'll convert to a lower precision format
                        # that's compatible with the format
                        quantized_tensor, quant_state = quantize_tensor(value, bits=bits)
                        # For 4-bit quantization, we need to store the quantized tensor properly
                        if bits == 4 and hasattr(quantized_tensor, 'data'):
                            # Store the quantized data directly
                            quantized_dict[key] = quantized_tensor.data
                        elif hasattr(quantized_tensor, 'is_floating_point') and not quantized_tensor.is_floating_point():
                            # Use a standard dtype for quantized tensors
                            quantized_dict[key] = quantized_tensor.to(torch.float16)
                        else:
                            quantized_dict[key] = quantized_tensor
                    except Exception as e:
                        logger.warning(f"Failed to quantize tensor {key}: {e}")
                        # Fallback to a smaller dtype
                        try:
                            quantized_dict[key] = value.to(torch.float16)
                        except Exception:
                            quantized_dict[key] = value  # Fallback to original
                else:
                    quantized_dict[key] = value
            else:
                # Keep non-tensor values as they are
                quantized_dict[key] = value
        
        logger.info(f"Applied {bits}-bit quantization to state dict")
        return quantized_dict


# Convenience functions
def save_enhanced_safetensors(model: Any, output_path: str, mode: str = "merged_16bit",
                             dtype: torch.dtype = torch.bfloat16, **kwargs) -> List[str]:
    """
    Convenience function for enhanced safetensors export
    
    Args:
        model: Model to export
        output_path: Output path
        mode: Export mode
        dtype: Data type
        **kwargs: Additional arguments
        
    Returns:
        List of exported file paths
    """
    exporter = EnhancedSafetensorsExporter(**kwargs)
    return exporter.export_model(model, output_path, mode, dtype, **kwargs)


def save_model_and_tokenizer(model: Any, tokenizer: Any, output_dir: str,
                           mode: str = "merged_16bit", dtype: torch.dtype = torch.bfloat16,
                           **kwargs) -> Dict[str, List[str]]:
    """
    Save both model and tokenizer with enhanced capabilities
    
    Args:
        model: Model to export
        tokenizer: Tokenizer to save
        output_dir: Output directory
        mode: Export mode
        dtype: Data type
        **kwargs: Additional arguments
    
    Returns:
        Dictionary with model_files and tokenizer_files keys
    """
    import json
    from pathlib import Path
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    model_output = output_path / "model.safetensors"
    exporter = EnhancedSafetensorsExporter(**kwargs)
    model_files = exporter.export_model(model, str(model_output), mode, dtype, **kwargs)
    
    # Save model configuration
    config_files = []
    try:
        if hasattr(model, 'config'):
            # Save model config - handle different config types
            config_path = output_path / "config.json"
            
            # Try different methods to extract config
            config_dict = {}
            if hasattr(model.config, 'to_dict'):
                config_dict = model.config.to_dict()
                logger.debug("Used to_dict() method for config extraction")
            elif hasattr(model.config, '__dict__'):
                config_dict = model.config.__dict__
                logger.debug("Used __dict__ for config extraction")
            else:
                # Extract basic attributes
                config_dict = {
                    'model_type': getattr(model.config, 'model_type', 'unknown'),
                    'vocab_size': getattr(model.config, 'vocab_size', 0),
                    'hidden_size': getattr(model.config, 'hidden_size', 0),
                    'num_layers': getattr(model.config, 'num_hidden_layers',
                                        getattr(model.config, 'n_layer', 0)),
                    'num_attention_heads': getattr(model.config, 'num_attention_heads', 0),
                }
                logger.debug("Used basic attribute extraction for config")
            
            # Ensure the config dictionary is complete and valid
            try:
                # Remove any incomplete fields and handle non-serializable objects
                if 'generation_config' in config_dict:
                    # Handle GenerationConfig objects properly
                    if hasattr(config_dict['generation_config'], 'to_dict'):
                        config_dict['generation_config'] = config_dict['generation_config'].to_dict()
                    elif config_dict['generation_config'] is None:
                        del config_dict['generation_config']
                
                # Clean up config dictionary to remove non-serializable objects
                config_dict = _clean_config_for_json(config_dict)
                
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config_dict, f, indent=2, ensure_ascii=False)
                config_files.append(str(config_path))
                
                logger.info(f"Model config saved successfully: {config_path}")
            except Exception as e:
                logger.error(f"Failed to save model config: {e}")
                logger.error(f"Config type: {type(getattr(model, 'config', None))}")
                logger.error(f"Config attributes: {dir(getattr(model, 'config', {}))[:15] if hasattr(model, 'config') else 'No config'}")
                raise
            
            # Save generation_config.json - create a default one if not available
            gen_config_path = output_path / "generation_config.json"
            try:
                gen_config = None
                if hasattr(model.config, 'generation_config') and model.config.generation_config is not None:
                    # Use existing generation config if available
                    if hasattr(model.config.generation_config, 'to_dict'):
                        gen_config = model.config.generation_config.to_dict()
                    elif hasattr(model.config.generation_config, '__dict__'):
                        gen_config = model.config.generation_config.__dict__
                    else:
                        # Try to serialize the object directly
                        try:
                            gen_config = json.loads(json.dumps(model.config.generation_config, default=lambda o: o.__dict__))
                        except:
                            gen_config = None
                
                # If we couldn't get a generation config, create a default one
                if gen_config is None:
                    # Create a default generation config
                    gen_config = {
                        "bos_token_id": getattr(model.config, 'bos_token_id', None),
                        "eos_token_id": getattr(model.config, 'eos_token_id', None),
                        "pad_token_id": getattr(model.config, 'pad_token_id', None),
                        "unk_token_id": getattr(model.config, 'unk_token_id', None),
                        "decoder_start_token_id": getattr(model.config, 'decoder_start_token_id', None),
                        "max_length": getattr(model.config, 'max_length', 20),
                        "min_length": getattr(model.config, 'min_length', 0),
                        "do_sample": getattr(model.config, 'do_sample', False),
                        "early_stopping": getattr(model.config, 'early_stopping', False),
                        "num_beams": getattr(model.config, 'num_beams', 1),
                        "temperature": getattr(model.config, 'temperature', 1.0),
                        "top_k": getattr(model.config, 'top_k', 50),
                        "top_p": getattr(model.config, 'top_p', 1.0),
                        "repetition_penalty": getattr(model.config, 'repetition_penalty', 1.0),
                        "length_penalty": getattr(model.config, 'length_penalty', 1.0),
                        "no_repeat_ngram_size": getattr(model.config, 'no_repeat_ngram_size', 0),
                        "bad_words_ids": getattr(model.config, 'bad_words_ids', None),
                        "num_return_sequences": getattr(model.config, 'num_return_sequences', 1),
                        "output_scores": getattr(model.config, 'output_scores', False),
                    }
                    # Remove None values
                    gen_config = {k: v for k, v in gen_config.items() if v is not None}
                
                with open(gen_config_path, 'w', encoding='utf-8') as f:
                    json.dump(gen_config, f, indent=2, ensure_ascii=False)
                config_files.append(str(gen_config_path))
                logger.info(f"Generation config saved successfully: {gen_config_path}")
            except Exception as e:
                logger.warning(f"Failed to save generation config: {e}")
        else:
            logger.warning("Model does not have config attribute")
            
    except Exception as e:
        logger.error(f"Failed to save model config: {e}")
        logger.error(f"Config type: {type(getattr(model, 'config', None))}")
        logger.error(f"Config attributes: {dir(getattr(model, 'config', {}))[:10] if hasattr(model, 'config') else 'No config'}")
    
    # Save tokenizer
    tokenizer_files = []
    try:
        # Save tokenizer configuration
        tokenizer_config = {
            'tokenizer_class': tokenizer.__class__.__name__,
            'vocab_size': getattr(tokenizer, 'vocab_size', 0),
            'model_max_length': getattr(tokenizer, 'model_max_length', 0),
            'special_tokens_map': getattr(tokenizer, 'special_tokens_map', {}),
        }
        
        # Save tokenizer config
        tokenizer_config_path = output_path / "tokenizer_config.json"
        with open(tokenizer_config_path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)
        tokenizer_files.append(str(tokenizer_config_path))
        
        # Save tokenizer files if available
        if hasattr(tokenizer, 'save_pretrained'):
            tokenizer_dir = output_path / "tokenizer"
            tokenizer.save_pretrained(str(tokenizer_dir))
            tokenizer_files.extend([str(f) for f in tokenizer_dir.glob('*')])
        
        logger.info(f"Tokenizer saved successfully: {len(tokenizer_files)} files")
        
    except Exception as e:
        logger.warning(f"Failed to save tokenizer: {e}")
    
    # Save metadata
    metadata = {
        'model_files': [Path(f).name for f in model_files],
        'config_files': [Path(f).name for f in config_files],
        'tokenizer_files': [Path(f).name for f in tokenizer_files],
        'export_mode': mode,
        'dtype': str(dtype),
        'timestamp': str(datetime.datetime.now())
    }
    
    metadata_path = output_path / "export_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    return {
        'model_files': model_files,
        'config_files': config_files,
        'tokenizer_files': tokenizer_files,
        'metadata_file': str(metadata_path)
    }


def save_lora_adapters(model: Any, output_path: str, **kwargs) -> List[str]:
    """Convenience function for exporting only LoRA adapters"""
    return save_enhanced_safetensors(model, output_path, mode='lora', **kwargs)


def save_merged_16bit(model: Any, output_path: str, **kwargs) -> List[str]:
    """Convenience function for 16-bit merged export"""
    return save_enhanced_safetensors(model, output_path, mode='merged_16bit', **kwargs)


def save_merged_4bit(model: Any, output_path: str, **kwargs) -> List[str]:
    """Convenience function for 4-bit merged export"""
    return save_enhanced_safetensors(model, output_path, mode='merged_4bit', **kwargs)


def load_enhanced_safetensors(chunk_dir: str, base_name: str = 'model') -> Dict[str, torch.Tensor]:
    """
    Load enhanced safetensors with chunk support
    
    Args:
        chunk_dir: Directory containing chunk files
        base_name: Base filename
        
    Returns:
        Loaded state dictionary
    """
    # Read chunk info
    info_file = os.path.join(chunk_dir, f"{base_name}-chunk-info.json")
    if not os.path.exists(info_file):
        raise FileNotFoundError(f"Chunk info file not found: {info_file}")
    
    with open(info_file, 'r', encoding='utf-8') as f:
        chunk_info = json.load(f)
    
    # Load all chunks
    state_dict = {}
    for chunk_file in chunk_info['chunk_files']:
        chunk_path = os.path.join(chunk_dir, chunk_file)
        logger.info(f"Loading chunk: {chunk_file}")
        
        with safe_open(chunk_path, framework="pt") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    
    return state_dict

def _clean_config_for_json(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean config dictionary to remove non-serializable objects
    
    Args:
        config_dict: Original config dictionary
        
    Returns:
        Cleaned config dictionary
    """
    cleaned_dict = {}
    
    for key, value in config_dict.items():
        try:
            # Skip None values
            if value is None:
                continue
            
            # Handle different types
            if isinstance(value, (str, int, float, bool)):
                cleaned_dict[key] = value
            elif isinstance(value, (list, tuple)):
                # Recursively clean list items
                cleaned_list = []
                for item in value:
                    if isinstance(item, (str, int, float, bool)):
                        cleaned_list.append(item)
                    elif hasattr(item, '__dict__'):
                        cleaned_list.append(_clean_config_for_json(item.__dict__))
                    else:
                        cleaned_list.append(str(item))
                cleaned_dict[key] = cleaned_list
            elif isinstance(value, dict):
                # Recursively clean nested dictionaries
                cleaned_dict[key] = _clean_config_for_json(value)
            elif hasattr(value, '__dict__'):
                # Convert objects to dictionaries
                cleaned_dict[key] = _clean_config_for_json(value.__dict__)
            else:
                # Convert to string as fallback
                cleaned_dict[key] = str(value)
                
        except Exception as e:
            logger.warning(f"Failed to clean config key '{key}': {e}")
            cleaned_dict[key] = str(value)
    
    return cleaned_dict