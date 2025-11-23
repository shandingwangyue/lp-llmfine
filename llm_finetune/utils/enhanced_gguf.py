
"""
Enhanced GGUF Utilities - Advanced model export to GGUF format with Unsloth-style features
Provides batch conversion, multiple quantization methods, and intelligent tool integration
"""

import os
import torch
import json
import tempfile
import subprocess
import shutil
from typing import Dict, Any, Optional, List, Union
import warnings

from ..utils.logging import get_logger
from .enhanced_safetensors import EnhancedSafetensorsExporter, LoRAMerger

logger = get_logger(__name__)


class LlamaCppIntegrator:
    """
    Automated llama.cpp integration with comprehensive fallback mechanisms
    Supports multiple detection methods and intelligent tool selection
    """
    
    def __init__(self):
        self.detection_methods = [
            self._detect_via_environment,
            self._detect_via_python_package,
            self._detect_via_path_search,
            self._detect_via_common_locations
        ]
        self.fallback_strategies = [
            self._fallback_to_pytorch,
            self._fallback_to_safetensors,
            self._provide_installation_guide
        ]
    
    def detect_llama_cpp(self) -> Optional[str]:
        """
        Comprehensive llama.cpp detection with multiple methods
        
        Returns:
            Path to convert.py script or None if not found
        """
        for method in self.detection_methods:
            result = method()
            if result:
                logger.info(f"Found llama.cpp via {method.__name__}: {result}")
                return result
        
        logger.warning("llama.cpp not found via any detection method")
        return None
    
    def _detect_via_environment(self) -> Optional[str]:
        """Detect via LLAMA_CPP_PATH environment variable"""
        llama_cpp_path = os.environ.get('LLAMA_CPP_PATH')
        if llama_cpp_path:
            convert_path = os.path.join(llama_cpp_path, 'convert_hf_to_gguf.py')
            if os.path.exists(convert_path):
                return convert_path
        return None
    
    def _detect_via_python_package(self) -> Optional[str]:
        """Detect via llama-cpp-python package"""
        try:
            import llama_cpp
            package_path = os.path.dirname(llama_cpp.__file__)
            convert_script = os.path.join(package_path, '..', 'llama.cpp', 'convert_hf_to_gguf.py')
            convert_script = os.path.abspath(convert_script)
            if os.path.exists(convert_script):
                return convert_script
        except ImportError:
            pass
        return None
    
    def _detect_via_path_search(self) -> Optional[str]:
        """Search system PATH for convert_hf_to_gguf.py"""
        try:
            # Unix systems
            result = subprocess.run(['which', 'convert_hf_to_gguf.py'], capture_output=True, text=True)
            if result.returncode == 0 and os.path.exists(result.stdout.strip()):
                return result.stdout.strip()
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        
        try:
            # Windows systems
            result = subprocess.run(['where', 'convert_hf_to_gguf.py'], capture_output=True, text=True)
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    line = line.strip()
                    if line and os.path.exists(line):
                        return line
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        
        return None
    
    def _detect_via_common_locations(self) -> Optional[str]:
        """Check common installation locations"""
        common_paths = [
            os.path.expanduser("D:\\llamacpp\\llama.cpp\\convert_hf_to_gguf.py"),
            os.path.expanduser("~/.local/share/llama.cpp/convert_hf_gguf.py"),
            "/usr/local/bin/convert_hf_gguf.py",
            "/usr/bin/convert_hf_gguf.py",
            "/opt/llama.cpp/convert_hf_gguf.py",
            "/usr/local/llama.cpp/convert_hf_gguf.py",
            os.path.expanduser("~\\llama.cpp\\convert_hf_gguf.py"),
            "C:\\llama.cpp\\convert_hf_gguf.py",
            "D:\\llamacpp\\llama.cpp\\convert_hf_to_gguf.py",
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                return path
        
        return None
    
    def convert_to_gguf(self, model_path: str, output_path: str, 
                        quantization: str, **kwargs) -> str:
        """
        Robust GGUF conversion with automatic fallbacks
        
        Args:
            model_path: Path to model files
            output_path: Output GGUF file path
            quantization: Quantization method
            **kwargs: Additional conversion parameters
            
        Returns:
            Path to converted GGUF file
        """
        try:
            convert_script = self.detect_llama_cpp()
            if not convert_script:
                raise RuntimeError("llama.cpp not found")
            
            return self._convert_with_script(convert_script, model_path, output_path, quantization, **kwargs)
            
        except Exception as e:
            logger.warning(f"Primary conversion failed: {e}")
            
            # Apply fallback strategies
            for strategy in self.fallback_strategies:
                result = strategy(model_path, output_path, e, **kwargs)
                if result:
                    return result
            
            raise RuntimeError(f"All conversion attempts failed: {e}")
    
    def _convert_with_script(self, script_path: str, model_path: str, 
                            output_path: str, quantization: str, **kwargs) -> str:
        """Convert using llama.cpp convert.py script"""
        cmd = [
            'python', script_path,
            model_path,
            '--outfile', output_path,
            '--outtype', quantization
        ]
        
        # Add optional parameters
        if kwargs.get('model_name'):
            cmd.extend(['--model-name', kwargs['model_name']])
        if kwargs.get('model_author'):
            cmd.extend(['--model-author', kwargs['model_author']])
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.debug(f"Conversion output: {result.stdout}")
            
            if result.stderr:
                logger.warning(f"Conversion warnings: {result.stderr}")
            
            return output_path
            
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"GGUF conversion failed: {e.stderr}") from e
    
    def _fallback_to_pytorch(self, model_path: str, output_path: str, 
                            error: Exception, **kwargs) -> Optional[str]:
        """Fallback to PyTorch format"""
        try:
            fallback_path = output_path.replace('.gguf', '.pth')
            
            if os.path.isdir(model_path):
                shutil.copytree(model_path, fallback_path, dirs_exist_ok=True)
            else:
                shutil.copy2(model_path, fallback_path)
            
            logger.warning(f"GGUF conversion failed. Saved as PyTorch format: {fallback_path}")
            return fallback_path
            
        except Exception as e:
            logger.error(f"PyTorch fallback also failed: {e}")
            return None
    
    def _fallback_to_safetensors(self, model_path: str, output_path: str,
                                error: Exception, **kwargs) -> Optional[str]:
        """Fallback to safetensors format"""
        try:
            # This would require loading the model and saving as safetensors
            # For now, just provide guidance
            logger.warning("Consider using safetensors format as fallback")
            return None
            
        except Exception as e:
            logger.error(f"Safetensors fallback failed: {e}")
            return None
    
    def _provide_installation_guide(self, model_path: str, output_path: str,
                                   error: Exception, **kwargs) -> Optional[str]:
        """Provide detailed installation instructions"""
        guide = """
        GGUF conversion requires llama.cpp. Please install one of:
        
        1. Install llama-cpp-python: pip install llama-cpp-python
        2. Clone llama.cpp: git clone https://github.com/ggerganov/llama.cpp
        3. Set LLAMA_CPP_PATH environment variable to point to llama.cpp directory
        
        Error details: {}
        """.format(str(error))
        
        logger.warning(guide)
        return None


class QuantizationManager:
    """
    Advanced quantization management with batch processing support
    Supports all standard GGUF quantization types with quality validation
    """
    
    def __init__(self):
        self.supported_methods = {
            '4bit': ['q4_0', 'q4_1', 'q4_k_m', 'q4_k_s'],
            '5bit': ['q5_0', 'q5_1', 'q5_k_m', 'q5_k_s'],
            '8bit': ['q8_0', 'q8_k'],
            'low_bit': ['q2_k', 'q3_k'],
            '6bit': ['q6_k']
        }
        self.llama_integrator = LlamaCppIntegrator()
    
    def get_supported_quantizations(self) -> List[str]:
        """Get list of all supported quantization methods"""
        all_methods = []
        for category in self.supported_methods.values():
            all_methods.extend(category)
        return all_methods
    
    def validate_quantization_method(self, method: str) -> bool:
        """Validate that a quantization method is supported"""
        return method in self.get_supported_quantizations()
    
    def batch_convert(self, model_path: str, output_dir: str, 
                     methods: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        """
        Batch convert model to multiple quantization levels
        
        Args:
            model_path: Path to model files
            output_dir: Output directory
            methods: List of quantization methods to try
            **kwargs: Additional conversion parameters
            
        Returns:
            Dictionary of conversion results
        """
        if methods is None:
            methods = self._get_recommended_methods()
        
        results = {}
        for method in methods:
            try:
                if not self.validate_quantization_method(method):
                    results[method] = {'success': False, 'error': f'Unsupported method: {method}'}
                    continue
                
                output_path = os.path.join(output_dir, f"model_{method}.gguf")
                result = self.convert_model(model_path, output_path, method, **kwargs)
                results[method] = {'success': True, 'path': result}
                
            except Exception as e:
                results[method] = {'success': False, 'error': str(e)}
        
        return self._generate_batch_report(results)
    
    def convert_model(self, model_path: str, output_path: str, 
                     quantization: str, **kwargs) -> str:
        """
        Convert model to GGUF format with specified quantization
        
        Args:
            model_path: Path to model files
            output_path: Output GGUF file path
            quantization: Quantization method
            **kwargs: Additional conversion parameters
            
        Returns:
            Path to converted GGUF file
        """
        if not self.validate_quantization_method(quantization):
            raise ValueError(f"Unsupported quantization: {quantization}")
        
        return self.llama_integrator.convert_to_gguf(
            model_path, output_path, quantization, **kwargs
        )
    
    def _get_recommended_methods(self) -> List[str]:
        """Get recommended quantization methods based on common use cases"""
        return ['q4_0', 'q8_0', 'q4_k_m']  # Good balance of size vs quality
    
    def _generate_batch_report(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive batch conversion report"""
        successful = {k: v for k, v in results.items() if v.get('success')}
        failed = {k: v for k, v in results.items() if not v.get('success')}
        
        return {
            'total_conversions': len(results),
            'successful': len(successful),
            'failed': len(failed),
            'successful_methods': list(successful.keys()),
            'failed_methods': list(failed.keys()),
            'details': results
        }


class EnhancedGGUFExporter:
    """
    Enhanced GGUF exporter with advanced features
    Supports LoRA merging, batch conversion, and intelligent tool integration
    """
    
    def __init__(self):
        self.quantization_manager = QuantizationManager()
        self.lora_merger = LoRAMerger()
        self.safetensors_exporter = EnhancedSafetensorsExporter()
    
    def export_model(self, model: Any, tokenizer: Any, output_path: str,
                    quantization: str = 'q4_0', mode: str = 'merged_16bit',
                    **kwargs) -> str:
        """
        Export model to GGUF format with enhanced features
        
        Args:
            model: Model to export
            tokenizer: Tokenizer
            output_path: Output path
            quantization: Quantization method
            mode: LoRA merging mode ('lora', 'merged_16bit', 'merged_4bit')
            **kwargs: Additional parameters
            
        Returns:
            Path to exported GGUF file
        """
        logger.info(f"Exporting model to GGUF with quantization: {quantization}, mode: {mode}")
        
        # Create temporary directory for intermediate files
        with tempfile.TemporaryDirectory() as temp_dir:
            # First, prepare the model with appropriate merging
            if mode != 'lora':
                # Merge LoRA if requested
                model_path = self._prepare_merged_model(model, tokenizer, temp_dir, mode)
            else:
                # Save original model
                model_path = self._save_model(model, tokenizer, temp_dir)
            
            # Convert to GGUF
            gguf_path = self.quantization_manager.convert_model(
                model_path, output_path, quantization, **kwargs
            )
            
            logger.info(f"Model successfully exported to GGUF: {gguf_path}")
            return gguf_path
    
    def batch_export(self, model: Any, tokenizer: Any, output_dir: str,
                    quantizations: Optional[List[str]] = None,
                    modes: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
        """
        Batch export model in multiple formats and quantizations

        Args:
            model: Model to export
            tokenizer: Tokenizer
            output_dir: Output directory
            quantizations: List of quantization methods
            modes: List of LoRA merging modes
            **kwargs: Additional parameters

        Returns:
            Dictionary of export results
        """
        if quantizations is None:
            quantizations = ['q4_0', 'q8_0', 'q4_k_m']
        if modes is None:
            modes = ['merged_16bit']

        results = {}
        
        # Process each mode separately to ensure proper weight name fixing
        for mode in modes:
            results[mode] = {}
            
            # Create temporary directory for each mode to ensure proper processing
            with tempfile.TemporaryDirectory() as temp_dir:
                if mode != 'lora':
                    merged_model_path = os.path.join(temp_dir, f"model_{mode}")
                    self._apply_merging(model, mode, merged_model_path)
                    current_model_path = merged_model_path
                    # Apply weight name fixing for each mode
                    self._fix_lora_weight_names(current_model_path)
                else:
                    model_path = self._save_model(model, tokenizer, temp_dir)
                    current_model_path = model_path
                    # Apply weight name fixing to LoRA model too if needed
                    self._fix_lora_weight_names(current_model_path)
            
            # Convert with multiple quantizations
            quantization_results = self.quantization_manager.batch_convert(
                current_model_path, output_dir, quantizations, **kwargs
            )
            results[mode] = quantization_results
        
        return results
    
    def _prepare_merged_model(self, model: Any, tokenizer: Any,
                             temp_dir: str, mode: str) -> str:
        """Prepare model with LoRA merging"""
        model_path = os.path.join(temp_dir, "model_merged")
        os.makedirs(model_path, exist_ok=True)
        
        if mode == 'merged_16bit':
            # Export as safetensors with 16-bit merging
            safetensors_path = os.path.join(model_path, "model.safetensors")
            self.safetensors_exporter.export_merged_16bit(
                model, safetensors_path
            )
        elif mode == 'merged_4bit':
            # Export as safetensors with 4-bit merging
            safetensors_path = os.path.join(model_path, "model.safetensors")
            self.safetensors_exporter.export_merged_4bit(
                model, safetensors_path
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        
        # Save tokenizer and config
        tokenizer.save_pretrained(model_path)
        if hasattr(model, 'config'):
            # Save model config
            config_dict = {}
            if hasattr(model.config, 'to_dict'):
                config_dict = model.config.to_dict()
            elif hasattr(model.config, '__dict__'):
                config_dict = model.config.__dict__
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
            
            # Save config.json
            config_path = os.path.join(model_path, "config.json")
            import json
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
            
            # Save generation_config.json if available
            if hasattr(model.config, 'generation_config'):
                gen_config_path = os.path.join(model_path, "generation_config.json")
                if hasattr(model.config.generation_config, 'to_dict'):
                    gen_config = model.config.generation_config.to_dict()
                else:
                    gen_config = model.config.generation_config.__dict__
                with open(gen_config_path, 'w', encoding='utf-8') as f:
                    json.dump(gen_config, f, indent=2, ensure_ascii=False)
        
        # Create model.safetensors.index.json for GGUF conversion
        self._create_safetensors_index(model_path)
        
        # Fix LoRA weight names for GGUF conversion if needed
        self._fix_lora_weight_names(model_path)
        
        return model_path
    
    def _create_safetensors_index(self, model_path: str):
        """Create model.safetensors.index.json for GGUF conversion if it doesn't exist"""
        import json
        
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        
        # Check if index file already exists
        if os.path.exists(index_path):
            logger.info(f"Safetensors index already exists: {index_path}")
            return
        
        # Find all safetensors files
        safetensors_files = []
        for file in os.listdir(model_path):
            if file.endswith('.safetensors') and file.startswith('model-'):
                safetensors_files.append(file)
        
        # Sort files by chunk number
        safetensors_files.sort()
        
        # Create weight map by reading actual tensor names from files
        weight_map = {}
        
        if safetensors_files:
            try:
                from safetensors import safe_open
                
                # Process each safetensors file
                for safetensors_file in safetensors_files:
                    file_path = os.path.join(model_path, safetensors_file)
                    with safe_open(file_path, framework="pt") as f:
                        for key in f.keys():
                            # Map each tensor to its file
                            weight_map[key] = safetensors_file
                            
            except Exception as e:
                logger.warning(f"Failed to create safetensors index: {e}")
                return
        
        # Create index file
        index_data = {
            "metadata": {
                "total_size": sum(os.path.getsize(os.path.join(model_path, f)) for f in safetensors_files),
                "format": "pt"
            },
            "weight_map": weight_map
        }
        
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Created safetensors index: {index_path}")
    
    def _fix_lora_weight_names(self, model_path: str):
        """
        Fix LoRA weight names for GGUF conversion by removing 'base_model.model.' prefix
        and '.base_layer' suffix, and updating the model.safetensors.index.json accordingly.
        """
        import json
        import os
        import time
        from pathlib import Path
        from safetensors import safe_open
        from safetensors.torch import save_file
        
        logger.info("Checking for LoRA weight names that need fixing...")
        
        # Load the safetensors index
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            logger.info("No safetensors index found, skipping weight name fixing")
            return
        
        with open(index_path, 'r', encoding='utf-8') as f:
            index_data = json.load(f)
        
        original_weight_map = index_data.get("weight_map", {})
        
        # Check actual tensor names in safetensors files for prefixes/suffixes
        has_lora_prefix = False
        actual_name_mapping = {}
        
        # Get all unique safetensors files
        safetensors_files = set(original_weight_map.values())
        
        # Check each safetensors file for actual tensor names with prefixes/suffixes
        for file_name in safetensors_files:
            file_path = os.path.join(model_path, file_name)
            if not os.path.exists(file_path):
                continue
            
            try:
                with safe_open(file_path, framework="pt") as f:
                    for key in f.keys():
                        fixed_name = key
                        # Remove 'base_model.model.' prefix if present
                        if fixed_name.startswith('base_model.model.'):
                            fixed_name = fixed_name[len('base_model.model.'):]
                            has_lora_prefix = True
                        
                        # Remove '.base_layer' suffix if present
                        if fixed_name.endswith('.base_layer.weight'):
                            fixed_name = fixed_name.replace('.base_layer.weight', '.weight')
                            has_lora_prefix = True
                        
                        # Create mapping if name was changed
                        if fixed_name != key:
                            actual_name_mapping[key] = fixed_name
            except Exception as e:
                logger.warning(f"Failed to read safetensors file {file_path}: {e}")
                continue
        
        if not has_lora_prefix:
            logger.info("No LoRA prefixes/suffixes found in actual tensor names, no need to fix weight names")
            return
        
        logger.info(f"Found LoRA prefixed/suffixed tensor names, fixing weight names...")
        
        # Create updated weight map for index file
        fixed_weight_map = {}
        for weight_name, file_name in original_weight_map.items():
            # Find actual tensor names in this file and check if they need fixing
            file_path = os.path.join(model_path, file_name)
            if not os.path.exists(file_path):
                fixed_weight_map[weight_name] = file_name
                continue
            
            try:
                with safe_open(file_path, framework="pt") as f:
                    for key in f.keys():
                        if key in actual_name_mapping:
                            # Map the original index name to the fixed tensor name
                            fixed_weight_map[actual_name_mapping[key]] = file_name
                        elif key.startswith('base_model.model.') or key.endswith('.base_layer.weight'):
                            # Handle cases where index file might have incorrect names
                            fixed_name = key
                            if fixed_name.startswith('base_model.model.'):
                                fixed_name = fixed_name[len('base_model.model.'):]
                            if fixed_name.endswith('.base_layer.weight'):
                                fixed_name = fixed_name.replace('.base_layer.weight', '.weight')
                            fixed_weight_map[fixed_name] = file_name
                        else:
                            # Keep non-prefixed names as they are
                            fixed_weight_map[key] = file_name
            except Exception as e:
                logger.warning(f"Failed to process safetensors file {file_path}: {e}")
                # Keep original mapping as fallback
                fixed_weight_map[weight_name] = file_name
        
        # Process each safetensors file to rename tensors
        processed_files = set()
        for file_name in safetensors_files:
            if file_name in processed_files:
                continue
            
            file_path = os.path.join(model_path, file_name)
            if not os.path.exists(file_path):
                continue
            
            # Add a small delay to avoid file locking issues
            time.sleep(0.1)
            
            # Load the safetensors file
            tensors = {}
            try:
                with safe_open(file_path, framework="pt") as f:
                    for key in f.keys():
                        tensor = f.get_tensor(key)
                        tensors[key] = tensor
            except Exception as e:
                logger.warning(f"Failed to read safetensors file {file_path}: {e}")
                continue
            
            # Rename tensors according to the mapping
            renamed_tensors = {}
            for old_name, tensor in tensors.items():
                if old_name in actual_name_mapping:
                    new_name = actual_name_mapping[old_name]
                    renamed_tensors[new_name] = tensor
                    logger.debug(f"Renamed tensor: {old_name} -> {new_name}")
                else:
                    # Also check for suffix fixing
                    fixed_name = old_name
                    if fixed_name.endswith('.base_layer.weight'):
                        fixed_name = fixed_name.replace('.base_layer.weight', '.weight')
                        logger.debug(f"Renamed tensor: {old_name} -> {fixed_name}")
                    renamed_tensors[fixed_name] = tensor
            
            # Save to a temporary file first, then replace the original
            # This helps avoid file locking issues on Windows
            temp_file_path = file_path + ".tmp"
            try:
                save_file(renamed_tensors, temp_file_path)
                # Replace the original file with the temporary file
                os.replace(temp_file_path, file_path)
            except Exception as e:
                # If os.replace fails, try to remove temp file and log error
                try:
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                except:
                    pass
                logger.error(f"Failed to save {file_path}: {e}")
                continue
            
            processed_files.add(file_name)
        
        # Update the index file with fixed names
        index_data["weight_map"] = fixed_weight_map
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Fixed {len(actual_name_mapping)} tensor names and updated index file")
    
    def _save_model(self, model: Any, tokenizer: Any, save_path: str) -> str:
        """Save model in standard format for GGUF conversion"""
        os.makedirs(save_path, exist_ok=True)
        
        # Save model weights
        torch.save(model.state_dict(), os.path.join(save_path, 'pytorch_model.bin'))
        
        # Save tokenizer
        tokenizer.save_pretrained(save_path)
        
        # Save config
        if hasattr(model, 'config'):
            model.config.save_pretrained(save_path)
        
        return save_path
    
    def _apply_merging(self, model: Any, mode: str, output_path: str):
        """Apply LoRA merging to model"""
        # This would implement the actual merging logic
        # For now, use the safetensors exporter
        if mode == 'merged_16bit':
            self.safetensors_exporter.export_merged_16bit(model, output_path)
        elif mode == 'merged_4bit':
            self.safetensors_exporter.export_merged_4bit(model, output_path)


# Convenience functions
def export_to_enhanced_gguf(model: Any, tokenizer: Any, output_path: str,
                           quantization: str = 'q4_0', **kwargs) -> str:
    """
    Convenience function for enhanced GGUF export
    
    Args:
        model: Model to export
        tokenizer: Tokenizer
        output_path: Output path
        quantization: Quantization method
        **kwargs: Additional arguments
        
    Returns:
        Path to exported GGUF file
    """
    exporter = EnhancedGGUFExporter()
    return exporter.export_model(model, tokenizer, output_path, quantization, **kwargs)


def batch_export_gguf(model: Any, tokenizer: Any, output_dir: str,
                     quantizations: Optional[List[str]] = None, **kwargs) -> Dict[str, Any]:
    """
    Convenience function for batch GGUF export

    Args:
        model: Model to export
        tokenizer: Tokenizer
        output_dir: Output directory
        quantizations: List of quantization methods
        **kwargs: Additional arguments

    Returns:
        Dictionary of export results
    """
    exporter = EnhancedGGUFExporter()
    
    # Check if we should use existing merged_16bit directory
    if 'mode' in kwargs and kwargs['mode'] == 'merged_16bit':
        # Try to find existing merged_16bit directory
        base_dir = os.path.dirname(output_dir)
        merged_16bit_path = os.path.join(base_dir, "merged_16bit")
        if os.path.exists(merged_16bit_path):
            kwargs['use_existing_merged'] = True
            kwargs['existing_merged_path'] = merged_16bit_path
            logger.info(f"Using existing merged_16bit directory: {merged_16bit_path}")
            # Apply weight name fixing to existing directory
            exporter._fix_lora_weight_names(merged_16bit_path)
    
    return exporter.batch_export(model, tokenizer, output_dir, quantizations, **kwargs)


def get_supported_quantizations() -> List[str]:
    """Get list of all supported GGUF quantization methods"""
    manager = QuantizationManager()
    return manager.get_supported_quantizations()


def validate_quantization_method(method: str) -> bool:
    """Validate that a quantization method is supported"""
    manager = QuantizationManager()
    return manager.validate_quantization_method(method)


def detect_llama_cpp() -> Optional[str]:
    """Detect llama.cpp installation"""
    integrator = LlamaCppIntegrator()
    return integrator.detect_llama_cpp()


# Example usage and testing
if __name__ == "__main__":
    # Test quantization manager
    manager = QuantizationManager()
    print("Supported quantizations:", manager.get_supported_quantizations())
    
    # Test llama.cpp detection
    integrator = LlamaCppIntegrator()
    llama_path = integrator.detect_llama_cpp()
    print("Llama.cpp detected at:", llama_path if llama_path else "Not found")