"""
2D Quantization Model - Enhanced CUDA Memory Management

This module enhances CUDA memory management, including:

1. Automatic memory cleanup and monitoring
2. Memory usage detection and automatic cleanup
3. Convenient utility functions
4. **New**: Feature to recalculate scale factors per epoch

🚀 Quick usage:

# Quickly clean up CUDA cache anywhere
quick_cuda_cleanup("After training")

# Monitor memory usage
monitor_cuda_memory("Before validation")

# Use within the model
model.cleanup_and_monitor("Key checkpoint")
model._auto_cleanup_if_memory_high(0.8, "Memory check")

🔧 Per-epoch scale recalculation feature:

# Enable in config file
config = {
    "use_scale": True,
    "recalc_scale_per_epoch": True,  # Enable recalculation of scale per epoch
    "smooth_alpha": 0.5,
    # ... other configurations
}

# Control dynamically in code
model.set_recalc_scale_per_epoch(True)  # Enable
model.set_recalc_scale_per_epoch(False) # Disable

# Manually trigger recalculation (usually not needed, training loop will call automatically)
model.recalculate_scale_per_epoch(current_epoch)

# Check status
status = model.get_scale_recalc_status()
print(f"Enabled: {status['enabled_layers']}/{status['total_layers']} layers")

📊 Memory management strategy:
- Before training: 70% threshold auto cleanup
- During validation: 75% threshold auto cleanup
- Key checkpoints: Forced cleanup + monitoring
- Every 100 training iterations: Memory monitoring
- Every 5 validation samples: Auto cleanup check

⚙️ Configurable parameters:
- threshold_ratio: Memory usage threshold
- verbose: Whether to print detailed information
- log_level: Log level (info/debug/warning)
- recalc_scale_per_epoch: Whether to recalculate scale per epoch
"""

from functools import partial
import os
import time
import numpy as np
import torch
from collections import OrderedDict
from copy import deepcopy
from torch.nn.parallel import DataParallel, DistributedDataParallel
import torch.optim

from basicsr.models import lr_scheduler as lr_scheduler
from basicsr.utils.dist_util import master_only
from basicsr.archs import build_network
from basicsr.losses import build_loss
import torch.nn as nn
from torch.nn import Module
from torch import Tensor
from basicsr.utils.registry import MODEL_REGISTRY

from basicsr.archs.quant_arch import (
    QuantConv2d,
    QuantLinear,
    QuantLinearQKV,
    FakeQuantizerAct,
    FakeQuantizerBase,
    set_quant_state,
    enable_replace_w_for_model,
)
from basicsr.archs.swinir_arch import SwinTransformerBlock, RSTB
from basicsr.archs.hat_arch import HAB, RHAG, OCAB, Mlp, WindowAttention
from tqdm import tqdm
from basicsr.utils import get_root_logger, imwrite, tensor2img
from os import path as osp
from basicsr.metrics import calculate_metric
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
import functools
from torch.optim import Adam
from torchvision.transforms import Resize
import cv2
import gc


def quick_cuda_cleanup(tag="", verbose=True):
    """
    Fast CUDA cache cleanup utility function, can be called anywhere
    
    Args:
        tag (str): Tag to identify the cleanup location
        verbose (bool): Whether to print cleanup information
    """
    if not torch.cuda.is_available():
        return
        
    # Record memory status before cleanup
    if verbose:
        before_allocated = torch.cuda.memory_allocated()
        before_reserved = torch.cuda.memory_reserved()
    
    # Perform cleanup
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    
    # Record memory status after cleanup
    if verbose:
        after_allocated = torch.cuda.memory_allocated()
        after_reserved = torch.cuda.memory_reserved()
        
        freed_allocated = before_allocated - after_allocated
        freed_reserved = before_reserved - after_reserved
        
        print(f"🧹 CUDA cleanup complete [{tag}] - "
              f"Freed allocated memory: {freed_allocated/(1024**3):.2f}GB, "
              f"Freed reserved memory: {freed_reserved/(1024**3):.2f}GB")


def monitor_cuda_memory(tag="", return_info=False):
    """
    Fast CUDA memory monitoring utility function
    
    Args:
        tag (str): Tag to identify the monitoring location
        return_info (bool): Whether to return memory information dictionary
    
    Returns:
        dict: If return_info=True, returns memory information dictionary
    """
    if not torch.cuda.is_available():
        return None if return_info else None
        
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    total_memory = torch.cuda.get_device_properties(device).total_memory
    
    # Convert to GB
    allocated_gb = allocated / (1024**3)
    reserved_gb = reserved / (1024**3)
    total_gb = total_memory / (1024**3)
    usage_ratio = allocated / total_memory
    
    memory_info = {
        'allocated_gb': allocated_gb,
        'reserved_gb': reserved_gb,
        'total_gb': total_gb,
        'usage_ratio': usage_ratio
    }
    
    print(f"📊 CUDA memory status [{tag}] - "
          f"Allocated: {allocated_gb:.2f}GB ({usage_ratio:.1%}), "
          f"Reserved: {reserved_gb:.2f}GB, "
          f"Total memory: {total_gb:.2f}GB")
    
    return memory_info if return_info else None


@MODEL_REGISTRY.register()
class TDQuantModel:
    def __init__(self, opt):
        self.opt = opt
        self.logger = get_root_logger()
        self.device = torch.device("cuda" if opt["num_gpu"] != 0 else "cpu")
        self.is_train = opt["is_train"]
        self.schedulers = []  # contains all the scheduler
        self.optimizers = []  # contains all the optim
        # Weight replacement related configuration
        self.enable_replace_w = self.opt.get("enable_replace_w", True)
        self.replace_w_coe = self.opt.get("replace_w_coe", 20000)
        
        self.net_F = build_network(opt["network_Q"])  # FP model
        self.load_network(
            self.net_F,
            self.opt["pathFP"]["pretrain_network_FP"],
            self.opt["pathFP"]["strict_load_FP"],
            "params",
        )
        self.net_F = self.net_F.to(self.device).eval()

        self.net_Q = build_network(opt["network_Q"])  # FP model
        self.load_network(
            self.net_Q,
            self.opt["pathFP"]["pretrain_network_FP"],
            self.opt["pathFP"]["strict_load_FP"],
            "params",
        )

        self.build_quantized_network()  # Quantized model self.net_Q
        self.net_Q = self.net_Q.to(self.device)

        # Timely cleanup of memory during initialization
        self._force_cleanup_cuda_cache()
        
        if self.opt["path"]["pretrain_network_Q"] != None:
            self.load_network(
                self.net_Q,
                self.opt["path"]["pretrain_network_Q"],
                self.opt["path"]["strict_load_Q"],
                "params",
            )
            for name, module in self.net_Q.named_modules():
                if isinstance(module, FakeQuantizerBase):
                    module: FakeQuantizerBase
                    module.calibrated = True
            if self.opt.get("quant_conv", False):
                for name, module in self.net_Q.named_modules():
                    if isinstance(module, RSTB):
                        c: QuantConv2d = module.conv
                        c.input_quantizer.calibrated = True
                        c.input_quantizer.dynamic = True

                        c.weight_quantizer.calibrated = False

            self.be_ready_for_calibration()
            self.calibration_with_replace_w()
        else:
            self.be_ready_for_calibration()
            self.calibration_with_replace_w()

        if self.is_train:
            self.init_training_settings()

    def _force_cleanup_cuda_cache(self):
        """Force cleanup of CUDA cache and Python garbage collection"""
        if torch.cuda.is_available():
            # Synchronize all CUDA streams
            torch.cuda.synchronize()
            # Empty cache
            torch.cuda.empty_cache()
            # Clear memory pool if available
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()
        # Python garbage collection
        gc.collect()
        
    def _cleanup_tensors_and_cache(self, *tensors):
        """Cleanup specified tensors and force CUDA cache recycling"""
        for tensor in tensors:
            if tensor is not None:
                if hasattr(tensor, 'data'):
                    del tensor
        # Force cleanup of cache
        self._force_cleanup_cuda_cache()

    def _monitor_cuda_memory(self, tag="", log_level="info"):
        """Monitor CUDA memory usage
        
        Args:
            tag (str): Tag to identify the current monitoring point
            log_level (str): Log level ('info', 'debug', 'warning')
        """
        if not torch.cuda.is_available():
            return
            
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        max_allocated = torch.cuda.max_memory_allocated(device)
        max_reserved = torch.cuda.max_memory_reserved(device)
        
        # Convert to more readable units
        def format_bytes(bytes_val):
            for unit in ['B', 'KB', 'MB', 'GB']:
                if bytes_val < 1024.0:
                    return f"{bytes_val:.2f}{unit}"
                bytes_val /= 1024.0
            return f"{bytes_val:.2f}TB"
        
        # memory_info = (
        #     f"CUDA memory monitoring [{tag}] - "
        #     f"Allocated: {format_bytes(allocated)} | "
        #     f"Reserved: {format_bytes(reserved)} | "
        #     f"Peak allocated: {format_bytes(max_allocated)} | "
        #     f"Peak reserved: {format_bytes(max_reserved)}"
        # )
        
        # if log_level == "debug":
        #     self.logger.debug(memory_info)
        # elif log_level == "warning":
        #     self.logger.warning(memory_info)
        # else:
        #     self.logger.info(memory_info)
    
    def _auto_cleanup_if_memory_high(self, threshold_ratio=0.8, tag=""):
        """If memory usage is too high, automatically clean up
        
        Args:
            threshold_ratio (float): Memory usage threshold, above which cleanup is performed
            tag (str): Tag to identify the current checkpoint
        """
        if not torch.cuda.is_available():
            return False
            
        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device)
        total_memory = torch.cuda.get_device_properties(device).total_memory
        usage_ratio = allocated / total_memory
        
        if usage_ratio > threshold_ratio:
            self.logger.warning(f"Memory usage too high [{tag}]: {usage_ratio:.2%}, starting automatic cleanup...")
            self._force_cleanup_cuda_cache()
            
            # Check cleanup effectiveness again
            new_allocated = torch.cuda.memory_allocated(device)
            new_usage_ratio = new_allocated / total_memory
            freed_memory = allocated - new_allocated
            
            self.logger.info(
                f"Memory cleanup completed [{tag}]: "
                f"Usage reduced from {usage_ratio:.2%} to {new_usage_ratio:.2%}, "
                f"released {freed_memory / (1024**3):.2f}GB"
            )
            return True
        
        return False

    def be_ready_for_calibration(self):
        """Prepare calibration data"""
        self.cali_data = torch.load(self.opt["cali_data"])

    def calibration(self):
        """Original calibration method, now replaced by calibration_with_replace_w"""
        lq = self.cali_data["lq"].to(self.device)
        with torch.no_grad():
            _ = self.net_Q(lq)
            del _
            torch.cuda.empty_cache()
        del self.cali_data

    def calibration_with_replace_w(self):
        """Integrated calibration process with weight replacement"""
        self.logger.info("Starting calibration process...")
        self._monitor_cuda_memory("Before calibration")
        
        lq = self.cali_data["lq"].to(self.device)
        
        if self.enable_replace_w:
            self.logger.info("=" * 60)
            self.logger.info("Weight replacement algorithm started")
            
            # Step 1: Collect full-precision activation values
            print("Step 1: Collect full-precision activation values")
            self.logger.info("Step 1: Collect full-precision activation values")
            self.collect_fp_activations_for_replace_w(lq)
            # Clean up memory
            self._force_cleanup_cuda_cache()
            self._monitor_cuda_memory("After collecting activation values")
            
            # Step 2: Apply weight replacement algorithm
            print("Step 2: Apply weight replacement algorithm")
            self.logger.info("Step 2: Apply weight replacement algorithm")
            self.apply_weight_replacement()
            # Clean up memory
            self._force_cleanup_cuda_cache()
            self._monitor_cuda_memory("After weight replacement")
            
            # Step 3: Activate quantization calibration
            print("Step 3: Activate quantization calibration")
            self.logger.info("Step 3: Activate quantization calibration")
            self.calibrate_activation_quantizers(lq)
            # Clean up memory
            self._force_cleanup_cuda_cache()
            self._monitor_cuda_memory("After activation calibration")
            
            # Step 4: Enable full quantization
            print("Step 4: Enable full quantization")
            self.logger.info("Step 4: Enable full quantization")
            set_quant_state(self.net_Q, input_quant=True, weight_quant=True)
            
            self.logger.info("Weight replacement algorithm completed")
            self.logger.info("=" * 60)
        else:
            # Original calibration process
            self.logger.info("Using original calibration process")
            with torch.no_grad():
                _ = self.net_Q(lq)
                del _
                self._force_cleanup_cuda_cache()
        
        # Clean up calibration data
        del self.cali_data
        del lq
        self._force_cleanup_cuda_cache()
        self._monitor_cuda_memory("After calibration")

    def collect_fp_activations_for_replace_w(self, calib_data):
        """Collect full-precision activation values for weight replacement"""
        # Set to full-precision mode
        set_quant_state(self.net_Q, input_quant=False, weight_quant=False)
        
        # Enable weight replacement functionality
        enable_replace_w_for_model(self.net_Q, enable=True, coe=self.replace_w_coe)
        
        # Forward propagation to collect activation values
        with torch.no_grad():
            _ = self.net_Q(calib_data)
            del _
            self._force_cleanup_cuda_cache()
        
        self.logger.info("Full-precision activation values collected")

    def apply_weight_replacement(self):
        """Apply weight replacement to all quantized layers in the model"""
        # Set activation quantization on, weight quantization off
        set_quant_state(self.net_Q, input_quant=True, weight_quant=False)
        
        replaced_count = 0
        total_quant_layers = 0
        
        # Count total number of quantized layers
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                total_quant_layers += 1
            elif isinstance(module, QuantLinearQKV):
                total_quant_layers += 3  # q, k, v
        
        self.logger.info(f"Detected {total_quant_layers} quantized layers")
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                if hasattr(module, 'apply_weight_replacement') and not module.weight_replaced:
                    # self.logger.info(f"[{replaced_count+1}/{total_quant_layers}] Applying weight replacement algorithm to {name}")
                    module.apply_weight_replacement(name)
                    replaced_count += 1
                elif hasattr(module, 'weight_replaced') and module.weight_replaced:
                    self.logger.info(f"Skipping {name} (weight replacement already completed)")
                else:
                    self.logger.warning(f"Skipping {name} (weight replacement not supported)")
            elif isinstance(module, QuantLinearQKV):
                # Handle QKV separation
                for sub_name, sub_module in [("q", module.q), ("k", module.k), ("v", module.v)]:
                    full_name = f"{name}.{sub_name}"
                    if hasattr(sub_module, 'apply_weight_replacement') and not sub_module.weight_replaced:
                        # self.logger.info(f"[{replaced_count+1}/{total_quant_layers}] Applying weight replacement algorithm to {full_name}")
                        sub_module.apply_weight_replacement(full_name)
                        replaced_count += 1
                    elif hasattr(sub_module, 'weight_replaced') and sub_module.weight_replaced:
                        self.logger.info(f"Skipping {name}.{sub_name} (weight replacement already completed)")
        
        self.logger.info(f"Weight replacement completed, successfully replaced {replaced_count}/{total_quant_layers} layers")
        
        if replaced_count < total_quant_layers:
            self.logger.warning(f"{total_quant_layers - replaced_count} layers failed to complete weight replacement")

    def get_replace_w_status(self):
        """Get weight replacement status information"""
        status = {
            'enabled': self.enable_replace_w,
            'coe': self.replace_w_coe,
            'replaced_layers': [],
            'pending_layers': [],
            'total_layers': 0
        }
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                status['total_layers'] += 1
                if hasattr(module, 'weight_replaced'):
                    if module.weight_replaced:
                        status['replaced_layers'].append(name)
                    else:
                        status['pending_layers'].append(name)
            elif isinstance(module, QuantLinearQKV):
                for sub_name, sub_module in [("q", module.q), ("k", module.k), ("v", module.v)]:
                    full_name = f"{name}.{sub_name}"
                    status['total_layers'] += 1
                    if hasattr(sub_module, 'weight_replaced'):
                        if sub_module.weight_replaced:
                            status['replaced_layers'].append(full_name)
                        else:
                            status['pending_layers'].append(full_name)
        
        return status

    def calibrate_activation_quantizers(self, calib_data):
        """Calibrate activation quantizers"""
        # Set activation quantization on, weight quantization off
        set_quant_state(self.net_Q, input_quant=True, weight_quant=False)
        
        with torch.no_grad():
            _ = self.net_Q(calib_data)
            del _
            self._force_cleanup_cuda_cache()
        
        self.logger.info("Activation quantization calibration completed")

    def apply_erq_quantization(self, w_bits=None, a_bits=None, coe=None):
        """
        Convenient method for ERQ quantization
        
        Args:
            w_bits: Weight bit width, default uses bit from configuration
            a_bits: Activation bit width, default uses bit from configuration  
            coe: Weight replacement regularization coefficient, default uses replace_w_coe from configuration
        """
        if w_bits is None:
            w_bits = self.opt.get("bit", 4)
        if a_bits is None:
            a_bits = self.opt.get("bit", 4)
        if coe is None:
            coe = self.replace_w_coe
            
        self.logger.info(f"Starting ERQ quantization process: w_bits={w_bits}, a_bits={a_bits}, coe={coe}")
        
        # Temporarily enable weight replacement
        original_enable_replace_w = self.enable_replace_w
        original_coe = self.replace_w_coe
        
        self.enable_replace_w = True
        self.replace_w_coe = coe
        
        try:
            # Re-execute calibration process
            if hasattr(self, 'cali_data'):
                lq = self.cali_data["lq"].to(self.device)
            else:
                self.logger.warning("Calibration data not available, please ensure be_ready_for_calibration has been called")
                return
                
            self.calibration_with_replace_w()
            
        finally:
            # Restore original settings
            self.enable_replace_w = original_enable_replace_w
            self.replace_w_coe = original_coe
            
        self.logger.info("ERQ quantization process completed")

    def init_training_settings(self) -> None:
        """Initialize training-related settings"""
        self.net_F.eval()
        self.net_Q.eval()

        # define losses
        train_opt = self.opt["train"]
        # |O_F-O_Q|
        if train_opt.get("pixel_opt"):
            self.cri_pix = build_loss(train_opt["pixel_opt"]).to(self.device)
        else:
            self.cri_pix = None

        # |F_F-F_Q|
        if train_opt.get("feature_loss"):
            self.feature_loss = build_loss(train_opt["feature_loss"]).to(self.device)
        else:
            self.feature_loss = None

        self.setup_optimizers()
        self.setup_schedulers()
        self.build_hooks_on_Q_and_F()

        # Mark that quantization model needs to be evaluated before training
        self._need_pre_training_eval = True

    def setup_optimizers(self) -> None:
        """Set up optimizers for training"""
        from basicsr.archs.quant_arch import QuantLinear, QuantLinearQKV

        logger = get_root_logger()
        train_opt = self.opt["train"]

        optim_bound_params = []
        optim_scale_params = []

        # Process QuantLinear modules
        for name, module in self.net_Q.named_modules():
            if isinstance(module, QuantLinear):
                for param_name, param in module.named_parameters():
                    if param_name.endswith("bound"):
                        optim_bound_params.append(param)
                    elif (
                        param_name == "alpha"
                        and hasattr(module, "use_scale")
                        and module.use_scale
                    ):
                        optim_scale_params.append(param)

            elif isinstance(module, QuantLinearQKV):
                # Process q, k, v submodules in QuantLinearQKV
                for sub_module_name in ["q", "k", "v"]:
                    sub_module = getattr(module, sub_module_name)
                    for param_name, param in sub_module.named_parameters():
                        if param_name.endswith("bound"):
                            optim_bound_params.append(param)
                        elif (
                            param_name == "alpha"
                            and hasattr(sub_module, "use_scale")
                            and sub_module.use_scale
                        ):
                            optim_scale_params.append(param)

        # Process activation functions
        for name, module in self.quant_act.items():
            for param_name, param in module.named_parameters():
                if param_name.endswith("bound"):
                    optim_bound_params.append(param)
                elif (
                    param_name == "alpha"
                    and hasattr(module, "use_scale")
                    and module.use_scale
                ):
                    optim_scale_params.append(param)

        # If convolution quantization is enabled, process convolution layers
        if self.opt.get("quant_conv", False):
            from basicsr.archs.quant_arch import QuantConv2d

            for name, module in self.net_Q.named_modules():
                if isinstance(module, QuantConv2d):
                    for param_name, param in module.named_parameters():
                        if param_name.endswith("bound"):
                            optim_bound_params.append(param)
                        elif (
                            param_name == "alpha"
                            and hasattr(module, "use_scale")
                            and module.use_scale
                        ):
                            optim_scale_params.append(param)

        # Print parameter count statistics
        print(f"Bound parameters count: {len(optim_bound_params)}")
        print(f"Scale parameters count: {len(optim_scale_params)}")

        # If all quantized parameters need to be merged
        optim_quant_params = optim_bound_params + optim_scale_params

        if train_opt.get("optim_bound", False):
            logger.info(
                f"optim_bound is built with {len(optim_bound_params)} parameters (including scale parameters)"
            )
            optim_bound_type = train_opt["optim_bound"].pop("type")
            self.optimizer_bound = self.get_optimizer(
                optim_bound_type, optim_quant_params, **train_opt["optim_bound"]
            )
            self.optimizers.append(self.optimizer_bound)

    def build_quantized_network(self):
        """Build quantized network by replacing standard layers with quantized versions"""
        self.quant_linears: dict[str, QuantLinear] = {}
        self.quant_act: dict[str, FakeQuantizerAct] = {}
        if self.opt.get("quant_conv", False):
            self.quant_conv: dict[str, QuantConv2d] = {}

        def replace_linear(linear: QuantLinear, config: dict, qkv: bool = False):
            if qkv:
                q_linear = QuantLinearQKV(config)
            else:
                q_linear = QuantLinear(config)
            q_linear.set_param(linear)
            q_linear.set_quant_flag(True)
            return q_linear

        if self.opt.get("quant_conv", False):

            def replace_conv(conv: QuantConv2d, config: dict):
                q_conv = QuantConv2d(config)
                q_conv.set_param(conv)
                q_conv.set_quant_flag(True)
                return q_conv

        config = {
            "bit": self.opt["bit"],
            "smooth_alpha": self.opt.get("smooth_alpha", 0.5),
            "enable_replace_w": self.enable_replace_w,
            "coe": self.replace_w_coe,
            "use_scale": self.opt["use_scale"],
            "recalc_scale_per_epoch": self.opt.get("recalc_scale_per_epoch", False),
            "verbose_scale_log": self.opt.get("verbose_scale_log", False),
            "enable_stability_check": self.opt.get("enable_stability_check", True),
        }

        for name, module in self.net_Q.named_modules():
            # Process SwinIR's SwinTransformerBlock
            if isinstance(module, SwinTransformerBlock):
                module.attn.qkv = replace_linear(
                    module.attn.qkv, config, qkv=self.opt["quant"]["qkv_separation"]
                )
                module.attn.proj = replace_linear(module.attn.proj, config)
                module.mlp.fc1 = replace_linear(module.mlp.fc1, config)
                module.mlp.fc2 = replace_linear(module.mlp.fc2, config)

                if self.opt["quant"]["qkv_separation"]:
                    self.quant_linears[f"{name}.attn.qkv.q"] = module.attn.qkv.q
                    self.quant_linears[f"{name}.attn.qkv.k"] = module.attn.qkv.k
                    self.quant_linears[f"{name}.attn.qkv.v"] = module.attn.qkv.v
                else:
                    self.quant_linears[f"{name}.attn.qkv"] = module.attn.qkv
                self.quant_linears[f"{name}.attn.proj"] = module.attn.proj
                self.quant_linears[f"{name}.mlp.fc1"] = module.mlp.fc1
                self.quant_linears[f"{name}.mlp.fc2"] = module.mlp.fc2

                module.attn.mymodule_q = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_k = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_v = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_a = FakeQuantizerAct(self.opt["bit"])

                self.quant_act[f"{name}.attn.mymodule_q"] = module.attn.mymodule_q
                self.quant_act[f"{name}.attn.mymodule_k"] = module.attn.mymodule_k
                self.quant_act[f"{name}.attn.mymodule_v"] = module.attn.mymodule_v
                self.quant_act[f"{name}.attn.mymodule_a"] = module.attn.mymodule_a
            
            # Process HAT's HAB (Hybrid Attention Block)
            elif isinstance(module, HAB):
                # Replace linear layers in attention module
                module.attn.qkv = replace_linear(
                    module.attn.qkv, config, qkv=self.opt["quant"]["qkv_separation"]
                )
                module.attn.proj = replace_linear(module.attn.proj, config)
                
                # Replace linear layers in MLP module
                module.mlp.fc1 = replace_linear(module.mlp.fc1, config)
                module.mlp.fc2 = replace_linear(module.mlp.fc2, config)

                # Add quantized linear layers to dictionary
                if self.opt["quant"]["qkv_separation"]:
                    self.quant_linears[f"{name}.attn.qkv.q"] = module.attn.qkv.q
                    self.quant_linears[f"{name}.attn.qkv.k"] = module.attn.qkv.k
                    self.quant_linears[f"{name}.attn.qkv.v"] = module.attn.qkv.v
                else:
                    self.quant_linears[f"{name}.attn.qkv"] = module.attn.qkv
                self.quant_linears[f"{name}.attn.proj"] = module.attn.proj
                self.quant_linears[f"{name}.mlp.fc1"] = module.mlp.fc1
                self.quant_linears[f"{name}.mlp.fc2"] = module.mlp.fc2

                # Add quantization activation functions to attention
                module.attn.mymodule_q = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_k = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_v = FakeQuantizerAct(self.opt["bit"])
                module.attn.mymodule_a = FakeQuantizerAct(self.opt["bit"])

                self.quant_act[f"{name}.attn.mymodule_q"] = module.attn.mymodule_q
                self.quant_act[f"{name}.attn.mymodule_k"] = module.attn.mymodule_k
                self.quant_act[f"{name}.attn.mymodule_v"] = module.attn.mymodule_v
                self.quant_act[f"{name}.attn.mymodule_a"] = module.attn.mymodule_a

            # Process HAT's OCAB (Overlapping Cross-Attention Block)
            elif isinstance(module, OCAB):
                # Replace qkv and proj linear layers
                module.qkv = replace_linear(module.qkv, config)
                module.proj = replace_linear(module.proj, config)
                
                # Replace linear layers in MLP module
                module.mlp.fc1 = replace_linear(module.mlp.fc1, config)
                module.mlp.fc2 = replace_linear(module.mlp.fc2, config)

                # Add quantized linear layers to dictionary
                self.quant_linears[f"{name}.qkv"] = module.qkv
                self.quant_linears[f"{name}.proj"] = module.proj
                self.quant_linears[f"{name}.mlp.fc1"] = module.mlp.fc1
                self.quant_linears[f"{name}.mlp.fc2"] = module.mlp.fc2

            # Process convolution quantization (if enabled)
            if self.opt.get("quant_conv", False):
                if isinstance(module, RSTB):
                    module.conv = replace_conv(module.conv, config)
                    self.quant_conv[f"{name}.conv"] = module.conv

        # If weight replacement is enabled, enable this functionality for all quantized modules
        if self.enable_replace_w:
            self.logger.info(f"Enabling weight replacement functionality for the model, regularization coefficient: {self.replace_w_coe}")
            self._enable_replace_w_for_all_modules()

    def _enable_replace_w_for_all_modules(self):
        """Enable weight replacement functionality for all quantized modules"""
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                if hasattr(module, 'enable_replace_w'):
                    module.enable_replace_w(True)
                    if hasattr(module, 'weight_replacer'):
                        module.weight_replacer.coe = self.replace_w_coe
            elif isinstance(module, QuantLinearQKV):
                if hasattr(module, 'enable_replace_w'):
                    module.enable_replace_w(True)
                # Set weight replacement for QKV submodules
                for sub_module in [module.q, module.k, module.v]:
                    if hasattr(sub_module, 'enable_replace_w'):
                        sub_module.enable_replace_w(True)
                        if hasattr(sub_module, 'weight_replacer'):
                            sub_module.weight_replacer.coe = self.replace_w_coe

    def build_hooks_on_Q_and_F(self):
        """Build hooks to extract features from both quantized and full-precision models"""
        from basicsr.archs.swinir_arch import BasicLayer, SwinTransformerBlock
        from basicsr.archs.hat_arch import RHAG, HAB

        self.feature_F = []
        self.feature_Q = []

        if self.opt["quant"]["hook_per_layer"]:
            # For SwinIR, use BasicLayer; for HAT, use RHAG
            hook_type = (BasicLayer, RHAG)
        elif self.opt["quant"]["hook_per_block"]:
            # For SwinIR, use SwinTransformerBlock; for HAT, use HAB
            hook_type = (SwinTransformerBlock, HAB)

        def hook_layer_forward(
            module: Module, input: Tensor, output: Tensor, buffer: list
        ):
            buffer.append(output)

        for name, module in self.net_F.named_modules():
            if isinstance(module, hook_type):
                module.register_forward_hook(
                    partial(hook_layer_forward, buffer=self.feature_F)
                )
        for name, module in self.net_Q.named_modules():
            if isinstance(module, hook_type):
                module.register_forward_hook(
                    partial(hook_layer_forward, buffer=self.feature_Q)
                )

    def feed_data(self, data):
        """Load input data into the model"""
        self.lq = data["lq"].to(self.device)
        if "gt" in data:
            self.gt = data["gt"].to(self.device)

    def optimize_parameters(self, current_iter):
        """Optimize model parameters for one training iteration"""
        # Check memory before training
        self._auto_cleanup_if_memory_high(threshold_ratio=0.7, tag="Training")

        self.net_Q.eval()
        self.feature_Q.clear()
        self.feature_F.clear()
        
        self.output_Q = self.net_Q(self.lq)
        with torch.no_grad():
            self.output_F = self.net_F(self.lq)

        l_total = 0
        loss_dict = OrderedDict()

        if self.cri_pix:
            l_pix = (
                self.cri_pix(self.output_Q, self.output_F)
                / self.output_Q.numel()
                * self.output_Q.size(0)
            )
            l_total += l_pix

            # Perform FFT transformation on features
            if self.opt["fft"]:
                fft_q = torch.fft.fft2(self.output_Q, dim=(-2, -1))
                fft_f = torch.fft.fft2(self.output_F, dim=(-2, -1))

                fft_loss = 0.1 * self.cri_pix(torch.abs(fft_q), torch.abs(fft_f)).mean()
                l_total += fft_loss
                loss_dict["l_fft"] = fft_loss
                
                # Clean up FFT tensors
                del fft_q, fft_f

            loss_dict["l_pix"] = l_pix
            

        # feature loss
        if self.feature_loss:
            l_feature = 0
            idx = 0
            for feature_q, feature_f in zip(self.feature_Q, self.feature_F):
                feature_q: torch.Tensor
                norm_q = torch.norm(feature_q, dim=(1, 2)).detach()
                norm_f = torch.norm(feature_f, dim=(1, 2)).detach()

                # Add numerical stability check to avoid division by zero
                epsilon = 1e-8
                norm_q = torch.clamp(norm_q, min=epsilon)
                norm_f = torch.clamp(norm_f, min=epsilon)
                
                # Check for abnormal values
                if torch.isnan(norm_q).any() or torch.isnan(norm_f).any():
                    self.logger.warning(f"NaN values detected in feature norm, layer {idx}")
                    continue
                    
                if torch.isinf(norm_q).any() or torch.isinf(norm_f).any():
                    self.logger.warning(f"Inf values detected in feature norm, layer {idx}")
                    continue

                norm_q = norm_q.unsqueeze(1).unsqueeze(2).unsqueeze(3)
                norm_f = norm_f.unsqueeze(1).unsqueeze(2).unsqueeze(3)

                # Normalized features
                feature_q_norm = feature_q / norm_q
                feature_f_norm = feature_f / norm_f
                
                # Check again the result of normalization
                if torch.isnan(feature_q_norm).any() or torch.isnan(feature_f_norm).any():
                    self.logger.warning(f"NaN values detected after feature normalization, layer {idx}, skipping this layer")
                    continue

                fi = (
                    self.feature_loss(feature_q_norm, feature_f_norm)
                    / feature_q.numel()
                )
                
                # Check if loss is NaN
                if torch.isnan(fi) or torch.isinf(fi):
                    self.logger.warning(f"NaN/Inf values detected in feature loss, layer {idx}, skipping this layer")
                    continue

                loss_dict[f"l_feature_{idx}"] = fi
                l_feature += fi

                # Clean up norm tensors
                del norm_q, norm_f, feature_q_norm, feature_f_norm
                idx += 1

            loss_dict["l_feature"] = l_feature
            l_total += l_feature

        self.optimizer_bound.zero_grad()
        l_total.backward()
        self.optimizer_bound.step()

        # More thorough memory cleanup
        self._cleanup_tensors_and_cache(
            self.output_Q, self.output_F, self.lq
        )
        
        # Clean up tensors in attributes
        if hasattr(self, 'gt'):
            del self.gt

        # Monitor memory after training
        if current_iter % 100 == 0:  # Monitor every 100 iterations
            self._monitor_cuda_memory(f"Training iter_{current_iter}")

        self.log_dict = self.reduce_loss_dict(loss_dict)

    def get_current_visuals(self):
        """Get current visual results"""
        out_dict = OrderedDict()
        out_dict["lq"] = self.lq.detach().cpu()
        out_dict["result"] = self.output.detach().cpu()
        if hasattr(self, "gt"):
            out_dict["gt"] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        """Save networks and training state."""
        self.save_network(self.net_Q, "net_Q", current_iter)
        self.save_training_state(epoch, current_iter)

    def validation(self, dataloader, current_iter, tb_logger, save_img=False):
        """Validation function.

        Args:
            dataloader (torch.utils.data.DataLoader): Validation dataloader.
            current_iter (int): Current iteration.
            tb_logger (tensorboard logger): Tensorboard logger.
            save_img (bool): Whether to save images. Default: False.
        """
        if self.opt["dist"]:
            self.dist_validation(dataloader, current_iter, tb_logger, save_img)
        else:
            self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        """Non-distributed validation function"""
        dataset_name = dataloader.dataset.opt["name"]
        with_metrics = self.opt["val"].get("metrics") is not None
        use_pbar = self.opt["val"].get("pbar", False)

        # Monitor memory usage before validation
        self._monitor_cuda_memory(f"Validation start-{dataset_name}")

        if with_metrics:
            if not hasattr(self, "metric_results"):  # only execute in the first run
                self.metric_results = {
                    metric: 0 for metric in self.opt["val"]["metrics"].keys()
                }
            # Initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(dataset_name)
        # Reset self.metric_results
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit="image")

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data["lq_path"][0]))[0]
            self.feed_data(val_data)
            self.test()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals["result"]])
            metric_data["img"] = sr_img
            if "gt" in visuals:
                gt_img = tensor2img([visuals["gt"]])
                metric_data["img2"] = gt_img
                
            # More thorough memory cleanup
            self._cleanup_tensors_and_cache(self.lq, self.output)
            if hasattr(self, 'gt'):
                del self.gt

            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt["val"]["metrics"].items():
                    if name == "psnr":
                        psnr = calculate_metric(metric_data, opt_)
                    self.metric_results[name] += calculate_metric(metric_data, opt_)

            if save_img:
                if self.opt["is_train"]:
                    save_img_path = osp.join(
                        self.opt["path"]["visualization"],
                        img_name,
                        f"{img_name}_{current_iter}.png",
                    )
                else:
                    if self.opt["val"].get("suffix", False):
                        save_img_path = osp.join(
                            self.opt["path"]["visualization"],
                            dataset_name,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png',
                        )
                    else:
                        save_img_path = osp.join(
                            self.opt["path"]["visualization"],
                            dataset_name,
                            f"{img_name}_{psnr:.4f}_.png",
                        )
                imwrite(sr_img, save_img_path)

            if use_pbar:
                pbar.update(1)
                pbar.set_description(f"Test {img_name}")
                
            # Process samples in batches and check memory usage periodically
            if (idx + 1) % 5 == 0:
                self._auto_cleanup_if_memory_high(threshold_ratio=0.75, tag=f"During validation-{idx+1}")

        if use_pbar:
            pbar.close()

        # Monitor memory after validation
        self._monitor_cuda_memory(f"Validation complete-{dataset_name}")

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= idx + 1
                # update the best metric result
                self._update_best_metric_result(
                    dataset_name, metric, self.metric_results[metric], current_iter
                )

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        """Log validation metric values to logger and tensorboard"""
        log_str = f"Validation {dataset_name}\n"
        for metric, value in self.metric_results.items():
            log_str += f"\t # {metric}: {value:.4f}"
            if hasattr(self, "best_metric_results"):
                log_str += (
                    f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                    f'{self.best_metric_results[dataset_name][metric]["iter"]} iter'
                )
            log_str += "\n"

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(
                    f"metrics/{dataset_name}/{metric}", value, current_iter
                )

    def test(self):
        """Test the model on input data"""
        # pad to multiplication of window_size
        # we do not use self-ensamble.
        if not self.opt["quant"].get("self_ensamble", False):

            window_size = self.opt["network_Q"]["window_size"]
            scale = self.opt.get("scale", 1)
            mod_pad_h, mod_pad_w = 0, 0
            _, _, h, w = self.lq.size()
            if h % window_size != 0:
                mod_pad_h = window_size - h % window_size
            if w % window_size != 0:
                mod_pad_w = window_size - w % window_size
            # img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
            # modification (according to source code)
            img = self.lq
            img = torch.cat([img, torch.flip(img, [2])], 2)[:, :, : h + mod_pad_h, :]
            img = torch.cat([img, torch.flip(img, [3])], 3)[:, :, :, : w + mod_pad_w]

            if self.opt["quant"].get("bicubic", False):
                resize = Resize(
                    (
                        img.size(2) * self.opt["network_Q"]["upscale"],
                        img.size(3) * self.opt["network_Q"]["upscale"],
                    )
                )
                self.output = resize(img)
            elif self.opt["quant"].get("fp_test", False):
                self.net_F.eval()
                with torch.no_grad():
                    self.output = self.net_F(img)
            else:
                if hasattr(self, "net_g_ema"):
                    self.net_g_ema.eval()
                    with torch.no_grad():
                        self.output = self.net_g_ema(img)
                else:
                    self.net_Q.eval()
                    with torch.no_grad():
                        self.output = self.net_Q(img)
                    self.net_Q.eval()

            _, _, h, w = self.output.size()
            self.output = self.output[
                :, :, 0 : h - mod_pad_h * scale, 0 : w - mod_pad_w * scale
            ]
            
            # Clean up temporary image tensors
            del img
            self._force_cleanup_cuda_cache()
            
        else:
            transforms = [
                (lambda x: x, lambda y: y),  # No-op
                (lambda x: x.flip(2), lambda y: y.flip(2)),  # Vertical flip
                (lambda x: x.flip(3), lambda y: y.flip(3)),  # Horizontal flip
                (
                    lambda x: x.flip(2).flip(3),
                    lambda y: y.flip(2).flip(3),
                ),  # Vertical + Horizontal flip
                (
                    lambda x: x.transpose(2, 3),
                    lambda y: y.transpose(2, 3),
                ),  # Rotate 90 degrees
                (
                    lambda x: x.transpose(2, 3).flip(2),
                    lambda y: y.flip(2).transpose(2, 3),
                ),  # Rotate 90 degrees + Vertical flip
                (
                    lambda x: x.transpose(2, 3).flip(3),
                    lambda y: y.flip(3).transpose(2, 3),
                ),  # Rotate 90 degrees + Horizontal flip
                (
                    lambda x: x.transpose(2, 3).flip(2).flip(3),
                    lambda y: y.flip(2).flip(3).transpose(2, 3),
                ),  # Rotate 90 degrees + Vertical + Horizontal flip
            ]
            window_size = self.opt["network_Q"]["window_size"]
            scale = self.opt.get("scale", 1)
            mod_pad_h, mod_pad_w = 0, 0
            _, _, h, w = self.lq.size()
            if h % window_size != 0:
                mod_pad_h = window_size - h % window_size
            if w % window_size != 0:
                mod_pad_w = window_size - w % window_size

            inputs = []
            for transform, inverse_transform in transforms:
                img = self.lq
                img = torch.cat([img, torch.flip(img, [2])], 2)[
                    :, :, : h + mod_pad_h, :
                ]
                img = torch.cat([img, torch.flip(img, [3])], 3)[
                    :, :, :, : w + mod_pad_w
                ]
                inputs.append(transform(img))
                
            batch_input_1 = torch.cat(inputs[:4], dim=0)
            batch_input_2 = torch.cat(inputs[4:], dim=0)

            if hasattr(self, "net_g_ema"):
                self.net_g_ema.eval()
                with torch.no_grad():
                    output1 = self.net_g_ema(batch_input_1)
                    # Clean up input immediately
                    del batch_input_1
                    self._force_cleanup_cuda_cache()
            else:
                self.net_Q.eval()
                with torch.no_grad():
                    output1 = self.net_Q(batch_input_1)
                    # Clean up input immediately
                    del batch_input_1
                    self._force_cleanup_cuda_cache()
                    
            if hasattr(self, "net_g_ema"):
                self.net_g_ema.eval()
                with torch.no_grad():
                    output2 = self.net_g_ema(batch_input_2)
                    # Clean up input immediately
                    del batch_input_2
                    self._force_cleanup_cuda_cache()
            else:
                self.net_Q.eval()
                with torch.no_grad():
                    output2 = self.net_Q(batch_input_2)
                    # Clean up input immediately
                    del batch_input_2
                    self._force_cleanup_cuda_cache()
                    
            outputs1 = torch.chunk(output1, len(transforms), dim=0)
            outputs2 = torch.chunk(output2, len(transforms), dim=0)
            outputs = outputs1 + outputs2
            
            # Clean up intermediate outputs
            del output1, output2
            self._force_cleanup_cuda_cache()
            
            inverse_transformed_outputs = []
            for output, (_, inv_transform) in zip(outputs, transforms):
                inv_output = inv_transform(output)
                _, _, h_out, w_out = inv_output.size()
                cropped_output = inv_output[
                    :, :, 0 : h_out - mod_pad_h * scale, 0 : w_out - mod_pad_w * scale
                ]
                inverse_transformed_outputs.append(cropped_output)
                # Clean up temporary tensors immediately
                del inv_output

            # Compute the mean of all the processed outputs
            final_output = torch.mean(torch.stack(inverse_transformed_outputs), dim=0)
            self.output = final_output
            
            # Clean up all temporary tensors
            del inverse_transformed_outputs, inputs
            self._force_cleanup_cuda_cache()
            
            return final_output

    def _initialize_best_metric_results(self, dataset_name):
        """Initialize the best metric results dict for recording the best metric value and iteration."""
        if (
            hasattr(self, "best_metric_results")
            and dataset_name in self.best_metric_results
        ):
            return
        elif not hasattr(self, "best_metric_results"):
            self.best_metric_results = dict()

        # add a dataset record
        record = dict()
        for metric, content in self.opt["val"]["metrics"].items():
            better = content.get("better", "higher")
            init_val = float("-inf") if better == "higher" else float("inf")
            record[metric] = dict(better=better, val=init_val, iter=-1)
        self.best_metric_results[dataset_name] = record

    def _update_best_metric_result(self, dataset_name, metric, val, current_iter):
        """Update the best metric result if current value is better"""
        if self.best_metric_results[dataset_name][metric]["better"] == "higher":
            if val >= self.best_metric_results[dataset_name][metric]["val"]:
                self.best_metric_results[dataset_name][metric]["val"] = val
                self.best_metric_results[dataset_name][metric]["iter"] = current_iter
        else:
            if val <= self.best_metric_results[dataset_name][metric]["val"]:
                self.best_metric_results[dataset_name][metric]["val"] = val
                self.best_metric_results[dataset_name][metric]["iter"] = current_iter

    def model_ema(self, decay=0.999):
        """Exponential moving average for model parameters"""
        net_g = self.get_bare_model(self.net_g)

        net_g_params = dict(net_g.named_parameters())
        net_g_ema_params = dict(self.net_g_ema.named_parameters())

        for k in net_g_ema_params.keys():
            net_g_ema_params[k].data.mul_(decay).add_(
                net_g_params[k].data, alpha=1 - decay
            )

    def get_current_log(self):
        """Get current training logs including quantization parameters"""
        from basicsr.archs.quant_arch import QuantLinearQKV

        bits_weight = []
        bits_act = []
        size_total_weight = 0
        size_total_act = 0
        scale_values = []  # Collect scale parameter values

        for name, module in self.net_Q.named_modules():
            if isinstance(module, QuantLinear):
                self.log_dict[f"param_{name}_act_lb"] = float(
                    module.input_quantizer.lower_bound
                )
                self.log_dict[f"param_{name}_act_ub"] = float(
                    module.input_quantizer.upper_bound
                )
                self.log_dict[f"param_{name}_act_n_bit"] = float(
                    module.input_quantizer.n_bit
                )

                self.log_dict[f"param_{name}_weight_lb"] = float(
                    module.weight_quantizer.lower_bound
                )
                self.log_dict[f"param_{name}_weight_ub"] = float(
                    module.weight_quantizer.upper_bound
                )
                self.log_dict[f"param_{name}_weight_n_bit"] = float(
                    module.weight_quantizer.n_bit
                )

                # Record scale parameter information
                if (
                    hasattr(module, "use_scale")
                    and module.use_scale
                    and hasattr(module, "scale")
                    and module.scale is not None
                ):
                    scale_mean = float(module.scale.mean())
                    scale_std = float(module.scale.std())
                    scale_min = float(module.scale.min())
                    scale_max = float(module.scale.max())

                    self.log_dict[f"param_{name}_scale_mean"] = scale_mean
                    self.log_dict[f"param_{name}_scale_std"] = scale_std
                    self.log_dict[f"param_{name}_scale_min"] = scale_min
                    self.log_dict[f"param_{name}_scale_max"] = scale_max

                    scale_values.extend(module.scale.detach().cpu().numpy().flatten())

                size_total_weight += module.weight_quantizer.size_of_input
                size_total_act += module.input_quantizer.size_of_input

                bits_weight.append(
                    float(
                        module.weight_quantizer.n_bit
                        * module.weight_quantizer.size_of_input
                    )
                )
                bits_act.append(
                    float(
                        module.input_quantizer.n_bit * module.input_quantizer.size_of_input
                    )
                )
            elif isinstance(module, QuantLinearQKV):
                # Process q, k, v submodules in QuantLinearQKV
                for sub_name, sub_module in [
                    ("q", module.q),
                    ("k", module.k),
                    ("v", module.v),
                ]:
                    full_name = f"{name}.{sub_name}"

                    self.log_dict[f"param_{full_name}_act_lb"] = float(
                        sub_module.input_quantizer.lower_bound
                    )
                    self.log_dict[f"param_{full_name}_act_ub"] = float(
                        sub_module.input_quantizer.upper_bound
                    )
                    self.log_dict[f"param_{full_name}_act_n_bit"] = float(
                        sub_module.input_quantizer.n_bit
                    )

                    self.log_dict[f"param_{full_name}_weight_lb"] = float(
                        sub_module.weight_quantizer.lower_bound
                    )
                    self.log_dict[f"param_{full_name}_weight_ub"] = float(
                        sub_module.weight_quantizer.upper_bound
                    )
                    self.log_dict[f"param_{full_name}_weight_n_bit"] = float(
                        sub_module.weight_quantizer.n_bit
                    )

                    # Record scale parameter information for QKV submodules
                    if (
                        hasattr(sub_module, "use_scale")
                        and sub_module.use_scale
                        and hasattr(sub_module, "scale")
                        and sub_module.scale is not None
                    ):
                        scale_mean = float(sub_module.scale.mean())
                        scale_std = float(sub_module.scale.std())
                        scale_min = float(sub_module.scale.min())
                        scale_max = float(sub_module.scale.max())

                        self.log_dict[f"param_{full_name}_scale_mean"] = scale_mean
                        self.log_dict[f"param_{full_name}_scale_std"] = scale_std
                        self.log_dict[f"param_{full_name}_scale_min"] = scale_min
                        self.log_dict[f"param_{full_name}_scale_max"] = scale_max

                        scale_values.extend(
                            sub_module.scale.detach().cpu().numpy().flatten()
                        )

                    size_total_weight += sub_module.weight_quantizer.size_of_input
                    size_total_act += sub_module.input_quantizer.size_of_input

                    bits_weight.append(
                        float(
                            sub_module.weight_quantizer.n_bit
                            * sub_module.weight_quantizer.size_of_input
                        )
                    )
                    bits_act.append(
                        float(
                            sub_module.input_quantizer.n_bit
                            * sub_module.input_quantizer.size_of_input
                        )
                    )

        import numpy as np

        # Add global scale statistics

        if scale_values:
            scale_values = np.array(scale_values)
            self.log_dict["param_scale_global_mean"] = float(np.mean(scale_values))
            self.log_dict["param_scale_global_std"] = float(np.std(scale_values))
            self.log_dict["param_scale_global_min"] = float(np.min(scale_values))
            self.log_dict["param_scale_global_max"] = float(np.max(scale_values))

        self.log_dict["param_weight_avg_n_bit"] = (
            np.sum(bits_weight) / size_total_weight
        )
        self.log_dict["param_act_avg_n_bit"] = np.sum(bits_act) / size_total_act

        return self.log_dict

    def model_to_device(self, net):
        """Model to device. It also warps models with DistributedDataParallel
        or DataParallel.

        Args:
            net (nn.Module)
        """
        net = net.to(self.device)
        if self.opt["dist"]:
            find_unused_parameters = self.opt.get("find_unused_parameters", False)
            net = DistributedDataParallel(
                net,
                device_ids=[torch.cuda.current_device()],
                find_unused_parameters=find_unused_parameters,
            )
        elif self.opt["num_gpu"] > 1:
            net = DataParallel(net)
        return net

    def get_optimizer(self, optim_type, params, lr, **kwargs) -> Adam:
        """Get optimizer by type"""
        if optim_type == "Adam":
            optimizer = torch.optim.Adam(params, lr,** kwargs)
        else:
            raise NotImplementedError(f"optimizer {optim_type} is not supperted yet.")
        return optimizer

    def setup_schedulers(self):
        """Set up schedulers."""
        train_opt = self.opt["train"]
        scheduler_type = train_opt["scheduler"].pop("type")
        if scheduler_type in ["MultiStepLR", "MultiStepRestartLR"]:
            for optimizer in self.optimizers:
                self.schedulers.append(
                    torch.optim.lr_scheduler.MultiStepLR(
                        optimizer, **train_opt["scheduler"]
                    )
                )

        elif scheduler_type == "CosineAnnealingRestartLR":
            for optimizer in self.optimizers:
                self.schedulers.append(
                    lr_scheduler.CosineAnnealingRestartLR(
                        optimizer,** train_opt["scheduler"]
                    )
                )

        elif scheduler_type == "CosineAnnealingLR":
            for optimizer in self.optimizers:
                s = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer=optimizer, T_max=self.opt["train"]["total_iter"]
                )

                self.schedulers.append(s)
        elif scheduler_type == "":
            for optimizer in self.optimizers:
                s = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer=optimizer, T_max=self.opt["train"]["total_iter"]
                )

                self.schedulers.append(s)
        else:
            raise NotImplementedError(
                f"Scheduler {scheduler_type} is not implemented yet."
            )

    def get_bare_model(self, net):
        """Get bare model, especially under wrapping with
        DistributedDataParallel or DataParallel.
        """
        if isinstance(net, (DataParallel, DistributedDataParallel)):
            net = net.module
        return net

    @master_only
    def print_network(self, net):
        """Print the str and parameter number of a network.

        Args:
            net (nn.Module)
        """
        if isinstance(net, (DataParallel, DistributedDataParallel)):
            net_cls_str = f"{net.__class__.__name__} - {net.module.__class__.__name__}"
        else:
            net_cls_str = f"{net.__class__.__name__}"

        net = self.get_bare_model(net)
        net_str = str(net)
        net_params = sum(map(lambda x: x.numel(), net.parameters()))

        logger = get_root_logger()
        logger.info(f"Network: {net_cls_str}, with parameters: {net_params:,d}")
        logger.info(net_str)

    def _set_lr(self, lr_groups_l):
        """Set learning rate for warmup.

        Args:
            lr_groups_l (list): List for lr_groups, each for an optimizer.
        """
        for optimizer, lr_groups in zip(self.optimizers, lr_groups_l):
            for param_group, lr in zip(optimizer.param_groups, lr_groups):
                param_group["lr"] = lr

    def _get_init_lr(self):
        """Get the initial lr, which is set by the scheduler."""
        init_lr_groups_l = []
        for optimizer in self.optimizers:
            init_lr_groups_l.append([v["initial_lr"] for v in optimizer.param_groups])
        return init_lr_groups_l

    def update_learning_rate(self, current_iter, warmup_iter=-1):
        """Update learning rate.

        Args:
            current_iter (int): Current iteration.
            warmup_iter (int)： Warmup iter numbers. -1 for no warmup.
                Default： -1.
        """
        if current_iter > 1:
            for scheduler in self.schedulers:
                scheduler.step()
        # set up warm-up learning rate
        if current_iter < warmup_iter:
            # get initial lr for each group
            init_lr_g_l = self._get_init_lr()
            # modify warming-up learning rates
            # currently only support linearly warm up
            warm_up_lr_l = []
            for init_lr_g in init_lr_g_l:
                warm_up_lr_l.append([v / warmup_iter * current_iter for v in init_lr_g])
            # set learning rate
            self._set_lr(warm_up_lr_l)

    def get_current_learning_rate(self):
        """Get current learning rate"""
        return [param_group["lr"] for param_group in self.optimizers[0].param_groups]

    @master_only
    def save_network(self, net, net_label, current_iter, param_key="params"):
        """Save networks.

        Args:
            net (nn.Module | list[nn.Module]): Network(s) to be saved.
            net_label (str): Network label.
            current_iter (int): Current iter number.
            param_key (str | list[str]): The parameter key(s) to save network.
                Default: 'params'.
        """
        if current_iter == -1:
            current_iter = "latest"
        save_filename = f"{net_label}_{current_iter}.pth"
        save_path = os.path.join(self.opt["path"]["models"], save_filename)

        net = net if isinstance(net, list) else [net]
        param_key = param_key if isinstance(param_key, list) else [param_key]
        assert len(net) == len(
            param_key
        ), "The lengths of net and param_key should be the same."

        save_dict = {}
        for net_, param_key_ in zip(net, param_key):
            net_ = self.get_bare_model(net_)
            state_dict = net_.state_dict()
            for key, param in state_dict.items():
                if key.startswith("module."):  # remove unnecessary 'module.'
                    key = key[7:]
                state_dict[key] = param.cpu()
            save_dict[param_key_] = state_dict

        # avoid occasional writing errors
        retry = 3
        while retry > 0:
            try:
                torch.save(save_dict, save_path)
            except Exception as e:
                logger = get_root_logger()
                logger.warning(
                    f"Save model error: {e}, remaining retry times: {retry - 1}"
                )
                time.sleep(1)
            else:
                break
            finally:
                retry -= 1
        if retry == 0:
            logger.warning(f"Still cannot save {save_path}. Just ignore it.")
            # raise IOError(f'Cannot save {save_path}.')

    def _print_different_keys_loading(self, crt_net, load_net, strict=True):
        """Print keys with different name or different size when loading models.

        1. Print keys with different names.
        2. If strict=False, print the same key but with different tensor size.
            It also ignore these keys with different sizes (not load).

        Args:
            crt_net (torch model): Current network.
            load_net (dict): Loaded network.
            strict (bool): Whether strictly loaded. Default: True.
        """
        crt_net = self.get_bare_model(crt_net)
        crt_net = crt_net.state_dict()
        crt_net_keys = set(crt_net.keys())
        load_net_keys = set(load_net.keys())

        logger = get_root_logger()
        if crt_net_keys != load_net_keys:
            logger.warning("Current net - loaded net:")
            for v in sorted(list(crt_net_keys - load_net_keys)):
                logger.warning(f"  {v}")
            logger.warning("Loaded net - current net:")
            for v in sorted(list(load_net_keys - crt_net_keys)):
                logger.warning(f"  {v}")

        # check the size for the same keys
        if not strict:
            common_keys = crt_net_keys & load_net_keys
            for k in common_keys:
                if crt_net[k].size() != load_net[k].size():
                    logger.warning(
                        f"Size different, ignore [{k}]: crt_net: "
                        f"{crt_net[k].shape}; load_net: {load_net[k].shape}"
                    )
                    load_net[k + ".ignore"] = load_net.pop(k)

    def load_network(self, net, load_path, strict=True, param_key="params"):
        """Load network.

        Args:
            load_path (str): The path of networks to be loaded.
            net (nn.Module): Network.
            strict (bool): Whether strictly loaded.
            param_key (str): The parameter key of loaded network. If set to
                None, use the root 'path'.
                Default: 'params'.
        """
        logger = get_root_logger()
        net = self.get_bare_model(net)
        load_net = torch.load(load_path, map_location=lambda storage, loc: storage)
        if param_key is not None:
            if param_key not in load_net and "params" in load_net:
                param_key = "params"
                logger.info("Loading: params_ema does not exist, use params.")
            load_net = load_net[param_key]
        logger.info(
            f"Loading {net.__class__.__name__} model from {load_path}, with param key: [{param_key}]."
        )
        # remove unnecessary 'module.'
        for k, v in deepcopy(load_net).items():
            if k.startswith("module."):
                load_net[k[7:]] = v
                load_net.pop(k)
        self._print_different_keys_loading(net, load_net, strict)
        net.load_state_dict(load_net, strict=strict)

    @master_only
    def save_training_state(self, epoch, current_iter):
        """Save training states during training, which will be used for
        resuming.

        Args:
            epoch (int): Current epoch.
            current_iter (int): Current iteration.
        """
        if current_iter != -1:
            state = {
                "epoch": epoch,
                "iter": current_iter,
                "optimizers": [],
                "schedulers": [],
            }
            for o in self.optimizers:
                state["optimizers"].append(o.state_dict())
            for s in self.schedulers:
                state["schedulers"].append(s.state_dict())
            save_filename = f"{current_iter}.state"
            save_path = os.path.join(self.opt["path"]["training_states"], save_filename)

            # avoid occasional writing errors
            retry = 3
            while retry > 0:
                try:
                    torch.save(state, save_path)
                except Exception as e:
                    logger = get_root_logger()
                    logger.warning(
                        f"Save training state error: {e}, remaining retry times: {retry - 1}"
                    )
                    time.sleep(1)
                else:
                    break
                finally:
                    retry -= 1
            if retry == 0:
                logger.warning(f"Still cannot save {save_path}. Just ignore it.")
                # raise IOError(f'Cannot save {save_path}.')

    def resume_training(self, resume_state):
        """Reload the optimizers and schedulers for resumed training.

        Args:
            resume_state (dict): Resume state.
        """
        resume_optimizers = resume_state["optimizers"]
        resume_schedulers = resume_state["schedulers"]
        assert len(resume_optimizers) == len(
            self.optimizers
        ), "Wrong lengths of optimizers"
        assert len(resume_schedulers) == len(
            self.schedulers
        ), "Wrong lengths of schedulers"
        for i, o in enumerate(resume_optimizers):
            self.optimizers[i].load_state_dict(o)
        for i, s in enumerate(resume_schedulers):
            self.schedulers[i].load_state_dict(s)

    def reduce_loss_dict(self, loss_dict):
        """reduce loss dict.

        In distributed training, it averages the losses among different GPUs .

        Args:
            loss_dict (OrderedDict): Loss dict.
        """
        with torch.no_grad():
            if self.opt["dist"]:
                keys = []
                losses = []
                for name, value in loss_dict.items():
                    keys.append(name)
                    losses.append(value)
                losses = torch.stack(losses, 0)
                torch.distributed.reduce(losses, dst=0)
                if self.opt["rank"] == 0:
                    losses /= self.opt["world_size"]
                loss_dict = {key: loss for key, loss in zip(keys, losses)}

            log_dict = OrderedDict()
            for name, value in loss_dict.items():
                log_dict[name] = value.mean().item()

            return log_dict

    def evaluate_quantized_model_before_training(self, val_loaders, current_iter=0):
        """Evaluate quantized model performance on validation set before or during training"""
        # if not hasattr(self, '_need_pre_training_eval') or not self._need_pre_training_eval:
        #     return

        logger = get_root_logger()
        logger.info("=" * 60)
        # logger.info("Starting evaluation of the quantized model performance before optimization...")

        # Print quantization parameter information
        self._print_quantization_info()

        # Evaluate using the validation set
        for val_loader in val_loaders:
            dataset_name = val_loader.dataset.opt["name"]
            logger.info(
                f"Evaluating quantized model on validation set {dataset_name} (iteration: {current_iter})..."
            )

            self._evaluate_on_validation_set(val_loader, dataset_name, current_iter)

        # Mark evaluation as completed
        self._need_pre_training_eval = False
        logger.info("Quantized model evaluation completed!")
        logger.info("=" * 60)

    def _evaluate_on_validation_set(self, val_loader, dataset_name, current_iter=0):
        """Evaluate the model on a single validation set"""
        logger = get_root_logger()

        self.net_F.eval()
        self.net_Q.eval()

        # Get metric settings from validation configuration
        val_metrics = self.opt.get("val", {}).get("metrics", {})
        if not val_metrics:
            # If no metrics are configured, use default PSNR and SSIM
            val_metrics = {
                "psnr": {
                    "type": "calculate_psnr",
                    "crop_border": 2,
                    "test_y_channel": True,
                },
                "ssim": {
                    "type": "calculate_ssim",
                    "crop_border": 2,
                    "test_y_channel": True,
                },
            }

        # Initialize metric accumulators
        metrics_F = {metric_name: 0.0 for metric_name in val_metrics.keys()}
        metrics_Q = {metric_name: 0.0 for metric_name in val_metrics.keys()}

        # Create directory to save comparison images
        if current_iter == 0:
            save_dir_name = f"pre_training_eval_{dataset_name}"
        else:
            save_dir_name = f"eval_iter_{current_iter}_{dataset_name}"
        save_dir = osp.join(self.opt["path"]["visualization"], save_dir_name)
        print(f"save_dir: {save_dir}")
        os.makedirs(save_dir, exist_ok=True)

        num_samples = 0
        max_save_images = 10  # Save at most 10 comparison images

        with torch.no_grad():
            for idx, val_data in enumerate(val_loader):
                if idx >= max_save_images:
                    break
                # Prepare data
                lq = val_data["lq"].to(self.device)
                gt = val_data["gt"].to(self.device)

                # Get image name
                img_name = osp.splitext(osp.basename(val_data["lq_path"][0]))[0]

                window_size = self.opt["network_Q"]["window_size"]
                scale = self.opt.get("scale", 1)
                mod_pad_h, mod_pad_w = 0, 0
                _, _, h, w = lq.size()
                if h % window_size != 0:
                    mod_pad_h = window_size - h % window_size
                if w % window_size != 0:
                    mod_pad_w = window_size - w % window_size
                lq_padded = torch.nn.functional.pad(
                    lq, (0, mod_pad_w, 0, mod_pad_h), "reflect"
                )

                # Get FP32 model output
                output_F = self.net_F(lq_padded)
                # Get quantized model output
                output_Q = self.net_Q(lq_padded)

                _, _, h_out, w_out = output_Q.size()
                output_Q = output_Q[
                    :, :, 0 : h_out - mod_pad_h * scale, 0 : w_out - mod_pad_w * scale
                ]
                output_F = output_F[
                    :, :, 0 : h_out - mod_pad_h * scale, 0 : w_out - mod_pad_w * scale
                ]

                # Convert to numpy format for metric calculation
                gt_img = tensor2img([gt])
                output_F_img = tensor2img([output_F])
                output_Q_img = tensor2img([output_Q])
                lq_img = tensor2img([lq])

                # Save comparison images (first max_save_images)
                if idx < max_save_images:
                    self._save_comparison_image(
                        lq_img,
                        gt_img,
                        output_F_img,
                        output_Q_img,
                        save_dir,
                        img_name,
                        idx,
                    )

                # Calculate various metrics
                for metric_name, metric_opt in val_metrics.items():
                    metric_opt_copy = metric_opt.copy()
                    metric_type = metric_opt_copy.pop("type")

                    if metric_type == "calculate_psnr":
                        # Calculate PSNR between FP32 model and GT
                        psnr_F = calculate_psnr(output_F_img, gt_img, **metric_opt_copy)
                        metrics_F[metric_name] += psnr_F

                        # Calculate PSNR between quantized model and GT
                        psnr_Q = calculate_psnr(output_Q_img, gt_img, **metric_opt_copy)
                        metrics_Q[metric_name] += psnr_Q

                    elif metric_type == "calculate_ssim":
                        # Calculate SSIM between FP32 model and GT
                        ssim_F = calculate_ssim(output_F_img, gt_img, **metric_opt_copy)
                        metrics_F[metric_name] += ssim_F

                        # Calculate SSIM between quantized model and GT
                        ssim_Q = calculate_ssim(output_Q_img, gt_img, **metric_opt_copy)
                        metrics_Q[metric_name] += ssim_Q

                num_samples += 1

                # More thorough memory cleanup
                self._cleanup_tensors_and_cache(lq, gt, output_F, output_Q, lq_padded)
                
                # Force cache cleanup after processing several samples
                if (idx + 1) % 3 == 0:
                    self._force_cleanup_cuda_cache()

        # Calculate averages and output results
        if num_samples > 0:
            logger.info(
                f"Model performance evaluation on validation set {dataset_name} (based on {num_samples} samples):"
            )
            logger.info(f"Comparison images saved to: {save_dir}")

            # Calculate averages for all metrics
            avg_metrics_F = {
                name: value / num_samples for name, value in metrics_F.items()
            }
            avg_metrics_Q = {
                name: value / num_samples for name, value in metrics_Q.items()
            }

            # Output all comparison results together
            logger.info("Model performance comparison:")
            for metric_name in metrics_F.keys():
                fp32_avg = avg_metrics_F[metric_name]
                quant_avg = avg_metrics_Q[metric_name]
                diff = fp32_avg - quant_avg

                logger.info(
                    f"  {metric_name.upper()}: FP32={fp32_avg:.4f} | Quantized={quant_avg:.4f} | Difference={diff:.4f}"
                )
        else:
            logger.warning(f"  Validation set {dataset_name} has no available samples for evaluation")

    def _save_comparison_image(
        self, lq_img, gt_img, output_F_img, output_Q_img, save_dir, img_name, idx
    ):
        """Save high-resolution comparison image: LR | GT | FP32 output | Quantized output | Difference map | Frequency difference"""
        try:
            import numpy as np

            # Determine target height, using gt_img as reference to make it larger and clearer
            _target_h = None
            if (
                gt_img is not None
                and hasattr(gt_img, "shape")
                and len(gt_img.shape) > 1
                and gt_img.shape[0] > 0
            ):
                _target_h = gt_img.shape[0]
            elif (
                output_F_img is not None
                and hasattr(output_F_img, "shape")
                and len(output_F_img.shape) > 1
                and output_F_img.shape[0] > 0
            ):
                _target_h = output_F_img.shape[0]  # Fallback to FP32 output height
            else:
                # Fallback: use the maximum height among other available valid images
                valid_heights = []
                # Iterate over image variables by name to avoid issues if some are None
                for img_var_name in ["lq_img", "output_Q_img"]:
                    img_item = locals().get(img_var_name)
                    if (
                        img_item is not None
                        and hasattr(img_item, "shape")
                        and len(img_item.shape) > 1
                        and img_item.shape[0] > 0
                    ):
                        valid_heights.append(img_item.shape[0])
                if valid_heights:
                    _target_h = max(valid_heights)
                else:  # Absolute fallback
                    _target_h = 720  # Default height (e.g., 720p), can be adjusted

            # Resize images to target height while maintaining aspect ratio
            def resize_to_height(img, th):  # th for target_height
                h, w = img.shape[:2]
                if h != th:
                    scale = th / h
                    new_w = int(w * scale)
                    if new_w <= 0:
                        new_w = 1  # Ensure width is positive for cv2.resize
                    return cv2.resize(img, (new_w, th), interpolation=cv2.INTER_CUBIC)
                return img

            lq_resized = resize_to_height(lq_img, _target_h)
            gt_resized = resize_to_height(gt_img, _target_h)
            output_F_resized = resize_to_height(output_F_img, _target_h)
            output_Q_resized = resize_to_height(output_Q_img, _target_h)

            # Calculate difference map (FP32 - Quantized)
            diff_img = np.abs(
                output_F_resized.astype(np.float32)
                - output_Q_resized.astype(np.float32)
            )
            # Enhance difference visualization - magnify differences and clip to 0-255 range
            diff_img_enhanced = np.clip(diff_img * 10, 0, 255).astype(np.uint8)

            # Calculate frequency domain difference
            def compute_frequency_diff(img1, img2):
                # Convert to grayscale
                if len(img1.shape) == 3:
                    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
                    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
                else:
                    gray1, gray2 = img1, img2

                # FFT transform
                f1 = np.fft.fft2(gray1)
                f2 = np.fft.fft2(gray2)

                # Calculate magnitude spectrum difference
                mag1 = np.abs(f1)
                mag2 = np.abs(f2)
                mag_diff = np.abs(mag1 - mag2)

                # Logarithmic transform for visualization
                mag_diff_log = np.log(mag_diff + 1)

                # Normalize to 0-255
                mag_diff_norm = (
                    (mag_diff_log - mag_diff_log.min())
                    / (mag_diff_log.max() - mag_diff_log.min() + 1e-8)
                    * 255
                ).astype(np.uint8)

                # Convert to 3-channel for display
                freq_diff_img = cv2.applyColorMap(mag_diff_norm, cv2.COLORMAP_JET)

                return freq_diff_img

            freq_diff_img = compute_frequency_diff(output_F_resized, output_Q_resized)
            freq_diff_resized = resize_to_height(freq_diff_img, _target_h)

            # Calculate width of each image
            w_lq = lq_resized.shape[1]
            w_gt = gt_resized.shape[1]
            w_F = output_F_resized.shape[1]
            w_Q = output_Q_resized.shape[1]
            w_diff = diff_img_enhanced.shape[1]
            w_freq = freq_diff_resized.shape[1]

            # Create label area (60 pixels height)
            label_height = 60
            total_width = w_lq + w_gt + w_F + w_Q + w_diff + w_freq

            # Create label background
            label_bg = np.zeros((label_height, total_width, 3), dtype=np.uint8)

            # Horizontally concatenate all images
            comparison_img = np.concatenate(
                [
                    lq_resized,
                    gt_resized,
                    output_F_resized,
                    output_Q_resized,
                    diff_img_enhanced,
                    freq_diff_resized,
                ],
                axis=1,
            )

            # Concatenate label area and images
            final_img = np.concatenate([label_bg, comparison_img], axis=0)

            # Add text labels to the top
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            color = (255, 255, 255)  # White
            thickness = 2

            # Calculate text position (centered)
            def get_text_center_x(text, start_x, width):
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                return start_x + (width - text_size[0]) // 2

            # Add main labels
            # cv2.putText(final_img, 'LR Input',
            #            (get_text_center_x('LR Input', 0, w_lq), 25),
            #            font, font_scale, color, thickness)

            # cv2.putText(final_img, 'Ground Truth',
            #            (get_text_center_x('Ground Truth', w_lq, w_gt), 25),
            #            font, font_scale, color, thickness)

            # cv2.putText(final_img, 'FP32 Output',
            #            (get_text_center_x('FP32 Output', w_lq + w_gt, w_F), 25),
            #            font, font_scale, color, thickness)

            # cv2.putText(final_img, 'Quantized Output',
            #            (get_text_center_x('Quantized Output', w_lq + w_gt + w_F, w_Q), 25),
            #            font, font_scale, color, thickness)

            # cv2.putText(final_img, 'Pixel Difference',
            #            (get_text_center_x('Pixel Difference', w_lq + w_gt + w_F + w_Q, w_diff), 25),
            #            font, font_scale, color, thickness)

            # cv2.putText(final_img, 'Frequency Difference',
            #            (get_text_center_x('Frequency Difference', w_lq + w_gt + w_F + w_Q + w_diff, w_freq), 25),
            #            font, font_scale, color, thickness)

            # # Calculate and add PSNR and SSIM values to the second row
            # psnr_F = calculate_psnr(output_F_img, gt_img, crop_border=2, test_y_channel=True)
            # psnr_Q = calculate_psnr(output_Q_img, gt_img, crop_border=2, test_y_channel=True)
            # ssim_F = calculate_ssim(output_F_img, gt_img, crop_border=2, test_y_channel=True)
            # ssim_Q = calculate_ssim(output_Q_img, gt_img, crop_border=2, test_y_channel=True)

            # # Calculate difference statistics
            # mse_diff = np.mean((output_F_resized.astype(np.float32) - output_Q_resized.astype(np.float32))**2)
            # max_diff = np.max(np.abs(output_F_resized.astype(np.float32) - output_Q_resized.astype(np.float32)))

            # font_scale_small = 0.5
            # thickness_small = 1

            # cv2.putText(final_img, f'PSNR: {psnr_F:.2f}dB',
            #            (get_text_center_x(f'PSNR: {psnr_F:.2f}dB', w_lq + w_gt, w_F), 45),
            #            font, font_scale_small, color, thickness_small)

            # cv2.putText(final_img, f'SSIM: {ssim_F:.3f}',
            #            (get_text_center_x(f'SSIM: {ssim_F:.3f}', w_lq + w_gt, w_F), 55),
            #            font, font_scale_small, color, thickness_small)

            # cv2.putText(final_img, f'PSNR: {psnr_Q:.2f}dB',
            #            (get_text_center_x(f'PSNR: {psnr_Q:.2f}dB', w_lq + w_gt + w_F, w_Q), 45),
            #            font, font_scale_small, color, thickness_small)

            # cv2.putText(final_img, f'SSIM: {ssim_Q:.3f}',
            #            (get_text_center_x(f'SSIM: {ssim_Q:.3f}', w_lq + w_gt + w_F, w_Q), 55),
            #            font, font_scale_small, color, thickness_small)

            # cv2.putText(final_img, f'MSE: {mse_diff:.2f}',
            #            (get_text_center_x(f'MSE: {mse_diff:.2f}', w_lq + w_gt + w_F + w_Q, w_diff), 45),
            #            font, font_scale_small, color, thickness_small)

            # cv2.putText(final_img, f'Max: {max_diff:.1f}',
            #            (get_text_center_x(f'Max: {max_diff:.1f}', w_lq + w_gt + w_F + w_Q, w_diff), 55),
            #            font, font_scale_small, color, thickness_small)

            # Save high-resolution image
            save_path = osp.join(
                save_dir, f"{img_name}_detailed_comparison_{idx:03d}.png"
            )
            # Use high quality save parameters
            cv2.imwrite(save_path, final_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

            # Save individual images
            img_map = {
                'lq': lq_resized,
                'gt': gt_resized,
                'fp32_output': output_F_resized,
                'quant_output': output_Q_resized,
                'pixel_diff': diff_img_enhanced,
                'freq_diff': freq_diff_resized
            }

            for name, img_data in img_map.items():
                    individual_save_path = osp.join(save_dir, str(idx))
                    os.makedirs(individual_save_path, exist_ok=True)
                    cv2.imwrite(osp.join(save_dir, str(idx), f"{name}.png"), img_data, [cv2.IMWRITE_PNG_COMPRESSION, 0])


        except Exception as e:
            logger = get_root_logger()
            logger.warning(f"Failed to save comparison image {img_name}: {e}")

    def _print_quantization_info(self):
        """Print quantization parameter information"""
        from basicsr.archs.quant_arch import QuantLinearQKV

        logger = get_root_logger()
        logger.info("Quantization parameter information:")

        # Count quantized layers
        quant_linear_count = len(self.quant_linears)
        quant_act_count = len(self.quant_act)

        logger.info(f"  Number of quantized linear layers: {quant_linear_count}")
        logger.info(f"  Number of quantized activation layers: {quant_act_count}")

        if self.opt.get("quant_conv", False):
            quant_conv_count = len(self.quant_conv)
            logger.info(f"  Number of quantized convolutional layers: {quant_conv_count}")

        # Count scale parameters
        scale_count = 0
        scale_values = []

        # Check scale parameters of all quantization modules
        for name, module in self.net_Q.named_modules():
            if isinstance(module, QuantLinear):
                if (
                    hasattr(module, "use_scale")
                    and module.use_scale
                    and hasattr(module, "scale")
                    and module.scale is not None
                ):
                    scale_count += 1
                    scale_values.extend(module.scale.detach().cpu().numpy().flatten())
            elif isinstance(module, QuantLinearQKV):
                for sub_module in [module.q, module.k, module.v]:
                    if (
                        hasattr(sub_module, "use_scale")
                        and sub_module.use_scale
                        and hasattr(sub_module, "scale")
                        and sub_module.scale is not None
                    ):
                        scale_count += 1
                        scale_values.extend(
                            sub_module.scale.detach().cpu().numpy().flatten()
                        )

        if self.opt.get("quant_conv", False):
            from basicsr.archs.quant_arch import QuantConv2d

            for name, module in self.net_Q.named_modules():
                if isinstance(module, QuantConv2d):
                    if (
                        hasattr(module, "use_scale")
                        and module.use_scale
                        and hasattr(module, "scale")
                        and module.scale is not None
                    ):
                        scale_count += 1
                        scale_values.extend(
                            module.scale.detach().cpu().numpy().flatten()
                        )

        if scale_count > 0:
            import numpy as np

            scale_values = np.array(scale_values)
            logger.info(f"  Number of layers with scale parameters enabled: {scale_count}")
            logger.info(
                f"  Scale parameter statistics: mean={np.mean(scale_values):.6f}, std={np.std(scale_values):.6f}"
            )
            logger.info(
                f"  Scale parameter range: [{np.min(scale_values):.6f}, {np.max(scale_values):.6f}]"
            )
        else:
            logger.info("  Scale parameters not enabled")

        # Print quantization ranges of some key layers
        sample_count = 0
        max_samples = 3  # Only print information for the first 3 layers

        for name, module in self.quant_linears.items():
            if sample_count >= max_samples:
                break
            if hasattr(module, "weight_quantizer") and hasattr(
                module.weight_quantizer, "lower_bound"
            ):
                w_lb = module.weight_quantizer.lower_bound.item()
                w_ub = module.weight_quantizer.upper_bound.item()
                logger.info(f"    {name} weight quantization range: [{w_lb:.6f}, {w_ub:.6f}]")
            if hasattr(module, "input_quantizer") and hasattr(
                module.input_quantizer, "lower_bound"
            ):
                a_lb = module.input_quantizer.lower_bound.item()
                a_ub = module.input_quantizer.upper_bound.item()
                logger.info(f"    {name} activation quantization range: [{a_lb:.6f}, {a_ub:.6f}]")
            # Print scale parameter information
            if (
                hasattr(module, "use_scale")
                and module.use_scale
                and hasattr(module, "scale")
                and module.scale is not None
            ):
                scale_mean = module.scale.mean().item()
                scale_std = module.scale.std().item()
                logger.info(
                    f"    {name} Scale parameter: mean={scale_mean:.6f}, std={scale_std:.6f}"
                )
            sample_count += 1

        if sample_count < len(self.quant_linears):
            logger.info(
                f"    ... (and {len(self.quant_linears) - sample_count} more quantized layers)"
            )

        logger.info(f"  Quantization bit width: {self.opt['bit']} bit")

    def cleanup_and_monitor(self, tag="", force_cleanup=True, show_memory=True):
        """
        Convenient method for cleanup and monitoring combined
        
        Args:
            tag (str): Identification tag
            force_cleanup (bool): Whether to force cleanup
            show_memory (bool): Whether to display memory status
        """
        if show_memory:
            self._monitor_cuda_memory(f"{tag}-before cleanup", log_level="info")
        
        if force_cleanup:
            self._force_cleanup_cuda_cache()
        
        if show_memory:
            self._monitor_cuda_memory(f"{tag}-after cleanup", log_level="info")
    
    def reset_cuda_memory_stats(self):
        """Reset CUDA memory statistics"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            self.logger.info("CUDA memory statistics have been reset")

    def recalculate_scale_per_epoch(self, current_epoch: int):
        """
        Recalculate scale factors for all quantized layers (based on learned bounds)
        
        Args:
            current_epoch (int): Current epoch number
        """
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        if not hasattr(self, 'net_Q'):
            self.logger.warning("Quantized network not initialized, skipping scale recalculation")
            return
            
        # Add quantization parameter stability check
        if self.opt.get("enable_stability_check", True):
            try:
                self._check_quantization_stability()
            except Exception as e:
                self.logger.warning(f"Quantization parameter stability check failed: {e}, skipping scale recalculation")
                return
            
        recalc_count = 0
        total_count = 0
        
        self.logger.info(f"Starting scale recalculation for epoch {current_epoch}...")
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, QuantLinear):
                total_count += 1
                if hasattr(module, 'recalculate_scale_from_bounds'):
                    try:
                        module.recalculate_scale_from_bounds(current_epoch)
                        recalc_count += 1
                    except Exception as e:
                        self.logger.warning(f"Scale recalculation failed for layer {name}: {e}")
                    
            elif isinstance(module, QuantConv2d):
                total_count += 1
                if hasattr(module, 'recalculate_scale_from_bounds'):
                    try:
                        module.recalculate_scale_from_bounds(current_epoch)
                        recalc_count += 1
                    except Exception as e:
                        self.logger.warning(f"Scale recalculation failed for layer {name}: {e}")
                    
            elif isinstance(module, QuantLinearQKV):
                # Handle QKV separation case
                for sub_name, sub_module in [("q", module.q), ("k", module.k), ("v", module.v)]:
                    total_count += 1
                    if hasattr(sub_module, 'recalculate_scale_from_bounds'):
                        try:
                            sub_module.recalculate_scale_from_bounds(current_epoch)
                            recalc_count += 1
                        except Exception as e:
                            self.logger.warning(f"Scale recalculation failed for layer {name}.{sub_name}: {e}")
        
        self.logger.info(f"Scale recalculation completed: {recalc_count}/{total_count} layers updated their scales")
        
        # If verbose logging is enabled, print scale statistics
        self.log_scale_statistics_if_enabled(current_epoch)
    
    def _print_scale_statistics(self):
        """Print scale parameter statistics"""
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        scale_stats = []
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                scale_info = module.get_scale_info()
                if scale_info:
                    scale_stats.append((name, scale_info))
                    
            elif isinstance(module, QuantLinearQKV):
                for sub_name, sub_module in [("q", module.q), ("k", module.k), ("v", module.v)]:
                    scale_info = sub_module.get_scale_info()
                    if scale_info:
                        full_name = f"{name}.{sub_name}"
                        scale_stats.append((full_name, scale_info))
        
        if scale_stats:
            self.logger.debug("Scale parameter statistics:")
            for layer_name, info in scale_stats[:5]:  # Only show the first 5
                if 'mean' in info:
                    self.logger.debug(f"  {layer_name}: mean={info['mean']:.6f}, std={info['std']:.6f}")
                elif 'value' in info:
                    self.logger.debug(f"  {layer_name}: value={info['value']:.6f}")
            
            if len(scale_stats) > 5:
                self.logger.debug(f"  ... (and {len(scale_stats) - 5} more layers)")

    def set_recalc_scale_per_epoch(self, enabled: bool):
        """
        Enable or disable recalculating scale for each epoch
        
        Args:
            enabled (bool): Whether to enable
        """
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        count = 0
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                if hasattr(module, 'recalc_scale_per_epoch'):
                    module.recalc_scale_per_epoch = enabled
                    count += 1
                    
            elif isinstance(module, QuantLinearQKV):
                for sub_module in [module.q, module.k, module.v]:
                    if hasattr(sub_module, 'recalc_scale_per_epoch'):
                        sub_module.recalc_scale_per_epoch = enabled
                        count += 1
        
        self.logger.info(f"Per-epoch scale recalculation has been {'enabled' if enabled else 'disabled'} for {count} quantized layers")

    def get_scale_recalc_status(self):
        """Get status of scale recalculation functionality"""
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        enabled_count = 0
        total_count = 0
        last_epochs = set()
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                total_count += 1
                if hasattr(module, 'recalc_scale_per_epoch') and module.recalc_scale_per_epoch:
                    enabled_count += 1
                    if hasattr(module, 'last_epoch_scale_updated'):
                        last_epochs.add(module.last_epoch_scale_updated)
                        
            elif isinstance(module, QuantLinearQKV):
                for sub_module in [module.q, module.k, module.v]:
                    total_count += 1
                    if hasattr(sub_module, 'recalc_scale_per_epoch') and sub_module.recalc_scale_per_epoch:
                        enabled_count += 1
                        if hasattr(sub_module, 'last_epoch_scale_updated'):
                            last_epochs.add(sub_module.last_epoch_scale_updated)
        
        return {
            'enabled_layers': enabled_count,
            'total_layers': total_count,
            'last_updated_epochs': sorted(list(last_epochs)) if last_epochs else []
        }

    def print_scale_change_summary(self, epoch: int):
        """
        Print statistics about scale changes after recalculation
        
        Args:
            epoch (int): Current epoch number
        """
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        scale_values = []
        layer_count = 0
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                if hasattr(module, 'scale') and module.scale is not None:
                    if hasattr(module.scale, 'mean'):
                        if module.scale.numel() > 1:
                            scale_values.extend(module.scale.detach().cpu().numpy().flatten())
                        else:
                            scale_values.append(module.scale.item())
                    layer_count += 1
                    
            elif isinstance(module, QuantLinearQKV):
                for sub_module in [module.q, module.k, module.v]:
                    if hasattr(sub_module, 'scale') and sub_module.scale is not None:
                        if hasattr(sub_module.scale, 'mean'):
                            if sub_module.scale.numel() > 1:
                                scale_values.extend(sub_module.scale.detach().cpu().numpy().flatten())
                            else:
                                scale_values.append(sub_module.scale.item())
                        layer_count += 1
        
        if scale_values:
            import numpy as np
            scale_values = np.array(scale_values)
            
            self.logger.info(f"Epoch {epoch} Scale statistics:")
            self.logger.info(f"   Number of layers: {layer_count}")
            self.logger.info(f"  Total number of scale parameters: {len(scale_values)}")
            self.logger.info(f"   Mean: {np.mean(scale_values):.6f}")
            self.logger.info(f"   Standard deviation: {np.std(scale_values):.6f}")
            self.logger.info(f"   Range: [{np.min(scale_values):.6f}, {np.max(scale_values):.6f}]")
            
            # Analyze scale distribution
            close_to_one = np.sum(np.abs(scale_values - 1.0) < 0.1)
            self.logger.info(f"   Scale parameters close to 1.0: {close_to_one}/{len(scale_values)} ({close_to_one/len(scale_values)*100:.1f}%)")
        else:
            self.logger.warning(f"Epoch {epoch}: No scale parameters found")

    def log_scale_statistics_if_enabled(self, epoch: int, verbose: bool = None):
        """
        If verbose logging is enabled, print scale statistics
        
        Args:
            epoch (int): Current epoch number  
            verbose (bool): Whether to force display, defaults to configuration setting
        """
        should_show = verbose if verbose is not None else self.opt.get("verbose_scale_log", False)
        
        if should_show:
            self.print_scale_change_summary(epoch)

    def _check_quantization_stability(self):
        """Check quantization parameter stability, preventing numerical issues during training"""
        from basicsr.archs.quant_arch import QuantLinear, QuantConv2d, QuantLinearQKV
        
        problematic_layers = []
        
        for name, module in self.net_Q.named_modules():
            if isinstance(module, (QuantLinear, QuantConv2d)):
                # Check quantization bounds
                if hasattr(module, 'weight_quantizer'):
                    w_lb = module.weight_quantizer.lower_bound
                    w_ub = module.weight_quantizer.upper_bound
                    if torch.isnan(w_lb).any() or torch.isnan(w_ub).any():
                        problematic_layers.append(f"{name} (weight bounds contain NaN)")
                    if torch.isinf(w_lb).any() or torch.isinf(w_ub).any():
                        problematic_layers.append(f"{name} (weight bounds contain Inf)")
                    if (w_ub <= w_lb).any():
                        problematic_layers.append(f"{name} (invalid weight bounds: ub <= lb)")
                
                if hasattr(module, 'input_quantizer'):
                    a_lb = module.input_quantizer.lower_bound  
                    a_ub = module.input_quantizer.upper_bound
                    if torch.isnan(a_lb).any() or torch.isnan(a_ub).any():
                        problematic_layers.append(f"{name} (activation bounds contain NaN)")
                    if torch.isinf(a_lb).any() or torch.isinf(a_ub).any():
                        problematic_layers.append(f"{name} (activation bounds contain Inf)")
                    if (a_ub <= a_lb).any():
                        problematic_layers.append(f"{name} (invalid activation bounds: ub <= lb)")
                
                # Check scale parameters
                if hasattr(module, 'scale') and module.scale is not None:
                    if torch.isnan(module.scale).any() or torch.isinf(module.scale).any():
                        problematic_layers.append(f"{name} (scale contains NaN/Inf)")
                    if (module.scale <= 0).any():
                        problematic_layers.append(f"{name} (scale contains non-positive values)")
                        
            elif isinstance(module, QuantLinearQKV):
                for sub_name, sub_module in [("q", module.q), ("k", module.k), ("v", module.v)]:
                    full_name = f"{name}.{sub_name}"
                    # Similar checks...
                    if hasattr(sub_module, 'weight_quantizer'):
                        w_lb = sub_module.weight_quantizer.lower_bound
                        w_ub = sub_module.weight_quantizer.upper_bound
                        if torch.isnan(w_lb).any() or torch.isnan(w_ub).any():
                            problematic_layers.append(f"{full_name} (weight bounds contain NaN)")
                        if (w_ub <= w_lb).any():
                            problematic_layers.append(f"{full_name} (invalid weight bounds)")
        
        if problematic_layers:
            error_msg = f"Found {len(problematic_layers)} layers with quantization parameter issues:\n" + "\n".join(problematic_layers[:5])
            if len(problematic_layers) > 5:
                error_msg += f"\n... and {len(problematic_layers) - 5} more layers"
            raise RuntimeError(error_msg)
