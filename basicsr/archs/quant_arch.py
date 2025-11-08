from typing import Any
from torch.nn import Module, Linear, Parameter, Conv2d, ReLU
import torch
from torch import Tensor, FloatTensor
from torch.autograd import Function
from torch.autograd.function import _ContextMethodMixin
from functools import partial
import torch.nn.functional as F
import pickle
import os
import math
import numpy as np
from copy import deepcopy

calibrated_num = 0
total_num = 0


def quant(input: torch.Tensor, lb: float, ub: float, bit: int):
    input = input.clamp(lb, ub)
    s = (ub - lb) / (2**bit - 1)
    input = (input - lb) / s
    input = input.round()
    input = input * s + lb
    return input


def cal_mse(input: torch.Tensor, lb: float, ub: float, bit: int):
    quant_input = quant(input, lb, ub, bit)
    res = float(torch.norm(input - quant_input))
    return res


def DOBI(input: torch.Tensor, bit: int, one_direction=False, num: int = 100):
    min_value = torch.min(input)
    max_value = torch.max(input)

    diff = (max_value - min_value) / (2 * num)

    history_min = float("inf")
    input = input.cuda()

    if one_direction:
        diff = (max_value - min_value) / num
        for i in range(num):
            lb = min_value
            ub = max_value - diff * i
            cur_value = cal_mse(input, lb, ub, bit)
            if cur_value < history_min:
                best_lb = lb
                best_ub = ub
                history_min = cur_value
    else:
        diff = (max_value - min_value) / (2 * num)
        for i in range(num):
            lb = min_value + diff * i
            ub = max_value - diff * i
            cur_value = cal_mse(input, lb, ub, bit)
            if cur_value < history_min:
                best_lb = lb
                best_ub = ub
                history_min = cur_value
    global calibrated_num
    global total_num

    calibrated_num += 1
    return float(best_lb), float(best_ub)


def im2col(input_data, kernel_size, stride, padding):
    """Operations of im2col for convolution"""
    input_padded = F.pad(input_data, (padding, padding, padding, padding))
    batch_size, channels, height, width = input_padded.shape

    out_height = (height - kernel_size) // stride + 1
    out_width = (width - kernel_size) // stride + 1

    cols = torch.zeros(batch_size, channels, kernel_size, kernel_size, out_height, out_width, device=input_data.device)

    for y in range(kernel_size):
        y_max = y + stride*out_height
        for x in range(kernel_size):
            x_max = x + stride*out_width
            cols[:, :, y, x, :, :] = input_padded[:, :, y:y_max:stride, x:x_max:stride]

    cols = cols.permute(0, 4, 5, 1, 2, 3).reshape(batch_size*out_height*out_width, -1)
    return cols


class Differentiable_Round(Function):
    @staticmethod
    def forward(ctx: _ContextMethodMixin, x: Tensor):
        return x.round()

    @staticmethod
    def backward(ctx: _ContextMethodMixin, grad_outputs):
        return grad_outputs


class Differentiable_Clip(Function):
    @staticmethod
    def forward(
        ctx: _ContextMethodMixin,
        input: Tensor,
        min_val: Tensor,
        max_val: Tensor,
    ) -> Any:
        ctx.save_for_backward(input, min_val, max_val)
        output = input.clamp(min_val.item(), max_val.item())
        return output

    @staticmethod
    def backward(ctx: _ContextMethodMixin, grad_outputs: Tensor) -> Any:
        input, min_val, max_val = ctx.saved_tensors

        grad_input = grad_outputs.clone()
        grad_input[(input < min_val) | (input > max_val)] = 0

        grad_min = grad_outputs.clone()
        grad_min[input > min_val] = 0
        grad_min = grad_min.sum().view(1)

        grad_max = grad_outputs.clone()
        grad_max[input < max_val] = 0
        grad_max = grad_max.sum().view(1)
        return grad_input, grad_min, grad_max


class FakeQuantizerBase(Module):
    def __init__(self, int_quant: bool = True, bit: int = 4, running_stat_config=None) -> None:
        super().__init__()
        self.lower_bound = Parameter(
            torch.randn((1,), dtype=torch.float32),
        )
        self.upper_bound = Parameter(
            torch.randn((1,), dtype=torch.float32),
        )
        self.n_bit = Parameter(
            torch.randn((1,), dtype=torch.float32),
        )
        self.set_n_bit_manually(bit)

        self.bit2bound = {}
        self.use_bit2bound = False
        self.size_of_input = None

        self.int_quant = int_quant

        self.clip = Differentiable_Clip.apply
        self.round = Differentiable_Round.apply

        self.calibrated = False
        self.one_direction_search = False

        # EMA parameters
        if running_stat_config is None:
            running_stat_config = {}
        self.running_stat = running_stat_config.get('enabled', False)
        self.first_iter = running_stat_config.get('first_iter_init', True)
        self.beta = running_stat_config.get('beta', 0.995)

        # Weight replacement related parameters
        self.weight_replaced = False
        self.fp_activations_stored = {}  # Store full precision activation values
        self.replace_w_enabled = False
        
        global total_num
        total_num += 1

    def set_int_quant(self, enable: bool):
        self.int_quant = enable

    def set_require_grad(self, enable_lb: bool, enable_up: bool, enable_nbit: bool):
        self.lower_bound.requires_grad = enable_lb
        self.upper_bound.requires_grad = enable_up

    def set_params_manually(self, lb: Tensor, ub: Tensor, n_bit: Tensor):
        device = self.lower_bound.device
        self.lower_bound.data = FloatTensor([lb]).data.clone().to(device)
        self.upper_bound.data = FloatTensor([ub]).data.clone().to(device)

    def set_params_lb_manually(self, lb: Tensor):
        device = self.lower_bound.device
        self.lower_bound.data = FloatTensor([lb]).data.clone().to(device)

    def set_params_ub_manually(self, ub: Tensor):
        device = self.upper_bound.device
        self.upper_bound.data = FloatTensor([ub]).data.clone().to(device)

    def set_n_bit_manually(self, n_bit):
        device = self.n_bit.device
        self.n_bit.data = FloatTensor([n_bit]).data.clone().to(device)

    def enable_replace_w(self, enable: bool = True):
        """Enable or disable weight replacement functionality"""
        self.replace_w_enabled = enable

    def store_fp_activation(self, layer_name: str, input_data: Tensor, output_data: Tensor):
        """Store full precision activation values for weight replacement"""
        if self.replace_w_enabled and not self.weight_replaced:
            if layer_name not in self.fp_activations_stored:
                self.fp_activations_stored[layer_name] = {
                    'inputs': [],
                    'outputs': []
                }
            self.fp_activations_stored[layer_name]['inputs'].append(input_data.cpu().detach())
            self.fp_activations_stored[layer_name]['outputs'].append(output_data.cpu().detach())

    def _quantize(self, x: torch.Tensor, lower_bound: Tensor, upper_bound: Tensor, n_bits: Tensor) -> Tensor:
        """Auxiliary function for core quantization logic."""
        s = (upper_bound - lower_bound) / (torch.pow(2, n_bits) - 1)
        c = self.clip(x, lower_bound, upper_bound)
        r = self.round((c - lower_bound) / s)
        return s * r + lower_bound

    def _calibrate(self, x: torch.Tensor):
        """If not calibrated and not using running_stat, calibrate quantization parameters."""
        if not self.calibrated and not self.running_stat:
            lb, rb = DOBI(x, bit=self.n_bit, one_direction=self.one_direction_search)
            self.set_params_lb_manually(lb)
            self.set_params_ub_manually(rb)
            self.calibrated = True
            return True, x
        return False, x

    def _update_bounds_running_stats(self, x: torch.Tensor):
        """Update lower_bound and upper_bound using exponential moving average (EMA)."""
        if self.first_iter:
            self.lower_bound.data = torch.min(x).detach().clone()
            self.upper_bound.data = torch.max(x).detach().clone()
            self.first_iter = False
        else:
            beta_val = self.beta.item() if isinstance(self.beta, Tensor) else self.beta
            current_min = torch.min(x).detach()
            current_max = torch.max(x).detach()
            self.lower_bound.data = beta_val * self.lower_bound.data + (1 - beta_val) * current_min
            self.upper_bound.data = beta_val * self.upper_bound.data + (1 - beta_val) * current_max

    def _update_bounds_from_bit2bound(self, n_bits_effective: Tensor):
        """If use_bit2bound is enabled, update quantization bounds."""
        if self.use_bit2bound:
            lb, ub = self.bit2bound[int(n_bits_effective.item())]
            self.set_params_lb_manually(lb)
            self.set_params_ub_manually(ub)

    def forward(self, x: torch.Tensor) -> Tensor:
        calibrated_just_now, x_after_calibration = self._calibrate(x)
        if calibrated_just_now:
            return x_after_calibration

        if self.size_of_input is None:
            self.size_of_input = x.numel()

        n_bits_effective = self.n_bit if not self.int_quant else self.round(self.n_bit)
        self._update_bounds_from_bit2bound(n_bits_effective)

        return self._quantize(x, self.lower_bound, self.upper_bound, n_bits_effective)


class FakeQuantizerWeight(FakeQuantizerBase):
    def __init__(self, bit=4, running_stat_config=None) -> None:
        super(FakeQuantizerWeight, self).__init__(bit=bit, running_stat_config=running_stat_config)

    def forward(self, x: torch.Tensor, mode: str = 'round') -> Tensor:
        """
        Weight quantization forward pass
        mode: 'round', 'floor', 'ceil' - for weight replacement algorithm
        """
        self._calibrate(x)

        if self.running_stat:
            self._update_bounds_running_stats(x)

        if self.size_of_input is None:
            self.size_of_input = x.numel()

        n_bits_effective = self.n_bit if not self.int_quant else self.round(self.n_bit)
        self._update_bounds_from_bit2bound(n_bits_effective)
        
        # Different quantization based on mode
        if mode == 'floor':
            return self._quantize_floor(x, self.lower_bound, self.upper_bound, n_bits_effective)
        elif mode == 'ceil':
            return self._quantize_ceil(x, self.lower_bound, self.upper_bound, n_bits_effective)
        else:  # 'round'
            return self._quantize(x, self.lower_bound, self.upper_bound, n_bits_effective)

    def _quantize_floor(self, x: torch.Tensor, lower_bound: Tensor, upper_bound: Tensor, n_bits: Tensor) -> Tensor:
        """Floor quantization"""
        s = (upper_bound - lower_bound) / (torch.pow(2, n_bits) - 1)
        c = self.clip(x, lower_bound, upper_bound)
        r = torch.floor((c - lower_bound) / s)
        return s * r + lower_bound

    def _quantize_ceil(self, x: torch.Tensor, lower_bound: Tensor, upper_bound: Tensor, n_bits: Tensor) -> Tensor:
        """Ceil quantization"""
        s = (upper_bound - lower_bound) / (torch.pow(2, n_bits) - 1)
        c = self.clip(x, lower_bound, upper_bound)
        r = torch.ceil((c - lower_bound) / s)
        return s * r + lower_bound


class FakeQuantizerAct(FakeQuantizerBase):
    def __init__(self, bit=4, running_stat_config=None) -> None:
        super(FakeQuantizerAct, self).__init__(bit=bit, running_stat_config=running_stat_config)
        self.dynamic = False
        self.identity = False

    def forward(self, x: torch.Tensor) -> Tensor:
        calibrated_just_now, x_after_calibration = self._calibrate(x)
        if calibrated_just_now:
            return x_after_calibration

        if self.size_of_input is None:
            self.size_of_input = x.numel()

        if self.identity:
            return x

        n_bits_effective = self.n_bit if not self.int_quant else self.round(self.n_bit)

        if self.dynamic:
            lb_dynamic = torch.min(x).detach()
            ub_dynamic = torch.max(x).detach()
            n_bits_dynamic = n_bits_effective.detach()
            return self._quantize(x, lb_dynamic, ub_dynamic, n_bits_dynamic)

        if self.running_stat:
            self._update_bounds_running_stats(x)
            return x

        self._update_bounds_from_bit2bound(n_bits_effective)
        return self._quantize(x, self.lower_bound, self.upper_bound, n_bits_effective)


class WeightReplacer:
    """Implementation class for weight replacement algorithm"""
    
    def __init__(self, coe: int = 20000):
        self.coe = coe
        
    def replace_linear_weights(self, layer, layer_name: str, fp_inputs: list, fp_outputs: list):
        """Replace weights for linear layers"""
        if len(fp_inputs) == 0 or len(fp_outputs) == 0:
            print(f"Warning: {layer_name} has no stored activation values")
            return
            
        fp_input = fp_inputs[0].cuda()
        fp_output = fp_outputs[0].cuda()
        
        # Get quantized input
        quan_input = layer.input_quantizer(fp_input)
        
        # Calculate regularization parameters
        if len(fp_input.shape) == 2:
            num_of_inverse = 0.1
        else:
            num_of_inverse = 1e-1 * self.coe
            
        fp_output_shape = fp_output.shape
        fp_output_flat = fp_output.reshape(-1, fp_output_shape[-1])
        
        w = layer.weight.clone()
        
        if hasattr(layer, "bias") and layer.bias is not None:
            print(f'Processing linear layer with bias: {layer_name}')
            b = layer.bias.clone()
            W_cat = torch.cat((w, b.unsqueeze(1)), dim=1).cuda()
            
            quan_output_flat = quan_input.reshape(-1, quan_input.shape[-1])
            quan_output_cat = torch.cat((quan_output_flat, torch.ones(quan_output_flat.shape[0], 1).cuda()), dim=1)
            
            A = quan_output_cat
            Y = fp_output_flat - (quan_output_cat @ W_cat.T)
            
            beta = torch.inverse(A.permute(1, 0) @ A + torch.eye(A.shape[1]).cuda() * num_of_inverse) @ A.permute(1, 0) @ Y
            
            new_W, new_b_0 = torch.split(beta, [beta.shape[0] - 1, 1], dim=0)
            new_b = new_b_0.squeeze()
            layer.weight.data = new_W.T + w
            layer.bias.data = new_b + b
            
        else:
            print(f'Processing linear layer without bias: {layer_name}')
            W_cat = w.cuda()
            quan_output_flat = quan_input.reshape(-1, quan_input.shape[-1])
            
            A = quan_output_flat
            Y = fp_output_flat - (quan_output_flat @ W_cat.T)
            
            beta = torch.inverse(A.permute(1, 0) @ A + torch.eye(A.shape[1]).cuda() * num_of_inverse) @ A.permute(1, 0) @ Y
            
            new_W = beta
            layer.weight.data = new_W.T + w
            
        torch.cuda.empty_cache()
        
    def replace_conv_weights(self, layer, layer_name: str, fp_inputs: list, fp_outputs: list):
        """Replace weights for convolutional layers"""
        if 'embed' in layer_name:
            print(f'Skipping embedding layer: {layer_name}')
            return
            
        if len(fp_inputs) == 0 or len(fp_outputs) == 0:
            print(f"Warning: {layer_name} has no stored activation values")
            return
            
        fp_input = fp_inputs[0].cuda()
        fp_output = fp_outputs[0].cuda()
        
        quan_input = layer.input_quantizer(fp_input)
        
        # Convolution parameters
        kernel_size = layer.weight.shape[2]
        stride = layer.stride[0] if hasattr(layer, 'stride') else 1
        padding = layer.padding[0] if hasattr(layer, 'padding') else 0
        quan_input_cols = im2col(quan_input, kernel_size, stride, padding)
        
        weights_col = deepcopy(layer.weight.reshape(layer.weight.shape[0], -1).T)
        
        num_of_inverse = 1e-1 * self.coe
        
        w = weights_col
        
        if hasattr(layer, "bias") and layer.bias is not None:
            print(f'Processing convolutional layer with bias: {layer_name}')
            b = layer.bias.clone()
            quan_output_flat = quan_input_cols
            quan_output_cat = torch.cat((quan_output_flat, torch.ones(quan_output_flat.shape[0], 1).cuda()), dim=1)
            
            W_cat = torch.cat((w, b.unsqueeze(0)), dim=0).cuda()
            tmp = (quan_output_cat @ W_cat)
            fp_output_flat = fp_output.permute(0, 2, 3, 1).reshape(tmp.shape)
            Y = fp_output_flat - tmp
            
            A = quan_output_cat
            beta = torch.inverse(A.permute(1, 0) @ A + torch.eye(A.shape[1]).cuda() * num_of_inverse) @ A.permute(1, 0) @ Y
            
            new_W, new_b_0 = torch.split(beta, [beta.shape[0] - 1, 1], dim=0)
            new_b = new_b_0.squeeze()
            
            layer.weight.data = (new_W + w).T.reshape(layer.weight.shape)
            layer.bias.data = new_b + b
            
        else:
            print(f'Processing convolutional layer without bias: {layer_name}')
            W_cat = w.cuda()
            quan_output_flat = quan_input_cols
            
            A = quan_output_flat
            tmp = (quan_output_flat @ W_cat)
            fp_output_flat = fp_output.permute(0, 2, 3, 1).reshape(tmp.shape)
            Y = fp_output_flat - tmp
            
            beta = torch.inverse(A.permute(1, 0) @ A + torch.eye(A.shape[1]).cuda() * num_of_inverse) @ A.permute(1, 0) @ Y
            
            new_W = beta
            layer.weight.data = (new_W + w).T.reshape(layer.weight.shape)
            
        torch.cuda.empty_cache()


class QuantBase(Module):
    def __init__(self, config):
        super().__init__()
        self.quant = True
        self.bit = config["bit"]
        
        # EMA configuration in main config
        beta_ema_default = config.get("beta_ema", 0.995)
        
        act_ema_config = {
            'enabled': config.get("running_stat_act", False),
            'beta': config.get("beta_act", beta_ema_default),
            'first_iter_init': True
        }
        weight_ema_config = {
            'enabled': config.get("running_stat_weight", False),
            'beta': config.get("beta_weight", beta_ema_default),
            'first_iter_init': True
        }

        self.weight_quantizer = FakeQuantizerWeight(self.bit, running_stat_config=weight_ema_config)
        self.input_quantizer = FakeQuantizerAct(self.bit, running_stat_config=act_ema_config)  # Renamed for compatibility
        
        self.alpha = torch.nn.Parameter(torch.tensor(config.get("smooth_alpha", 0.5)))
        
        # Weight replacement related
        self.weight_replacer = WeightReplacer(config.get("coe", 20000))
        self.fp_inputs_stored = []
        self.fp_outputs_stored = []
        self.replace_w_enabled = config.get("enable_replace_w", True)
        self.weight_replaced = False
        
        # Scale factor EMA settings
        self.use_scale = config.get("use_scale", False)
        self.scale = None
        self.running_stat_scale = config.get("running_stat_scale", False)
        self.first_iter_scale = True
        self.beta_scale = config.get("beta_scale", beta_ema_default)
        
        # New: option to recalculate scale per epoch
        self.recalc_scale_per_epoch = config.get("recalc_scale_per_epoch", False)
        self.last_epoch_scale_updated = -1  # Record epoch when scale was last updated
        self.verbose_scale_log = config.get("verbose_scale_log", False)  # Whether to show detailed scale logs

    def enable_replace_w(self, enable: bool = True):
        """Enable weight replacement functionality"""
        self.replace_w_enabled = enable
        self.weight_quantizer.enable_replace_w(enable)
        self.input_quantizer.enable_replace_w(enable)

    def store_fp_activation(self, input_data: Tensor, output_data: Tensor):
        """Store full precision activation values"""
        if self.replace_w_enabled and not self.weight_replaced:
            self.fp_inputs_stored.append(input_data.cpu().detach())
            self.fp_outputs_stored.append(output_data.cpu().detach())

    def apply_weight_replacement(self, layer_name: str = ""):
        """Apply weight replacement algorithm"""
        if not self.replace_w_enabled or self.weight_replaced or len(self.fp_inputs_stored) == 0:
            return
            
        # print(f"Applying weight replacement algorithm for {layer_name}...")
        
        if hasattr(self, 'in_channels'):  # Conv2d layer
            self.weight_replacer.replace_conv_weights(self, layer_name, self.fp_inputs_stored, self.fp_outputs_stored)
        elif hasattr(self, 'in_features'):  # Linear layer
            self.weight_replacer.replace_linear_weights(self, layer_name, self.fp_inputs_stored, self.fp_outputs_stored)
            
        self.weight_replaced = True
        # Clear stored activation values to save memory
        self.fp_inputs_stored.clear()
        self.fp_outputs_stored.clear()

    def get_weight_quantizer(self):
        return self.weight_quantizer

    def get_input_quantizer(self):  # Maintain compatibility
        return self.input_quantizer

    def set_quant_flag(self, enable: bool):
        self.quant = enable

    def set_require_grad(self, enable: bool):
        self.weight_quantizer.set_require_grad(enable, enable, enable)
        self.input_quantizer.set_require_grad(enable, enable, enable)

    def set_weight_bias_grad(self, enable: bool):
        if hasattr(self, 'weight'):
            self.weight.requires_grad = enable
        if hasattr(self, "bias") and self.bias is not None:
            self.bias.requires_grad = enable

    def get_quant_weight_bias(self):
        quant_weight = self.weight_quantizer(self.weight)
        return (quant_weight, self.bias)

    def _calculate_scale_factor(self, x: Tensor, weight: Tensor) -> Tensor:
        """Calculate optimal scale factor based on input and weight statistics."""
        if hasattr(self, "in_features"):  # Linear layer
            x_reshaped = x.view(-1, x.size(-1))
            alpha_x = torch.max(torch.abs(x_reshaped), dim=0)[0]
            alpha_w = torch.max(torch.abs(weight), dim=0)[0]
        elif hasattr(self, "in_channels"):  # Conv2d layer
            alpha_x = torch.max(torch.abs(x.view(x.size(0), x.size(1), -1)), dim=2)[0]
            alpha_x = torch.max(alpha_x, dim=0)[0]
            alpha_w = torch.max(torch.abs(weight.view(weight.size(0), weight.size(1), -1)), dim=2)[0]
            alpha_w = torch.max(alpha_w, dim=0)[0]
        else:
            alpha_x = torch.max(torch.abs(x)).item()
            alpha_w = torch.max(torch.abs(weight)).item()
            if isinstance(alpha_w, float) and alpha_w == 0.0:
                return torch.tensor(1.0, device=x.device)
            elif isinstance(alpha_w, torch.Tensor) and torch.all(alpha_w == 0):
                 return torch.ones_like(alpha_x, device=x.device)

        epsilon = 1e-8
        if isinstance(alpha_w, torch.Tensor):
            denominator = alpha_w.pow(1 - self.alpha) + epsilon
        else:
            denominator = alpha_w ** (1 - self.alpha) + epsilon

        calculated_scale = alpha_x.pow(self.alpha) / denominator
        return calculated_scale

    def _calibrate_quantizer(self, quantizer: FakeQuantizerBase, data_for_dobi: Tensor):
        """Calibrate a single quantizer (activation or weight) using DOBI."""
        if not quantizer.calibrated:
            lb, ub = DOBI(
                data_for_dobi,
                bit=self.bit,
                one_direction=quantizer.one_direction_search,
            )
            quantizer.set_params_lb_manually(lb)
            quantizer.set_params_ub_manually(ub)
            quantizer.calibrated = True

    def _apply_scale_and_calibrate(self, x: Tensor, weight: Tensor):
        """Apply scale factor calculation (possibly using EMA), then calibrate activation and weight using DOBI."""
        current_scale_tensor = None
        if self.use_scale:
            calculated_scale_this_step = self._calculate_scale_factor(x, weight).detach()
            if self.running_stat_scale:
                if self.first_iter_scale or self.scale is None or self.scale.shape != calculated_scale_this_step.shape:
                    self.scale = calculated_scale_this_step.clone()
                    self.first_iter_scale = False
                else:
                    beta_s_val = self.beta_scale.item() if isinstance(self.beta_scale, Tensor) else self.beta_scale
                    self.scale.data = beta_s_val * self.scale.data + (1 - beta_s_val) * calculated_scale_this_step
            else:
                self.scale = calculated_scale_this_step.clone()
            current_scale_tensor = self.scale

        # Calibrate activation quantizer
        x_for_quantizer_input = x
        if self.use_scale and current_scale_tensor is not None:
            scale_val = current_scale_tensor.to(x.device)
            if isinstance(scale_val, torch.Tensor):
                if hasattr(self, "in_features"):  # Linear layer
                    x_for_quantizer_input = x / scale_val
                elif hasattr(self, "in_channels"):  # Conv2d layer
                    scale_expanded_x = scale_val.view(1, -1, 1, 1).expand_as(x)
                    x_for_quantizer_input = x / scale_expanded_x
                else:  # Fallback
                    x_for_quantizer_input = x / scale_val
            else:  # Scalar scaling
                 x_for_quantizer_input = x / scale_val

        self._calibrate_quantizer(self.input_quantizer, x_for_quantizer_input)

        # Calibrate weight quantizer
        weight_for_quantizer_input = weight
        if self.use_scale and current_scale_tensor is not None:
            scale_val = current_scale_tensor.to(weight.device)
            if isinstance(scale_val, torch.Tensor):
                if hasattr(self, "in_features"):  # Linear layer
                    weight_for_quantizer_input = weight * scale_val
                elif hasattr(self, "in_channels"):  # Conv2d layer
                    if scale_val.ndim == 1 and weight.ndim == 4:  # Conv2D weights
                         scale_expanded_w = scale_val.view(1, -1, 1, 1) 
                    else:
                        scale_expanded_w = scale_val
                    weight_for_quantizer_input = weight * scale_expanded_w
                else:  # Fallback
                    weight_for_quantizer_input = weight * scale_val
            else:  # Scalar scaling
                weight_for_quantizer_input = weight * scale_val
        self._calibrate_quantizer(self.weight_quantizer, weight_for_quantizer_input)

    def _forward_scaled_quantization(self, x: Tensor, weight: Tensor, compute_func, *args) -> Tensor:
        """Perform forward pass with scaling and quantization."""
        x_scaled, weight_scaled = x, weight
        scale_applied = False

        if self.use_scale and self.scale is not None:
            current_scale = self.scale.to(x.device)
            if isinstance(current_scale, torch.Tensor):
                if hasattr(self, "in_features"):  # Linear layer
                    x_scaled = x / current_scale
                    weight_scaled = weight * current_scale.to(weight.device)
                elif hasattr(self, "in_channels"):  # Conv2d layer
                    scale_expanded_x = current_scale.view(1, -1, 1, 1).expand_as(x)
                    x_scaled = x / scale_expanded_x
                    scale_expanded_w = current_scale.view(1, -1, 1, 1).expand_as(weight)
                    weight_scaled = weight * scale_expanded_w.to(weight.device)
                else:  # Fallback
                    x_scaled = x / current_scale
                    weight_scaled = weight * current_scale.to(weight.device)
            else:  # Scalar scaling
                x_scaled = x / current_scale
                weight_scaled = weight * current_scale
            scale_applied = True

        quant_act = self.input_quantizer(x_scaled)
        quant_weight = self.weight_quantizer(weight_scaled)

        if scale_applied:
            current_scale = self.scale.to(x.device)
            if isinstance(current_scale, torch.Tensor):
                if hasattr(self, "in_features"):  # Linear layer
                    quant_act_restored = quant_act * current_scale
                    quant_weight_restored = quant_weight / current_scale.to(quant_weight.device)
                elif hasattr(self, "in_channels"):  # Conv2d layer
                    scale_expanded_x_restore = current_scale.view(1, -1, 1, 1).expand_as(quant_act)
                    quant_act_restored = quant_act * scale_expanded_x_restore
                    scale_expanded_w_restore = current_scale.view(1, -1, 1, 1).expand_as(quant_weight)
                    quant_weight_restored = quant_weight / scale_expanded_w_restore.to(quant_weight.device)
                else:  # Fallback
                    quant_act_restored = quant_act * current_scale
                    quant_weight_restored = quant_weight / current_scale.to(quant_weight.device)
            else:  # Scalar scaling
                quant_act_restored = quant_act * current_scale
                quant_weight_restored = quant_weight / current_scale
            return compute_func(quant_act_restored, quant_weight_restored, *args)
        else:
            return compute_func(quant_act, quant_weight, *args)

    def recalculate_scale_from_bounds(self, current_epoch: int = None):
        """
        Recalculate scale factor based on learned quantization bounds
        
        Args:
            current_epoch (int): Current epoch number to avoid duplicate calculations
        """
        if not self.use_scale or not self.recalc_scale_per_epoch:
            return
            
        # Avoid duplicate calculations in the same epoch
        if current_epoch is not None and current_epoch == self.last_epoch_scale_updated:
            return
            
        # Calculate new scale based on learned bounds
        device = next(self.parameters()).device
        
        # Get bounds of activation quantizer
        act_lb = self.input_quantizer.lower_bound.detach()
        act_ub = self.input_quantizer.upper_bound.detach()
        act_range = act_ub - act_lb
        
        # Get bounds of weight quantizer
        weight_lb = self.weight_quantizer.lower_bound.detach()
        weight_ub = self.weight_quantizer.upper_bound.detach()
        weight_range = weight_ub - weight_lb
        
        # Calculate optimal scale based on quantization ranges
        # Use smooth_alpha parameter to balance activation and weight effects
        epsilon = 1e-8
        
        # Check validity of input bounds
        if torch.isnan(act_range).any() or torch.isnan(weight_range).any():
            print(f"Warning: Detected NaN values in quantization ranges, skipping scale recalculation")
            return
            
        if (act_range <= 0).any() or (weight_range <= 0).any():
            print(f"Warning: Detected non-positive values in quantization ranges, skipping scale recalculation")
            return
        
        if hasattr(self, "in_features"):  # Linear layer
            # For linear layer, scale is a vector
            new_scale = (act_range.pow(self.alpha) / (weight_range.pow(1 - self.alpha) + epsilon)).to(device)
        elif hasattr(self, "in_channels"):  # Conv2d layer
            # For convolutional layer, scale is a vector 
            new_scale = (act_range.pow(self.alpha) / (weight_range.pow(1 - self.alpha) + epsilon)).to(device)
        else:
            # Scalar scale
            new_scale = (act_range.pow(self.alpha) / (weight_range.pow(1 - self.alpha) + epsilon)).to(device)
        
        # Check validity of calculated result
        if torch.isnan(new_scale).any() or torch.isinf(new_scale).any():
            print(f"Warning: Calculated new scale contains NaN or Inf values, skipping update")
            return
            
        # Limit scale range to prevent overly extreme values
        scale_min = 0.1   # Minimum scale value
        scale_max = 10.0  # Maximum scale value
        new_scale = torch.clamp(new_scale, min=scale_min, max=scale_max)
        
        # Update scale
        if self.scale is None:
            self.scale = new_scale.clone()
        else:
            # If running_stat_scale is enabled, use EMA to update
            if self.running_stat_scale:
                beta_s_val = self.beta_scale.item() if isinstance(self.beta_scale, Tensor) else self.beta_scale
                self.scale.data = beta_s_val * self.scale.data + (1 - beta_s_val) * new_scale
            else:
                self.scale.data = new_scale.clone()
        
        # Update record
        if current_epoch is not None:
            self.last_epoch_scale_updated = current_epoch
            
        # Log
        if hasattr(new_scale, 'mean'):
            if new_scale.numel() > 1:  # Vector scale
                scale_mean = new_scale.mean().item()
                scale_std = new_scale.std().item()
                if self.verbose_scale_log:
                    print(f"Scale recalculation complete - Mean: {scale_mean:.6f}, Std: {scale_std:.6f}")
            else:  # Scalar scale (numel() == 1)
                scale_value = new_scale.item()
                if self.verbose_scale_log:
                    print(f"Scale recalculation complete - Value: {scale_value:.6f}")
        else:
            if self.verbose_scale_log:
                print(f"Scale recalculation complete - Value: {new_scale.item():.6f}")

    def get_scale_info(self):
        """Get detailed information about scale parameters"""
        if not self.use_scale or self.scale is None:
            return None
            
        scale_info = {
            'enabled': self.use_scale,
            'recalc_per_epoch': self.recalc_scale_per_epoch,
            'running_stat': self.running_stat_scale,
            'last_updated_epoch': self.last_epoch_scale_updated
        }
        
        if hasattr(self.scale, 'mean'):
            if self.scale.numel() > 1:  # Vector scale
                scale_info.update({
                    'mean': self.scale.mean().item(),
                    'std': self.scale.std().item(), 
                    'min': self.scale.min().item(),
                    'max': self.scale.max().item(),
                    'shape': list(self.scale.shape)
                })
            else:  # Scalar scale
                scale_info.update({
                    'value': self.scale.item(),
                    'shape': list(self.scale.shape)
                })
        else:
            scale_info.update({
                'value': self.scale.item() if self.scale.numel() == 1 else self.scale.tolist()
            })
            
        return scale_info


class QuantLinear(QuantBase):
    def __init__(self, config):
        super().__init__(config)

    def load_values(self, value):
        min_value, max_value = value
        self.input_quantizer.set_params_lb_manually(min_value)
        self.input_quantizer.set_params_ub_manually(max_value)

    def set_param(self, linear: Linear):
        """Must be called before forward."""
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = Parameter(linear.weight.data.clone())

        if linear.bias is not None:
            self.bias = Parameter(linear.bias.data.clone())
        else:
            self.bias = linear.bias

    def forward(self, x):
        if not self.quant:
            output = F.linear(x, self.weight, self.bias)
            # If weight replacement is enabled and not replaced, store full precision activation
            if self.replace_w_enabled and not self.weight_replaced:
                self.store_fp_activation(x, output)
            return output

        # Step 1: If weight replacement is enabled and not replaced, perform weight replacement first
        if self.replace_w_enabled and not self.weight_replaced and len(self.fp_inputs_stored) > 0:
            self.apply_weight_replacement("QuantLinear")

        self._apply_scale_and_calibrate(x, self.weight)

        def linear_compute_wrapper(q_act, q_weight, bias_arg):
            return F.linear(q_act, q_weight, bias_arg)

        return self._forward_scaled_quantization(
            x, self.weight, linear_compute_wrapper, self.bias
        )


class QuantLinearQKV(Module):
    def __init__(self, config):
        super().__init__()
        self.q = QuantLinear(config)
        self.k = QuantLinear(config)
        self.v = QuantLinear(config)

    def load_values(self, value):
        min_value, max_value = value
        self.q.input_quantizer.set_params_lb_manually(min_value)
        self.q.input_quantizer.set_params_ub_manually(max_value)
        self.k.input_quantizer.set_params_lb_manually(min_value)
        self.k.input_quantizer.set_params_ub_manually(max_value)
        self.v.input_quantizer.set_params_lb_manually(min_value)
        self.v.input_quantizer.set_params_ub_manually(max_value)

    def enable_replace_w(self, enable: bool = True):
        """Enable weight replacement functionality"""
        self.q.enable_replace_w(enable)
        self.k.enable_replace_w(enable)
        self.v.enable_replace_w(enable)

    def set_quant_flag(self, enable: bool):
        self.q.set_quant_flag(enable)
        self.k.set_quant_flag(enable)
        self.v.set_quant_flag(enable)

    def set_require_grad(self, enable: bool):
        self.q.set_require_grad(enable)
        self.k.set_require_grad(enable)
        self.v.set_require_grad(enable)

    def set_weight_bias_grad(self, enable: bool):
        self.q.set_weight_bias_grad(enable)
        self.k.set_weight_bias_grad(enable)
        self.v.set_weight_bias_grad(enable)

    def get_quant_weight_bias(self):
        w_q, b_q = self.q.get_quant_weight_bias()
        w_k, b_k = self.k.get_quant_weight_bias()
        w_v, b_v = self.v.get_quant_weight_bias()

        quant_weight = torch.cat([w_q, w_k, w_v], dim=0)
        if b_q is not None:
            bias = torch.cat([b_q, b_k, b_v])

        return (quant_weight, bias)

    def set_param(self, linear: Linear):
        """Must be called before forward."""
        self.in_features = linear.in_features
        self.out_features = linear.out_features // 3

        linear_q = Linear(
            self.in_features, self.out_features, bias=linear.bias is not None
        )
        linear_k = Linear(
            self.in_features, self.out_features, bias=linear.bias is not None
        )
        linear_v = Linear(
            self.in_features, self.out_features, bias=linear.bias is not None
        )

        linear_q.weight.data, linear_k.weight.data, linear_v.weight.data = (
            linear.weight.data.clone().reshape(3, self.in_features, self.out_features)
        )

        if linear.bias is not None:
            linear_q.bias.data, linear_k.bias.data, linear_v.bias.data = (
                linear.bias.data.clone().reshape(3, self.out_features)
            )

        self.q.set_param(linear_q)
        self.k.set_param(linear_k)
        self.v.set_param(linear_v)

    def forward(self, x):
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        return torch.cat([q, k, v], dim=-1)


class QuantConv2d(QuantBase):
    def __init__(self, config):
        super().__init__(config)

    def set_param(self, conv: Conv2d):
        """Must be called before forward."""
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.conv_kwargs = {
            "stride": conv.stride,
            "padding": conv.padding,
            "dilation": conv.dilation,
            "groups": conv.groups,
        }
        self.weight = Parameter(conv.weight.data.clone())
        if conv.bias is not None:
            self.bias = Parameter(conv.bias.data.clone())
        else:
            self.bias = conv.bias

    def forward(self, x):
        if not self.quant:
            output = F.conv2d(x, self.weight, self.bias, **self.conv_kwargs)
            # If weight replacement is enabled and not replaced, store full precision activation
            if self.replace_w_enabled and not self.weight_replaced:
                self.store_fp_activation(x, output)
            return output

        # Step 1: If weight replacement is enabled and not replaced, perform weight replacement first
        if self.replace_w_enabled and not self.weight_replaced and len(self.fp_inputs_stored) > 0:
            self.apply_weight_replacement("QuantConv2d")

        self._apply_scale_and_calibrate(x, self.weight)

        def conv_compute_wrapper(q_act, q_weight, bias_arg, conv_kwargs_arg):
            return F.conv2d(q_act, q_weight, bias_arg, **conv_kwargs_arg)

        return self._forward_scaled_quantization(
            x, self.weight, conv_compute_wrapper, self.bias, self.conv_kwargs
        )


# New utility functions for managing weight replacement process
def set_quant_state(model, input_quant=False, weight_quant=False):
    """Set quantization state for the model"""
    for name, module in model.named_modules():
        if hasattr(module, 'input_quantizer'):
            module.input_quantizer.identity = not input_quant
        if hasattr(module, 'weight_quantizer'):
            module.weight_quantizer.set_int_quant(weight_quant)


def enable_replace_w_for_model(model, enable=True, coe=20000):
    """Enable weight replacement functionality for the entire model"""
    for name, module in model.named_modules():
        if isinstance(module, (QuantLinear, QuantConv2d, QuantLinearQKV)):
            if hasattr(module, 'enable_replace_w'):
                module.enable_replace_w(enable)
            # Update coefficient of weight replacer
            if hasattr(module, 'weight_replacer'):
                module.weight_replacer.coe = coe


