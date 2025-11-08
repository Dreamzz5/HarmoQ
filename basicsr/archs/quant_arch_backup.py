from typing import Any
from torch.nn import Module, Linear, Parameter, Conv2d, ReLU
import torch
from torch import Tensor, FloatTensor
from torch.autograd import Function
from torch.autograd.function import _ContextMethodMixin
from functools import partial
import torch.nn.functional as F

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
    # print(f'Calibrated:{calibrated_num}/{total_num}')

    return float(best_lb), float(best_ub)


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

        global total_num
        total_num += 1
        
        # print(f'Calibrated:{calibrated_num}/{total_num}')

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

    def _quantize(self, x: torch.Tensor, lower_bound: Tensor, upper_bound: Tensor, n_bits: Tensor) -> Tensor:
        """Auxiliary function for core quantization logic."""
        # (u-l)/(2^n-1)
        s = (upper_bound - lower_bound) / (torch.pow(2, n_bits) - 1)
        # clip(x,l,u)
        c = self.clip(x, lower_bound, upper_bound)
        # Integer value \in [0,2^n-1]
        r = self.round((c - lower_bound) / s)
        return s * r + lower_bound

    def _calibrate(self, x: torch.Tensor):
        """If not calibrated and not using running_stat, calibrate quantization parameters."""
        if not self.calibrated and not self.running_stat:
            lb, rb = DOBI(x, bit=self.n_bit, one_direction=self.one_direction_search)
            self.set_params_lb_manually(lb)
            self.set_params_ub_manually(rb)
            self.calibrated = True
            return True, x # Indicates calibration was performed and returns original x
        return False, x # Indicates no calibration was performed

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
            # If int(n_bits_effective.item()) is not a key in self.bit2bound,
            # this will raise a KeyError, which is the expected behavior after removing the try-except block.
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

    def forward(self, x: torch.Tensor) -> Tensor: # x is weight tensor
        # Try DOBI calibration (skip if self.running_stat is True or already calibrated)
        self._calibrate(x)

        if self.running_stat:
            self._update_bounds_running_stats(x) # Update bounds using EMA

        if self.size_of_input is None:
            self.size_of_input = x.numel()

        n_bits_effective = self.n_bit if not self.int_quant else self.round(self.n_bit)
        
        # If use_bit2bound is True, _update_bounds_from_bit2bound might override DOBI/EMA.
        # This order means DOBI/EMA is primary, then if a bit width is specified in bit2bound, it can override.
        self._update_bounds_from_bit2bound(n_bits_effective) 
            
        return self._quantize(x, self.lower_bound, self.upper_bound, n_bits_effective)


class FakeQuantizerAct(FakeQuantizerBase):
    def __init__(self, bit=4, running_stat_config=None) -> None:
        """
        If dynamic, bound will be minmax of input values.
        dynamic is only for act.
        If running_stat, bound will be set by moving average (inherited from FakeQuantizerBase).
        """
        super(FakeQuantizerAct, self).__init__(bit=bit, running_stat_config=running_stat_config)
        # self.running_stat, self.first_iter, self.beta are now inherited from FakeQuantizerBase
        # and initialized via running_stat_config

        self.dynamic = False # Specific to Act
        self.identity = False # Specific to Act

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
            """
            Use min,max as clipping bounds
            TODO: Use other observers later.
            """
            lb_dynamic = torch.min(x).detach()
            ub_dynamic = torch.max(x).detach()
            n_bits_dynamic = n_bits_effective.detach() # Use effective n_bits
            return self._quantize(x, lb_dynamic, ub_dynamic, n_bits_dynamic)

        if self.running_stat: # running_stat is inherited
            self._update_bounds_running_stats(x) # Call base class method
            return x # Return original x after updating running stats, unless it's not dynamic, then quantize later

        # If not dynamic and not running_stat (or running_stat just updated bounds but not quantized here)
        self._update_bounds_from_bit2bound(n_bits_effective)
        return self._quantize(x, self.lower_bound, self.upper_bound, n_bits_effective)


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
        self.act_quantizer = FakeQuantizerAct(self.bit, running_stat_config=act_ema_config)
        
        self.alpha = torch.nn.Parameter(torch.tensor(config.get("smooth_alpha", 0.5)))
        
        # Scale factor EMA setting
        self.use_scale = config.get("use_scale", True)
        self.scale = None # Will store scale tensor (scalar or per channel)
        self.running_stat_scale = config.get("running_stat_scale", False)
        self.first_iter_scale = True
        self.beta_scale = config.get("beta_scale", beta_ema_default)

    def get_weight_quantizer(self):
        return self.weight_quantizer

    def get_act_quantizer(self):
        return self.act_quantizer

    def set_quant_flag(self, enable: bool):
        self.quant = enable

    def set_require_grad(self, enable: bool):
        self.weight_quantizer.set_require_grad(enable, enable, enable)
        self.act_quantizer.set_require_grad(enable, enable, enable)

    def set_weight_bias_grad(self, enable: bool):
        self.weight.requires_grad = enable
        if hasattr(self, "bias") and self.bias is not None:
            self.bias.requires_grad = enable

    def get_quant_weight_bias(self):
        quant_weight = self.weight_quantizer(self.weight)
        return (quant_weight, self.bias)

    def _calculate_scale_factor(self, x: Tensor, weight: Tensor) -> Tensor:
        """Calculate optimal scale factor based on input and weight statistics."""
        if hasattr(self, "in_feature"):  # Linear layer
            x_reshaped = x.view(-1, x.size(-1))
            alpha_x = torch.max(torch.abs(x_reshaped), dim=0)[0]
            alpha_w = torch.max(torch.abs(weight), dim=0)[0]
        elif hasattr(self, "in_channels"):  # Conv2d layer
            alpha_x = torch.max(torch.abs(x.view(x.size(0), x.size(1), -1)), dim=2)[0]
            alpha_x = torch.max(alpha_x, dim=0)[0]
            alpha_w = torch.max(torch.abs(weight.view(weight.size(0), weight.size(1), -1)), dim=2)[0]
            alpha_w = torch.max(alpha_w, dim=0)[0]
        else: # Unknown layer type or fallback for scalar scaling
            alpha_x = torch.max(torch.abs(x)).item()
            alpha_w = torch.max(torch.abs(weight)).item()
            # Ensure alpha_w is not zero to prevent division by zero
            if isinstance(alpha_w, float) and alpha_w == 0.0:
                # Handle alpha_w being zero, e.g., by setting scale to 1 or a default value
                return torch.tensor(1.0, device=x.device) # Or as an error/warning
            elif isinstance(alpha_w, torch.Tensor) and torch.all(alpha_w == 0):
                 return torch.ones_like(alpha_x, device=x.device)

        # Ensure alpha_w is not zero to prevent division by zero
        # If alpha_w might be zero and self.alpha is not 1, add a small epsilon
        epsilon = 1e-8
        if isinstance(alpha_w, torch.Tensor):
            denominator = alpha_w.pow(1 - self.alpha) + epsilon
        else: # float
            denominator = alpha_w ** (1 - self.alpha) + epsilon

        calculated_scale = alpha_x.pow(self.alpha) / denominator
        return calculated_scale

    def _calibrate_quantizer(self, quantizer: FakeQuantizerBase, data_for_dobi: Tensor):
        """Calibrate a single quantizer (activation or weight) using DOBI."""
        if not quantizer.calibrated:
            lb, ub = DOBI(
                data_for_dobi,
                bit=self.bit, # Use self.bit from QuantBase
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
            else: # Not running_stat_scale, directly assign
                self.scale = calculated_scale_this_step.clone()
            current_scale_tensor = self.scale

        # Calibrate activation quantizer
        x_for_quantizer_input = x
        if self.use_scale and current_scale_tensor is not None:
            scale_val = current_scale_tensor.to(x.device)
            if isinstance(scale_val, torch.Tensor):
                if hasattr(self, "in_feature"): # Linear layer
                    x_for_quantizer_input = x / scale_val
                elif hasattr(self, "in_channels"): # Conv2d layer
                    scale_expanded_x = scale_val.view(1, -1, 1, 1).expand_as(x)
                    x_for_quantizer_input = x / scale_expanded_x
                else: # Fallback
                    x_for_quantizer_input = x / scale_val
            else: # Scalar scaling (should not happen if _calculate_scale_factor always returns a tensor)
                 x_for_quantizer_input = x / scale_val
        # self.act_quantizer._calibrate or self.act_quantizer._update_bounds_running_stats will be called in its forward
        # Here we only prepare the input for DOBI (if called directly).
        # DOBI calls are inside self._calibrate_quantizer, which is called if act_quantizer.running_stat is False.
        self._calibrate_quantizer(self.act_quantizer, x_for_quantizer_input)

        # Calibrate weight quantizer
        weight_for_quantizer_input = weight
        if self.use_scale and current_scale_tensor is not None:
            scale_val = current_scale_tensor.to(weight.device)
            if isinstance(scale_val, torch.Tensor):
                if hasattr(self, "in_feature"): # Linear layer
                    weight_for_quantizer_input = weight * scale_val
                elif hasattr(self, "in_channels"): # Conv2d layer
                    # Ensure scale_val shape is correct for broadcasting with weight
                    # If scale is per input channel (common for SmoothQuant style)
                    # Weight shape: (out_channels, in_channels/groups, kH, kW)
                    # Scale shape: (in_channels,)
                    # We need to expand scale to match the in_channels dimension of weight.
                    # Assuming Conv2d's scale is (in_channels), based on the logic for alpha_x in _calculate_scale_factor
                    if scale_val.ndim == 1 and weight.ndim == 4: # Conv2D weight
                         # scale_val (C_in) -> (1, C_in, 1, 1) to broadcast with (C_out, C_in/groups, kH, kW)
                        scale_expanded_w = scale_val.view(1, -1, 1, 1) 
                    else: # Fallback or if scale_val already matches
                        scale_expanded_w = scale_val
                    weight_for_quantizer_input = weight * scale_expanded_w
                else: # Fallback
                    weight_for_quantizer_input = weight * scale_val
            else: # Scalar scaling
                weight_for_quantizer_input = weight * scale_val
        self._calibrate_quantizer(self.weight_quantizer, weight_for_quantizer_input)


    def _forward_scaled_quantization(self, x: Tensor, weight: Tensor, compute_func, *args) -> Tensor:
        """Perform forward pass with scaling and quantization."""
        x_scaled, weight_scaled = x, weight
        scale_applied = False

        if self.use_scale and self.scale is not None: # self.scale is a scale that might have been EMA processed
            current_scale = self.scale.to(x.device)
            if isinstance(current_scale, torch.Tensor):
                if hasattr(self, "in_feature"):  # Linear layer
                    x_scaled = x / current_scale
                    weight_scaled = weight * current_scale.to(weight.device) # Ensure scale is on weight's device for multiplication
                elif hasattr(self, "in_channels"):  # Conv2d layer
                    scale_expanded_x = current_scale.view(1, -1, 1, 1).expand_as(x)
                    x_scaled = x / scale_expanded_x
                    scale_expanded_w = current_scale.view(1, -1, 1, 1).expand_as(weight)
                    weight_scaled = weight * scale_expanded_w.to(weight.device)
                else: # Fallback
                    x_scaled = x / current_scale
                    weight_scaled = weight * current_scale.to(weight.device)
            else:  # Scalar scaling
                x_scaled = x / current_scale
                weight_scaled = weight * current_scale
            scale_applied = True

        quant_act = self.act_quantizer(x_scaled)
        quant_weight = self.weight_quantizer(weight_scaled)

        # If scaling was applied, calculate the ideal version that should be used
        # then restore, but the current quantizer quantizes the scaled version.
        # compute_func's output will be based on these quantized scaled versions.
        # Original logic restores scaling before and after compute_func.
        # If scaling was applied, let's stick to the original restore logic.

        if scale_applied:
            # This part is tricky: if quant_act and quant_weight are already quantized
            # results of scaled input, then applying compute_func and then restoring scaling might be complex.
            # Original code restores scaling to quant_act and quant_weight before compute_func.
            # Let's copy it more closely.
            current_scale = self.scale.to(x.device)
            if isinstance(current_scale, torch.Tensor):
                if hasattr(self, "in_feature"): # Linear layer
                    quant_act_restored = quant_act * current_scale
                    quant_weight_restored = quant_weight / current_scale.to(quant_weight.device)
                elif hasattr(self, "in_channels"): # Conv2d layer
                    scale_expanded_x_restore = current_scale.view(1, -1, 1, 1).expand_as(quant_act)
                    quant_act_restored = quant_act * scale_expanded_x_restore
                    scale_expanded_w_restore = current_scale.view(1, -1, 1, 1).expand_as(quant_weight)
                    quant_weight_restored = quant_weight / scale_expanded_w_restore.to(quant_weight.device)
                else: # Fallback
                    quant_act_restored = quant_act * current_scale
                    quant_weight_restored = quant_weight / current_scale.to(quant_weight.device)
            else: # Scalar scaling
                quant_act_restored = quant_act * current_scale
                quant_weight_restored = quant_weight / current_scale
            return compute_func(quant_act_restored, quant_weight_restored, *args)
        else:
            # Scaling not applied, use quantized tensors directly
            return compute_func(quant_act, quant_weight, *args)


class QuantLinear(QuantBase):
    def __init__(self, config):
        super().__init__(config)

    def load_values(self, value):
        min_value, max_value = value
        self.act_quantizer.set_params_lb_manually(min_value)
        self.act_quantizer.set_params_ub_manually(max_value)

    def set_param(self, linear: Linear):
        """
        Must be called before forward.
        """
        self.in_feature = linear.in_features
        self.out_feature = linear.out_features
        self.weight = Parameter(linear.weight.data.clone())

        if linear.bias is not None:
            self.bias = Parameter(linear.bias.data.clone())
        else:
            self.bias = linear.bias

    def forward(self, x):
        if not self.quant:
            return F.linear(x, self.weight, self.bias)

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
        self.q.act_quantizer.set_params_lb_manually(min_value)
        self.q.act_quantizer.set_params_ub_manually(max_value)
        self.k.act_quantizer.set_params_lb_manually(min_value)
        self.k.act_quantizer.set_params_ub_manually(max_value)
        self.v.act_quantizer.set_params_lb_manually(min_value)
        self.v.act_quantizer.set_params_ub_manually(max_value)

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
        """
        Must be called before forward.
        """
        self.in_feature = linear.in_features
        self.out_feature = linear.out_features // 3

        linear_q = Linear(
            self.in_feature, self.out_feature, bias=linear.bias is not None
        )
        linear_k = Linear(
            self.in_feature, self.out_feature, bias=linear.bias is not None
        )
        linear_v = Linear(
            self.in_feature, self.out_feature, bias=linear.bias is not None
        )

        linear_q.weight.data, linear_k.weight.data, linear_v.weight.data = (
            linear.weight.data.clone().reshape(3, self.in_feature, self.out_feature)
        )

        if linear.bias is not None:
            linear_q.bias.data, linear_k.bias.data, linear_v.bias.data = (
                linear.bias.data.clone().reshape(3, self.out_feature)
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
        """
        Must be called before forward.
        """
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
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
            return F.conv2d(x, self.weight, self.bias, **self.conv_kwargs)

        self._apply_scale_and_calibrate(x, self.weight)

        def conv_compute_wrapper(q_act, q_weight, bias_arg, conv_kwargs_arg):
            return F.conv2d(q_act, q_weight, bias_arg, **conv_kwargs_arg)

        return self._forward_scaled_quantization(
            x, self.weight, conv_compute_wrapper, self.bias, self.conv_kwargs
        )
