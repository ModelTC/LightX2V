from abc import ABCMeta, abstractmethod

import torch

from lightx2v.common.ops.compute_stats import convolution_flops
from lightx2v.common.workload_stats import CoreOpStatistics
from lightx2v.utils.registry_factory import CONV2D_WEIGHT_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


class Conv2dWeightTemplate(CoreOpStatistics, metaclass=ABCMeta):
    compute_family = "convolution"

    def compute_stats(self, arguments, output):
        x = arguments["input_tensor"]
        return {
            "shape": {"input": list(x.shape), "weight": list(self.weight.shape), "output": list(output.shape), "groups": self.groups},
            "work": {
                "logical_flops": convolution_flops(output.numel(), self.weight.shape),
                "definition": "2*output_elements*weight_input_channels_per_group*kernel_volume; includes padded MACs; excludes bias",
            },
        }

    def __init__(self, weight_name, bias_name, stride, padding, dilation, groups):
        self.weight_name = weight_name
        self.bias_name = bias_name
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.config = {}

    @abstractmethod
    def load(self, weight_dict):
        pass

    @abstractmethod
    def apply(self, input_tensor):
        pass

    def set_config(self, config=None):
        if config is not None:
            self.config = config


@CONV2D_WEIGHT_REGISTER("Default")
class Conv2dWeight(Conv2dWeightTemplate):
    def __init__(self, weight_name, bias_name, stride=1, padding=0, dilation=1, groups=1):
        super().__init__(weight_name, bias_name, stride, padding, dilation, groups)

    def load(self, weight_dict):
        self.weight = weight_dict[self.weight_name].to(AI_DEVICE)
        self.bias = weight_dict[self.bias_name].to(AI_DEVICE) if self.bias_name is not None else None

    def apply(self, input_tensor):
        input_tensor = torch.nn.functional.conv2d(input_tensor, weight=self.weight, bias=self.bias, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)
        return input_tensor

    def to_cpu(self, non_blocking=False):
        self.weight = self.weight.cpu(non_blocking=non_blocking)
        if self.bias is not None:
            self.bias = self.bias.cpu(non_blocking=non_blocking)

    def to_cuda(self, non_blocking=False):
        self.weight = self.weight.to(AI_DEVICE, non_blocking=non_blocking)
        if self.bias is not None:
            self.bias = self.bias.to(AI_DEVICE, non_blocking=non_blocking)

    def state_dict(self, destination=None):
        if destination is None:
            destination = {}
        destination[self.weight_name] = self.weight.cpu().detach().clone()
        if self.bias is not None:
            destination[self.bias_name] = self.bias.cpu().detach().clone()
        return destination


@CONV2D_WEIGHT_REGISTER("Default-ForceFp32")
class Conv2dWeightForceFp32(Conv2dWeight):
    """Conv2d variant that always keeps weights in fp32.

    Mirror of ``MMWeightForceFp32`` for the Conv2d side — used for DPT
    ``scratch.output_conv2`` which the upstream pipeline explicitly runs
    fp32 (see dense_head.py ``.float().contiguous()`` before the conv).
    """

    def load(self, weight_dict):
        super().load(weight_dict)
        self.weight = self.weight.to(torch.float32)
        if self.bias is not None:
            self.bias = self.bias.to(torch.float32)

    def apply(self, input_tensor):
        # Source pipeline explicitly upcasts to fp32 before the conv, but
        # defend the invariant anyway: if the caller passes bf16 / fp16
        # tensors, cast up so conv2d's dtype check doesn't trip.
        if input_tensor.dtype != self.weight.dtype:
            input_tensor = input_tensor.to(self.weight.dtype)
        return torch.nn.functional.conv2d(
            input_tensor,
            weight=self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
