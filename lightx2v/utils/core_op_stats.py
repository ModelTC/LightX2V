"""Core-op statistics entry; MM, attention, conv, and MoE bases provide the formulas.

Subclasses still implement apply. Install a default-off diagnostic branch without changing arguments or returns.
WorkloadStats collects diagnostic facts; profile_ops accumulates work for the current thread.
"""

import threading
from functools import wraps
from inspect import signature

from lightx2v.utils import workload_stats

ops_local = threading.local()


def auxiliary_gemm(method):
    """Count the adapter's matmuls without treating them as evidence for the base GEMM."""

    @wraps(method)
    def call(self, input_tensor):
        counter = getattr(ops_local, "counter", None)
        if counter is None:
            return method(self, input_tensor)
        before = counter.observations
        try:
            return method(self, input_tensor)
        finally:
            counter.observations = before

    return call


def quantized_linear_stats(apply):
    """One fused GEMM whose quantized A and B both use the loaded weight dtype."""

    @wraps(apply)
    def call(self, input_tensor):
        counter = getattr(ops_local, "counter", None)
        if counter is None or counter.inside_owner or not counter.on_device(input_tensor):
            return apply(self, input_tensor)
        output = counter.call_owned(apply, self, input_tensor)
        counter.add_linear(input_tensor, output, self.weight.dtype, self.weight.dtype)
        return output

    return call


def _observed(method):
    parameters = signature(method)

    def diagnostic(self, *args, **kwargs):
        return workload_stats.capture_core_op(self, method, parameters, args, kwargs)

    @wraps(method)
    def call(self, *args, **kwargs):
        apply = diagnostic if workload_stats.enabled(self.compute_family) else method
        counter = getattr(ops_local, "counter", None)
        if counter is None:
            return apply(self, *args, **kwargs)
        return counter.call_core(self, apply, parameters, args, kwargs)

    return call


class CoreOpStatistics:
    compute_family = None
    compute_methods = ("apply",)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Wrap only entrypoints implemented by this class at creation; leave inherited wrappers intact.
        # Attention also declares apply_with_lse to cover the compute entry actually used by Ring.
        for name in cls.compute_methods:
            method = cls.__dict__.get(name)
            if method is not None and not getattr(method, "__isabstractmethod__", False):
                setattr(cls, name, _observed(method))

    def compute_stats(self, arguments, output):
        """Return a reason for unsupported contracts; sessions must not infer FLOPs from class names."""
        return {"unsupported_reason": "this core op has no compute contract"}
