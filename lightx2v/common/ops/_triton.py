"""Optional Triton support for pointwise kernels."""

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

TRITON_POINTWISE_DEVICES = ("cuda", "xpu", "npu") if triton is not None else ()

_ACL_FORMAT_ND = 2
_NPU_VECTORCORE_CACHE: dict[int, int] = {}


def is_plain_npu_nd(*tensors) -> bool:
    """Return True if all operands share a device and any NPU operands use plain ND storage."""
    non_none = [t for t in tensors if t is not None]
    if not non_none:
        return True
    first_dev = non_none[0].device
    if any(t.device != first_dev for t in non_none):
        return False
    if first_dev.type != "npu":
        return True
    if torch_npu is None or torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return False
    return all(not t.is_meta and t.layout == torch.strided and int(torch_npu.get_npu_format(t)) == _ACL_FORMAT_ND for t in non_none)


def npu_num_vectorcore(device_index: int) -> int:
    """Query and cache Ascend NPU vector core count for persistent Triton grids."""
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40
