from abc import ABCMeta, abstractmethod

import torch
import torch.distributed as dist
from safetensors import safe_open

from lightx2v.common.ops.utils import *
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v.utils.registry_factory import RMS_WEIGHT_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.offload.weight_storage import FloatingWeightStorage, StorageDescription

from .compile_ops import mean_square, rms_norm_from_sum, sum_square

try:
    from magi_compiler import magi_register_custom_op
except ImportError:
    magi_register_custom_op = None

from lightx2v.common.magi_custom_op_mode import use_magi_custom_ops

try:
    from .triton_ops import fused_qk_rms_norm
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    fused_qk_rms_norm = None


class RMSWeightTemplate(FloatingWeightStorage, metaclass=ABCMeta):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        self.weight_name = weight_name
        self.eps = eps
        self.create_cuda_buffer = create_cuda_buffer
        self.create_cpu_buffer = create_cpu_buffer
        self.lazy_load = lazy_load
        self.lazy_load_file = lazy_load_file
        self.is_post_adapter = is_post_adapter
        self.infer_dtype = GET_DTYPE()
        self.sensitive_layer_dtype = GET_SENSITIVE_DTYPE()
        self.config = {}
        self.lora_prefix = lora_prefix
        self.lora_path = lora_path
        self._block_diffs = None
        self.has_lora_branch = False
        self._get_base_attrs_mapping()
        self._get_lora_attr_mapping()

    def _get_base_attrs_mapping(self):
        self.base_attrs = []
        if self.weight_name is not None:
            self.base_attrs.append((self.weight_name, "weight", False))
        else:
            self.weight = None

    def describe_storage(self, metadata):
        description = super().describe_storage(metadata)
        if not self.has_diff:
            return description
        return StorageDescription(description.tensors, (("weight_diff", self.weight_diff_name),))

    def _get_lora_attr_mapping(self):
        if self.weight_name is not None:
            _, _, _, self.weight_diff_name, _ = build_lora_and_diff_names(self.weight_name, self.lora_prefix)
            self.lora_attrs = {
                "weight_diff": "weight_diff_name",
            }
        else:
            self.weight_diff_name = None
            self.lora_attrs = {}

    @property
    def has_diff(self):
        return hasattr(self, "weight_diff")

    def _get_actual_weight(self):
        if self.weight is None or not self.has_diff:
            return self.weight
        if self.weight_diff.device != self.weight.device or self.weight_diff.dtype != self.weight.dtype:
            self.weight_diff = self.weight_diff.to(device=self.weight.device, dtype=self.weight.dtype)
        return self.weight + self.weight_diff

    def register_diff(self, weight_dict):
        if self.weight_diff_name is None:
            return
        if self.lazy_load and self.create_cpu_buffer:
            # A prefetch slot serves many blocks. Keep only this norm's deltas from the active adapter.
            target = resolve_block_name(self.weight_diff_name, 0)
            self._block_diffs = {name: value.cpu() for name, value in weight_dict.items() if name.endswith(".diff") and resolve_block_name(name, 0) == target}
        elif self.lazy_load and not self.create_cuda_buffer:
            return
        self._set_weight_diff(weight_dict.get(self.weight_diff_name))

    def update_lora(self, weight_dict, lora_strength=1):
        self.register_diff(weight_dict)

    def remove_lora(self):
        self.register_diff({})

    def load(self, weight_dict):
        if not self.create_cuda_buffer and not self.create_cpu_buffer and not self.lazy_load:
            device_tensors, pin_tensors = create_default_tensors(self.base_attrs, weight_dict)
            self.weight = device_tensors.get("weight")
            self.pin_weight = pin_tensors.get("weight")
        elif self.create_cuda_buffer:
            result = create_cuda_buffers(
                self.base_attrs,
                weight_dict,
                self.lazy_load,
                self.lazy_load_file,
                dtype=self.infer_dtype,
            )
            self.weight_cuda_buffer = result.get("weight")
        elif self.create_cpu_buffer:
            result = create_cpu_buffers(self.base_attrs, self.lazy_load_file, dtype=self.infer_dtype)
            self.pin_weight = result.get("weight")
            self.weight = None

    def set_config(self, config=None):
        if config is not None:
            self.config = config

    def to_cuda(self, non_blocking=False):
        move_attr_to_cuda(self, self.base_attrs, self.lora_attrs, non_blocking)

    def to_cpu(self, non_blocking=False):
        move_attr_to_cpu(self, self.base_attrs, self.lora_attrs, non_blocking)

    def state_dict(self, destination=None):
        return state_dict(self, self.base_attrs, self.lora_attrs, destination)

    def load_state_dict(self, destination, block_index, adapter_block_index=None):
        load_state_dict(self, self.base_attrs, {}, destination, block_index, adapter_block_index)
        if self.weight_diff_name is not None:
            self._load_block_diff(block_index, destination)

    def _set_weight_diff(self, diff):
        # Offload slots own their copies and may alternate between blocks with and without a delta.
        if diff is None:
            if self.has_diff:
                del self.weight_diff
        elif not self.create_cuda_buffer and not self.create_cpu_buffer:
            self.weight_diff = diff
        elif self.has_diff and self.weight_diff.shape == diff.shape:
            self.weight_diff.copy_(diff, non_blocking=True)
        else:
            device = AI_DEVICE if self.create_cuda_buffer else "cpu"
            self.weight_diff = diff.to(device=device, dtype=self.infer_dtype, non_blocking=True, copy=True)

    def _load_block_diff(self, block_index, diffs):
        # The first adapter may arrive after this slot has prefetched a different block.
        self.weight_diff_name = resolve_block_name(self.weight_diff_name, block_index)
        if diffs is not None:
            self._set_weight_diff(diffs.get(self.weight_diff_name))
        elif self.lora_path:
            with safe_open(self.lora_path, framework="pt", device="cpu") as lora_load_file:
                diff = lora_load_file.get_tensor(self.weight_diff_name) if self.weight_diff_name in lora_load_file.keys() else None
                self._set_weight_diff(diff)

    def load_state_dict_from_disk(self, block_index, adapter_block_index=None):
        if self.weight_name is not None:
            self._load_block_diff(block_index, self._block_diffs)
            self.weight_name = resolve_block_name(self.weight_name, block_index, adapter_block_index, self.is_post_adapter)
            lazy_load_file_path = get_lazy_load_file_path(self.lazy_load_file, self.weight_name)
            with safe_open(lazy_load_file_path, framework="pt", device="cpu") as lazy_load_file:
                weight_tensor = lazy_load_file.get_tensor(self.weight_name).to(self.infer_dtype)
                self.pin_weight = self.pin_weight.copy_(weight_tensor)
            del weight_tensor
        else:
            self.weight = None

    @abstractmethod
    def apply(self, input_tensor):
        pass


@RMS_WEIGHT_REGISTER("torch")
class RMSWeight(RMSWeightTemplate):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def apply(self, input_tensor):
        if self.sensitive_layer_dtype != self.infer_dtype:
            output = self._norm(input_tensor).type_as(input_tensor)
        else:
            output = self._norm(input_tensor.float()).type_as(input_tensor)
        weight = self._get_actual_weight()
        return output if weight is None else output * weight


@RMS_WEIGHT_REGISTER("torch_opaque")
class RMSWeightOpaque(RMSWeight):
    """Preserve PyTorch's variance reduction during compilation."""

    def _norm(self, x):
        if torch.compiler.is_compiling():
            return x * torch.rsqrt(mean_square(x) + self.eps)
        return super()._norm(x)


@RMS_WEIGHT_REGISTER("torch_native")
class RMSWeightNative(RMSWeight):
    def apply(self, input_tensor):
        return torch.nn.functional.rms_norm(
            input_tensor,
            (input_tensor.shape[-1],),
            weight=self._get_actual_weight(),
            eps=self.eps,
        )


@RMS_WEIGHT_REGISTER("TensorParallel")
class RMSWeightTP(RMSWeightTemplate):
    """
    RMSNorm weight module with tensor parallelism support.

    The weight is split along the hidden dimension to match the split QKV outputs.
    """

    def __init__(
        self,
        weight_name,
        tp_group=None,
        tp_rank=0,
        tp_size=1,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size

    def apply(self, input_tensor):
        local_sum = input_tensor.pow(2).sum(-1, keepdim=True)

        # All-reduce to get global sum
        if self.tp_size > 1 and self.tp_group is not None:
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=self.tp_group)

        # Compute global mean: global_sum / hidden_dim
        hidden_dim = input_tensor.shape[-1] * self.tp_size
        global_mean = local_sum / hidden_dim

        # Apply normalization with global mean
        if self.sensitive_layer_dtype != self.infer_dtype:
            output = input_tensor * torch.rsqrt(global_mean.float() + self.eps).to(self.infer_dtype)
        else:
            output = input_tensor * torch.rsqrt(global_mean + self.eps)
        weight = self._get_actual_weight()
        return output if weight is None else (output * weight).to(self.infer_dtype)


@RMS_WEIGHT_REGISTER("TensorParallelFP32")
class RMSWeightTPFP32(RMSWeightTP):
    """Tensor-parallel RMSNorm with FP32 accumulation and computation."""

    def _norm(self, input_tensor, native_reduction=False):
        input_fp32 = input_tensor.float()
        local_sum = sum_square(input_fp32) if native_reduction and torch.compiler.is_compiling() else input_fp32.square().sum(dim=-1, keepdim=True)
        if self.tp_size > 1 and self.tp_group is not None:
            dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=self.tp_group)
        global_hidden_dim = input_tensor.shape[-1] * self.tp_size
        if native_reduction and torch.compiler.is_compiling():
            return rms_norm_from_sum(input_fp32, local_sum, global_hidden_dim, self.eps)
        return input_fp32 * torch.rsqrt(local_sum / global_hidden_dim + self.eps)

    def apply(self, input_tensor):
        output = self._norm(input_tensor)
        weight = self._get_actual_weight()
        if weight is not None:
            output = output * weight.float()
        return output.to(input_tensor.dtype)


@RMS_WEIGHT_REGISTER("TensorParallelTorch")
class RMSWeightTPTorch(RMSWeightTPFP32):
    """Match Torch RMSNorm's cast before applying the learned weight."""

    def apply(self, input_tensor, native_reduction=False):
        output = self._norm(input_tensor, native_reduction).to(input_tensor.dtype)
        weight = self._get_actual_weight()
        return output if weight is None else output * weight


@RMS_WEIGHT_REGISTER("rmsnorm-triton")
class RMSWeightTriton(RMSWeight):
    def apply(self, input_tensor):
        weight = self._get_actual_weight()
        if self.sensitive_layer_dtype != self.infer_dtype:
            # Keep the checkpoint's original rounding order on sensitive layers.
            inv = torch.rsqrt(input_tensor.float().square().mean(-1, keepdim=True) + self.eps)
            output = input_tensor * inv.to(self.infer_dtype)
            return output if weight is None else (output * weight).to(self.infer_dtype)
        if not input_tensor.is_cuda:
            return super().apply(input_tensor)
        from lightx2v_platform.ops.norm.rms_norm import rms_norm

        return rms_norm(input_tensor, weight, self.eps)


@RMS_WEIGHT_REGISTER("fp32_variance")
class RMSWeightFP32(RMSWeight):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )

    def apply(self, input_tensor):
        input_dtype = input_tensor.dtype
        variance = input_tensor.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = input_tensor * torch.rsqrt(variance + self.eps)

        weight = self._get_actual_weight()
        if weight is not None:
            if weight.dtype in [torch.float16, torch.bfloat16]:
                hidden_states = hidden_states.to(weight.dtype)
            hidden_states = hidden_states * weight
        hidden_states = hidden_states.to(input_dtype)

        return hidden_states


@RMS_WEIGHT_REGISTER("fp32_variance_qwen")
class RMSWeightFP32Qwen(RMSWeight):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )

    def apply(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = hidden_states.to(input_dtype)
        return hidden_states if self.weight is None else self.weight * hidden_states


@RMS_WEIGHT_REGISTER("self_forcing")
class RMSWeightSF(RMSWeight):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def apply(self, x):
        output = self._norm(x.float()).type_as(x)
        weight = self._get_actual_weight()
        return output if weight is None else output * weight


@RMS_WEIGHT_REGISTER("one-pass")
class RMSWeightOnePass(RMSWeight):
    def __init__(
        self,
        weight_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        from .triton_ops import rms_norm_kernel

        self._kernel = rms_norm_kernel
        super().__init__(
            weight_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            eps,
            lora_prefix,
            lora_path,
        )

    def apply(self, input_tensor):
        w = self._get_actual_weight()
        if w is None:
            return torch.nn.functional.rms_norm(input_tensor, (input_tensor.shape[-1],), eps=self.eps)
        if use_magi_custom_ops() and magi_register_custom_op is not None:
            return torch.ops.lightx2v.rms_norm(input_tensor, w, self.eps)
        return self._kernel(input_tensor, w, self.eps)


def apply_qk_rms_norm(
    query: torch.Tensor,
    key: torch.Tensor,
    norm_q,
    norm_k,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if norm_q is None and norm_k is None:
        return query, key

    if use_triton and norm_q is not None and norm_k is not None and norm_q.eps == norm_k.eps and query.is_cuda and key.is_cuda and query.shape[-1] == key.shape[-1]:
        if fused_qk_rms_norm is None:
            raise ModuleNotFoundError("Fused QK RMSNorm requires Triton", name="triton")

        q_shape = query.shape
        k_shape = key.shape
        head_dim = q_shape[-1]
        q_flat = query.reshape(-1, head_dim)
        k_flat = key.reshape(-1, head_dim)
        q_flat, k_flat = fused_qk_rms_norm(
            q_flat,
            k_flat,
            norm_q._get_actual_weight(),
            norm_k._get_actual_weight(),
            norm_q.eps,
            match_torch_rms_cast=True,
        )
        return q_flat.reshape(q_shape), k_flat.reshape(k_shape)

    if norm_q is not None:
        q_shape = query.shape
        query = norm_q.apply(query.reshape(-1, q_shape[-1])).reshape(q_shape)
    if norm_k is not None:
        k_shape = key.shape
        key = norm_k.apply(key.reshape(-1, k_shape[-1])).reshape(k_shape)
    return query, key


def _rms_fp32_qwen_fallback(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(-1, keepdim=True)
    y = (xf * torch.rsqrt(var + eps)).to(dtype)
    return weight * y


def _qk_norm_3drope_torch_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    w_qt: torch.Tensor,
    w_qhw: torch.Tensor,
    w_kt: torch.Tensor,
    w_khw: torch.Tensor,
    cos_sin,
    eps: float,
    hf_generation_bf16: bool,
) -> None:
    cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
    if hf_generation_bf16:

        def _rotate(x, c, s):
            c3 = c.unsqueeze(0) if c.ndim == 2 else c
            s3 = s.unsqueeze(0) if s.ndim == 2 else s
            first, second = x.chunk(2, dim=-1)
            return x * c3.transpose(0, 1) + torch.cat((-second, first), dim=-1) * s3.transpose(0, 1)

        def _norm_rope(x, wt, whw):
            xt, xhw = x.chunk(2, dim=-1)
            h, w = _rms_fp32_qwen_fallback(xhw, whw, eps).chunk(2, dim=-1)
            return torch.cat(
                (_rotate(_rms_fp32_qwen_fallback(xt, wt, eps), cos_t, sin_t), _rotate(h, cos_h, sin_h), _rotate(w, cos_w, sin_w)),
                dim=-1,
            )

        q.copy_(_norm_rope(q, w_qt, w_qhw))
        k.copy_(_norm_rope(k, w_kt, w_khw))
        return

    head_dim = q.shape[-1]
    half, quarter, eighth = head_dim // 2, head_dim // 4, head_dim // 8
    c_t = (cos_t.squeeze(0) if cos_t.ndim == 3 else cos_t)[:, :quarter].unsqueeze(1).float()
    s_t = (sin_t.squeeze(0) if sin_t.ndim == 3 else sin_t)[:, :quarter].unsqueeze(1).float()
    c_h = (cos_h.squeeze(0) if cos_h.ndim == 3 else cos_h)[:, :eighth].unsqueeze(1).float()
    s_h = (sin_h.squeeze(0) if sin_h.ndim == 3 else sin_h)[:, :eighth].unsqueeze(1).float()
    c_w = (cos_w.squeeze(0) if cos_w.ndim == 3 else cos_w)[:, :eighth].unsqueeze(1).float()
    s_w = (sin_w.squeeze(0) if sin_w.ndim == 3 else sin_w)[:, :eighth].unsqueeze(1).float()

    def _norm_rope_fp32(x, wt, whw):
        x_t = _rms_fp32_qwen_fallback(x[..., :half], wt, eps)
        x_hw = _rms_fp32_qwen_fallback(x[..., half:], whw, eps)
        x_t_h1, x_t_h2 = x_t[..., :quarter].float(), x_t[..., quarter:].float()
        x_h, x_w = x_hw[..., :quarter], x_hw[..., quarter:]
        x_h_h1, x_h_h2 = x_h[..., :eighth].float(), x_h[..., eighth:].float()
        x_w_h1, x_w_h2 = x_w[..., :eighth].float(), x_w[..., eighth:].float()
        return torch.cat(
            [
                x_t_h1 * c_t - x_t_h2 * s_t,
                x_t_h2 * c_t + x_t_h1 * s_t,
                x_h_h1 * c_h - x_h_h2 * s_h,
                x_h_h2 * c_h + x_h_h1 * s_h,
                x_w_h1 * c_w - x_w_h2 * s_w,
                x_w_h2 * c_w + x_w_h1 * s_w,
            ],
            dim=-1,
        ).to(x.dtype)

    q.copy_(_norm_rope_fp32(q, w_qt, w_qhw))
    k.copy_(_norm_rope_fp32(k, w_kt, w_khw))


class RMSWeightFusedQKNorm3DRope:
    """
    Holds two pairs of dual-RMSNorm weights (Q and K) and applies
    fused QK dual-RMSNorm + 3D Neox-RoPE on Q and K in a single kernel launch.

    Used in NeoppAttentionWeights to replace separate q_norm and k_norm.
    """

    def __init__(
        self,
        q_weight_name_t,
        q_weight_name_hw,
        k_weight_name_t,
        k_weight_name_hw,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
        hf_generation_bf16=False,
    ):
        from .triton_ops import fused_qk_norm_3drope

        self._kernel = fused_qk_norm_3drope
        self._hf_generation_bf16 = bool(hf_generation_bf16)
        self.q_weight_name_t = q_weight_name_t
        self.q_weight_name_hw = q_weight_name_hw
        self.k_weight_name_t = k_weight_name_t
        self.k_weight_name_hw = k_weight_name_hw
        self.create_cuda_buffer = create_cuda_buffer
        self.create_cpu_buffer = create_cpu_buffer
        self.lazy_load = lazy_load
        self.lazy_load_file = lazy_load_file
        self._w_qt = None
        self._w_qhw = None
        self._w_kt = None
        self._w_khw = None
        self.eps = eps

    def load(self, weight_dict):
        self._w_qt = weight_dict[self.q_weight_name_t]
        self._w_qhw = weight_dict[self.q_weight_name_hw]
        self._w_kt = weight_dict[self.k_weight_name_t]
        self._w_khw = weight_dict[self.k_weight_name_hw]

    def apply(self, q, k, cos_sin):
        """In-place fused dual-RMSNorm + 3D Neox-RoPE on Q and K in a single kernel launch.

        q : [seq, num_heads, head_dim]    bfloat16
        k : [seq, num_kv_heads, head_dim] bfloat16
        """
        cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
        hf_bf16 = self._hf_generation_bf16 or getattr(self._kernel, "__name__", "") == "fused_hf_bf16_rope"
        if not torch.compiler.is_compiling():
            from lightx2v_platform.ops.rope import get_qk_norm_3drope_backend

            backend = get_qk_norm_3drope_backend()
            if backend is not None and backend.try_fused_qk_norm_3drope(
                q,
                k,
                self._w_qt,
                self._w_qhw,
                self._w_kt,
                self._w_khw,
                cos_t,
                sin_t,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
                eps=self.eps,
                hf_generation_bf16=hf_bf16,
            ):
                return
        if not q.is_cuda:
            _qk_norm_3drope_torch_inplace(
                q,
                k,
                self._w_qt,
                self._w_qhw,
                self._w_kt,
                self._w_khw,
                cos_sin,
                eps=self.eps,
                hf_generation_bf16=hf_bf16,
            )
            return
        self._kernel(
            q,
            k,
            self._w_qt,
            self._w_qhw,
            self._w_kt,
            self._w_khw,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            eps=self.eps,
        )


class RMSWeightDualNorm3DRope:
    """
    Holds a pair of fp32_variance_qwen RMSNorm weights (t-segment + hw-segment)
    and applies fused dual-RMSNorm + 3D Neox-RoPE in-place on Q or K.

    Used in NeoppAttentionWeights for the Q and K projections.
    """

    def __init__(
        self,
        weight_name_t,
        weight_name_hw,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        eps=1e-6,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        from .triton_ops import fused_norm_3drope

        self._kernel = fused_norm_3drope
        self.weight_name_t = weight_name_t
        self.weight_name_hw = weight_name_hw
        self.create_cuda_buffer = create_cuda_buffer
        self.create_cpu_buffer = create_cpu_buffer
        self.lazy_load = lazy_load
        self.lazy_load_file = lazy_load_file
        self._w_t = None
        self._w_hw = None
        self.eps = eps

    def load(self, weight_dict):
        self._w_t = weight_dict[self.weight_name_t]
        self._w_hw = weight_dict[self.weight_name_hw]

    def apply(self, x, cos_sin):
        """In-place fused dual-RMSNorm + 3D Neox-RoPE on x: [seq, num_heads, head_dim]."""
        cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
        self._kernel(
            x,
            self._w_t,
            self._w_hw,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            eps=self.eps,
        )


def apply_projection_norm(norm, projected):
    return norm.apply(projected)
