"""Analytical training FLOPs for dense DiT projections. One multiply-add = 2 FLOPs."""


def _matrix(module, rows, dx, backward):
    # Module widths are global under FSDP, regardless of the local weight shard.
    dw = module.weight.requires_grad
    grad = backward and (dx or dw or getattr(getattr(module, "bias", None), "requires_grad", False))
    forward = 2 * rows * module.in_features * module.out_features
    return forward * (1 + int(backward and dx) + int(backward and dw)), bool(grad)


def linear(module, rows, dx, *, backward=True):
    """Include dX/dW only where needed, including the actual active PEFT branches."""
    if not hasattr(module, "lora_A"):
        return _matrix(module, rows, dx, backward)
    cost, grad = _matrix(module.get_base_layer(), rows, dx, backward)
    if module.disable_adapters or module.merged:
        return cost, grad
    for adapter in module.active_adapters:
        if adapter not in module.lora_A:
            continue
        if adapter in getattr(module, "lora_variant", {}) or getattr(module, "use_dora", {}).get(adapter, False):
            raise ValueError("MFU supports ordinary LoRA adapters, not DoRA or PEFT variants.")
        a, da = _matrix(module.lora_A[adapter], rows, dx, backward)
        b, db = _matrix(module.lora_B[adapter], rows, da, backward)
        cost += a + b
        grad |= db
    return cost, grad


def attention(batch, tokens, dim, q_grad, k_grad, v_grad):
    """Dense, non-causal QKᵀ and PV. Exclude fused-kernel recomputation."""
    matmul = 2 * batch * tokens**2 * dim
    # Backprop through P only when Q or K needs a gradient.
    products = 2 + int(q_grad) + int(k_grad) + int(q_grad or k_grad) + int(v_grad)
    return matmul * products, bool(q_grad or k_grad or v_grad)
