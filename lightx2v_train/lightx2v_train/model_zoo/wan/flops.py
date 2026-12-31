"""Logical training matmuls for native Wan T2V and a single Wan2.2 expert."""

import math

from lightx2v_train.runtime.mfu_ops import attention, linear


def _trainable(module):
    return any(p.requires_grad for p in module.parameters())


def build_estimator(transformer):
    """Compile the active projections once, after PEFT injection and sharding.

    For N real patches, L padded video tokens and T padded text tokens, count
    patch*N + time + video*L + text*T + self*L*N + cross*L*T per sample.
    The root forward sees the global sequence before sequence parallelism.
    TrainingMeter deduplicates SP replicas and excludes activation replay.
    """
    if transformer.model_type != "t2v" or tuple(transformer.window_size) != (-1, -1):
        raise ValueError("Wan MFU requires dense, non-causal T2V attention.")
    patch = transformer.patch_embedding
    patch_size = tuple(transformer.patch_size)
    if hasattr(patch, "lora_A") or patch.kernel_size != patch_size or patch.stride != patch_size or patch.groups != 1:
        raise ValueError("Wan MFU requires the native non-overlapping Conv3d patch embedding.")
    # The cached video, T5 and timestep inputs require no input gradients.
    # Use global module widths, never the number of elements in a local shard.
    patch_cost = 2 * math.prod(patch_size) * patch.in_channels * patch.out_channels * (1 + int(patch.weight.requires_grad))
    text_len = transformer.text_len
    rate = dict(time=0, video=0, text=0, self_pairs=0, cross_pairs=0)

    def project(layer, stream, dx):
        cost, grad = linear(layer, 1, dx)
        rate[stream] += cost
        return grad

    def attend(layer, query_grad, context_grad=None):
        cross = context_grad is not None
        source = "text" if cross else "video"
        kv_grad = context_grad if cross else query_grad
        q = project(layer.q, "video", query_grad) or _trainable(layer.norm_q)
        k = project(layer.k, source, kv_grad) or _trainable(layer.norm_k)
        v = project(layer.v, source, kv_grad)
        # One query/key pair. The two sequence lengths are applied below.
        cost, grad = attention(1, 1, layer.dim, q, k, v)
        rate["cross_pairs" if cross else "self_pairs"] += cost
        return project(layer.o, "video", grad)

    time = project(transformer.time_embedding[0], "time", False)
    time = project(transformer.time_embedding[2], "time", time)
    gates = project(transformer.time_projection[1], "time", time)
    text = project(transformer.text_embedding[0], "text", False)
    text = project(transformer.text_embedding[2], "text", text)
    video = _trainable(patch)

    for block in transformer.blocks:
        modulated = gates or block.modulation.requires_grad
        video |= attend(block.self_attn, video or modulated or _trainable(block.norm1))
        video |= modulated
        video |= attend(block.cross_attn, video or _trainable(block.norm3), text)
        hidden = project(block.ffn[0], "video", video or _trainable(block.norm2))
        video |= project(block.ffn[2], "video", hidden)

    head = transformer.head
    project(head.head, "video", video or time or head.modulation.requires_grad or _trainable(head.norm))

    def estimate(args, kwargs):
        videos = args[0] if args else kwargs["x"]
        contexts = args[2] if len(args) > 2 else kwargs["context"]
        length = args[3] if len(args) > 3 else kwargs["seq_len"]
        batch = len(videos)
        if not batch or len(contexts) != batch:
            raise ValueError("Wan MFU requires matching nonempty video and text batches.")
        patches = 0
        for latent, caption in zip(videos, contexts, strict=True):
            if latent.ndim != 4 or caption.ndim != 2 or caption.shape[0] > text_len:
                raise ValueError("Wan MFU expects [C,F,H,W] latents and [T,D] prompt embeddings.")
            count = math.prod(size // stride for size, stride in zip(latent.shape[1:], patch_size, strict=True))
            if not 0 < count <= length:
                raise ValueError(f"Wan patch count {count} is incompatible with seq_len={length}.")
            patches += count
        # Wan clips self-attention K/V to seq_lens but keeps padded queries.
        # Cross-attention uses the entire T5 context padded to text_len.
        fixed = rate["time"] + rate["text"] * text_len
        per_query = rate["video"] + rate["cross_pairs"] * text_len
        total = batch * (fixed + per_query * length) + patches * (patch_cost + rate["self_pairs"] * length)
        return int(total), batch

    estimate.text_len = text_len
    return estimate
