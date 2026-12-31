"""Dense training matmul FLOPs for the Qwen-Image double-stream DiT."""

from lightx2v_train.runtime.mfu_ops import attention, linear


def _qkv(projections, dx):
    costs, grads = zip(*(linear(layer, 1, dx) for layer in projections), strict=True)
    return sum(costs), grads


def _finish_stream(projection, mlp, attn_grad, residual_grad, *, backward=True):
    """Output projection, modulated residual and GELU MLP, per stream token."""
    cost, projected = linear(projection, 1, attn_grad, backward=backward)
    residual_grad = residual_grad or projected
    up, hidden = linear(mlp.net[0].proj, 1, residual_grad, backward=backward)
    down, output = linear(mlp.net[2], 1, hidden, backward=backward)
    return cost + up + down, residual_grad or output


def build_estimator(transformer):
    """Resolve adapter and gradient paths once, after training setup.

    Each sample costs C + I * image_tokens + T * text_tokens + A * joint_tokens².
    Only integer coefficients survive construction. No per-block hooks or device reads.
    """
    time_rows = 2 if transformer.zero_cond_t else 1
    time = transformer.time_text_embed.timestep_embedder
    fixed, time_grad = linear(time.linear_1, time_rows, False)
    cost, time_grad = linear(time.linear_2, time_rows, time_grad)
    fixed += cost

    image, image_grad = linear(transformer.img_in, 1, False)
    # The text input projection follows an affine RMSNorm, trainable in full SFT.
    text, text_grad = linear(transformer.txt_in, 1, any(p.requires_grad for p in transformer.txt_norm.parameters()))
    joint = 0
    blocks = transformer.transformer_blocks
    for index, block in enumerate(blocks):
        im, im_grad = linear(block.img_mod[1], time_rows, time_grad)
        tm, tm_grad = linear(block.txt_mod[1], 1, time_grad)
        fixed += im + tm
        image_grad = image_grad or im_grad
        text_grad = text_grad or tm_grad

        attn = block.attn
        iqkv, ig = _qkv((attn.to_q, attn.to_k, attn.to_v), image_grad)
        tqkv, tg = _qkv((attn.add_q_proj, attn.add_k_proj, attn.add_v_proj), text_grad)
        # Text and image are concatenated before QKᵀ and AV. A gradient in
        # either half requires the corresponding joint matmul derivative.
        q, k, v = (i or t for i, t in zip(ig, tg, strict=True))
        cost, attn_grad = attention(1, 1, attn.inner_dim, q, k, v)
        joint += cost

        out, image_grad = _finish_stream(attn.to_out[0], block.img_mlp, attn_grad, image_grad)
        image += iqkv + out
        # Only image output feeds the loss. The final text output projection
        # and MLP run forward, but their outputs have no backward path.
        out, text_grad = _finish_stream(attn.to_add_out, block.txt_mlp, attn_grad, text_grad, backward=index + 1 < len(blocks))
        text += tqkv + out

    cost, norm_grad = linear(transformer.norm_out.linear, 1, time_grad)
    fixed += cost
    cost, _ = linear(transformer.proj_out, 1, image_grad or norm_grad)
    image += cost

    def estimate(args, kwargs):
        images = args[0] if args else kwargs["hidden_states"]
        captions = args[1] if len(args) > 1 else kwargs["encoder_hidden_states"]
        batch, ni, _ = images.shape
        text_batch, nt, _ = captions.shape
        if batch != text_batch:
            raise ValueError("Qwen-Image MFU requires matching image and text batch sizes.")
        # A dense attention mask does not shrink the projected sequence.
        total = batch * (fixed + image * ni + text * nt + joint * (ni + nt) ** 2)
        return int(total), int(batch)

    return estimate
