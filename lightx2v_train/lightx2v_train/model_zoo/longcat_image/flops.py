"""LongCat-Image training matmuls for packed image and text sequences."""

from lightx2v_train.runtime.mfu_ops import attention, linear


def build_estimator(transformer):
    """Compile the actual trainable projections once, after adapter injection.

    A projection scales with the number of rows in its stream. Joint attention
    scales with the square of the combined length. Only the coefficients survive
    setup, so a variable-length batch does not trigger a model walk.
    """
    rate = dict(sample=0, image=0, text=0, joint=0, pairs=0)

    def project(layer, stream, dx):
        cost, grad = linear(layer, 1, dx)
        rate[stream] += cost
        return grad

    def attend(attn, stream, dx, context_dx=None):
        qkv = [project(layer, stream, dx) for layer in (attn.to_q, attn.to_k, attn.to_v)]
        if context_dx is not None:
            # Image and text projections are independent until concatenation.
            for i, layer in enumerate((attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)):
                qkv[i] |= project(layer, "text", context_dx)
        cost, grad = attention(1, 1, attn.inner_dim, *qkv)
        rate["pairs"] += cost
        return grad

    def feed_forward(ff, stream, dx):
        hidden = project(ff.net[0].proj, stream, dx)
        output = project(ff.net[2], stream, hidden)
        return dx or output

    image = project(transformer.x_embedder, "image", False)
    text = project(transformer.context_embedder, "text", False)
    embed = transformer.time_embed.timestep_embedder
    time = project(embed.linear_1, "sample", False)
    time = project(embed.linear_2, "sample", time)

    for block in transformer.transformer_blocks:
        image |= project(block.norm1.linear, "sample", time)
        text |= project(block.norm1_context.linear, "sample", time)
        joint = attend(block.attn, "image", image, text)
        image |= project(block.attn.to_out[0], "image", joint)
        text |= project(block.attn.to_add_out, "text", joint)
        image = feed_forward(block.ff, "image", image)
        text = feed_forward(block.ff_context, "text", text)

    for block in transformer.single_transformer_blocks:
        # Single-stream attention and the parallel MLP share one output matrix.
        joint = image or text
        joint |= project(block.norm.linear, "sample", time)
        attn = attend(block.attn, "joint", joint)
        mlp = project(block.proj_mlp, "joint", joint)
        joint |= project(block.proj_out, "joint", attn or mlp)
        image = text = joint

    image |= project(transformer.norm_out.linear, "sample", time)
    project(transformer.proj_out, "image", image)

    def estimate(args, kwargs):
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        context = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[1]
        batch, image_tokens, _ = x.shape
        text_batch, text_tokens, _ = context.shape
        if batch != text_batch:
            raise ValueError("LongCat-Image MFU requires matching image and text batch sizes.")
        tokens = image_tokens + text_tokens
        cost = rate["sample"] + rate["image"] * image_tokens + rate["text"] * text_tokens
        cost += rate["joint"] * tokens + rate["pairs"] * tokens**2
        return batch * cost, batch

    return estimate
