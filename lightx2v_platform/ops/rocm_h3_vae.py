# SPDX-License-Identifier: Apache-2.0
"""Temporary FP16 projection panels for MiniMax-H3 video decoding on gfx1151."""

from contextlib import contextmanager

import torch
from loguru import logger

from lightx2v_platform.ops import rocm_h3_gemm as gemm

# Seven latent frames of 20 x 19 patches, four register tokens and one class token.
_ROWS = 2665


class _Projections:
    def __init__(self, block):
        attn = block.attn
        qkv = (attn.to_q, attn.to_k, attn.to_v)
        out, up, down = attn.to_out[0], block.ff.net[0].proj, block.ff.net[2]
        self.qkv_weight = gemm.tile(torch.cat([layer.weight for layer in qkv]))
        self.qkv_bias = torch.cat([layer.bias for layer in qkv])
        self.out_weight, self.out_bias = gemm.tile(out.weight), out.bias
        self.up_weight, self.up_bias = gemm.tile(up.weight, pair=True), up.bias
        self.down_weight, self.down_bias = gemm.tile(down.weight), down.bias

    def supports(self, x):
        return x.shape == (1, _ROWS, 2048) and x.dtype == torch.float16 and x.device == self.qkv_weight.device

    def qkv(self, x):
        y = gemm.run(gemm.tile(x[0]), self.qkv_weight, _ROWS, 2, self.qkv_bias, group=3)
        return y.unsqueeze(0).split(2048, dim=-1)

    def output(self, x):
        return gemm.run(gemm.tile(x[0]), self.out_weight, _ROWS, 2, self.out_bias, group=7).unsqueeze(0)

    def ffn(self, x):
        y = gemm.run(gemm.tile(x[0]), self.up_weight, _ROWS, 1, self.up_bias)
        return gemm.run(y, self.down_weight, _ROWS, 2, self.down_bias, group=21).unsqueeze(0)


def _supported(vae, latents):
    decoder = vae.decoder
    if not torch.version.hip or not latents.is_cuda or latents.shape[0] != 1 or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if vae.quant_scheme is not None or vae.decode_parallel or vae.decode_tile_batch_size != 1 or decoder.training or decoder.use_compile or decoder.block_offload_runner is not None:
        return False
    if torch.cuda.get_device_properties(latents.device).gcnArchName.split(":")[0] != "gfx1151":
        return False
    # Avoid allocating a second copy of the decoder weights if no tile can use them.
    frames = vae.tokens_chunk_size + vae.token_overlap
    if not any(frames * tile.shape[-2] * tile.shape[-1] + decoder.num_register_tokens + 1 == _ROWS for tile in vae._spatial_tile_layout(latents).tiles(latents)):
        return False
    for block in decoder.transformer_blocks:
        attn = block.attn
        if attn.to_qkv is not None or attn._packed_projections is not None or block.ff._packed_projections is not None:
            return False
        layers = (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0], block.ff.net[0].proj, block.ff.net[2])
        for layer, shape in zip(layers, [(2048, 2048)] * 4 + [(16384, 2048), (2048, 8192)], strict=True):
            if type(layer) is not torch.nn.Linear or layer.weight.shape != shape or layer.bias is None or layer.bias.shape != (shape[0],):
                return False
            if any(t.device != latents.device or t.dtype != torch.float16 for t in (layer.weight, layer.bias)) or not layer.bias.is_contiguous() or layer.bias.data_ptr() % 16:
                return False
    return True


def _prepare(vae, latents):
    if not _supported(vae, latents):
        return None
    with torch.cuda.device(latents.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            # Validate all four specializations before switching any block to WMMA.
            for k, n, group, swiglu in ((2048, 6144, 3, False), (2048, 2048, 7, False), (2048, 8192, 8, True), (8192, 2048, 21, False)):
                gemm._kernel(latents.device, k, n, True, swiglu, group, False)
            return [_Projections(block) for block in vae.decoder.transformer_blocks]
        except (OSError, RuntimeError, AttributeError) as error:
            logger.warning("MiniMax-H3 VAE WMMA unavailable, using native projections: {}", error)
            return None


@contextmanager
def packed_decoder(vae, latents):
    """Pack activated weights once per decode, releasing them before CPU offload."""
    panels = _prepare(vae, latents)
    if panels is None:
        logger.info("MiniMax-H3 VAE using native decoder projections for this request")
        yield
        return
    blocks = vae.decoder.transformer_blocks
    logger.info("MiniMax-H3 gfx1151 WMMA decoder enabled for {} blocks with {}-token tiles", len(blocks), _ROWS)
    try:
        for block, packed in zip(blocks, panels, strict=True):
            block.attn._packed_projections = block.ff._packed_projections = packed
        yield
    finally:
        for block in blocks:
            block.attn._packed_projections = block.ff._packed_projections = None
