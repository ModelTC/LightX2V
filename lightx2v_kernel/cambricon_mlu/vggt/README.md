# VGGT 2D RoPE for MLU590

This experimental inference kernel targets MLU590 (ISA 592), 16 heads of width 64 and BF16 attention. Build from the LightX2V root inside an environment with Neuware and torch_mlu.

```bash
mkdir -p build
cncc -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared \
    lightx2v_kernel/cambricon_mlu/vggt/rotate.mlu -o build/vggt_rotate.so -lcnrt
export LIGHTX2V_VGGT_MLU_KERNEL="$PWD/build/vggt_rotate.so"
unset LIGHTX2V_VGGT_TOKEN_FIRST
```

Use this environment when launching the existing MLU VGGT inference script. Only load a trusted shared object. Unset LIGHTX2V_VGGT_MLU_KERNEL to use the PyTorch implementation with shared position tables. Setting LIGHTX2V_VGGT_TOKEN_FIRST=1 changes the layout before LayerNorm and can change floating-point results.

Each core processes 16 tokens in a tile and uses two strided 64-byte copies per tile to swap the halves of both axes in NRAM. Each FP32 row of coefficients serves 16 heads. The sine sign is prepared once per request. Accumulation stays in FP32 until BF16 output. Q and K are submitted separately on the current MLU stream. No backward pass is implemented.
