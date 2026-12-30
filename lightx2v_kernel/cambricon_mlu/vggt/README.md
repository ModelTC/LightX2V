# VGGT inference kernels for MLU590

These kernels target MLU590 (ISA 592). Build from the LightX2V root inside an environment with Neuware and torch_mlu.

```bash
mkdir -p build
cncc -std=c++17 -O3 --bang-mlu-arch=mtp_592 -fPIC -shared \
    lightx2v_kernel/cambricon_mlu/vggt/rotate.mlu \
    lightx2v_kernel/cambricon_mlu/vggt/bilinear.mlu -o build/vggt_rotate.so -lcnrt
export LIGHTX2V_VGGT_MLU_KERNEL="$PWD/build/vggt_rotate.so"
```

Use this environment when launching the existing MLU VGGT inference script. Only load a trusted shared object. Unset LIGHTX2V_VGGT_MLU_KERNEL to use the PyTorch implementation with shared position tables.

## 2D RoPE

Each core processes 16 tokens in a tile and uses two strided 64-byte copies per tile to swap the halves of both axes in NRAM. Each FP32 row of coefficients serves 16 heads. The sine sign is prepared once per request. Accumulation stays in FP32 until BF16 output. Q and K are submitted separately on the current MLU stream. No backward pass is implemented.


## DPT bilinear resize

For five 518×518 views, the depth and point heads use the same FP32 channels-last kernel at 19→37, 37→74, 74→148, 148→296 and 296→518. Each of 32 cores owns a column stripe over consecutive output rows. It builds horizontal offsets and weights once, gathers adjacent pixels in NRAM, and keeps two horizontally interpolated rows for vertical interpolation. The endpoint scale is (input size − 1) / (output size − 1) for every stage, including 2× upsampling.

Other shapes, gradient inputs, and libraries built with only `rotate.mlu` use the existing interpolation path. To compare just DPT, build the library with and without `bilinear.mlu` and run the same five images in separate processes.
