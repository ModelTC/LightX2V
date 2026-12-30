# LightX2V NVIDIA CUDA extensions

Install `lightx2v-kernel-nvidia-cuda` for the optional compiled operators. The Python module is `lightx2v_kernel_nvidia_cuda`. The dispatcher namespace is `torch.ops.lightx2v_kernel`.

### Existing Docker images

LightX2V loads CUDA operators on demand. If a compatible wheel is already installed,
you can use it without rebuilding the extension. The loader searches for
`lightx2v_kernel_nvidia_cuda`, `lightx2v_kernel_nvidia`, then `lightx2v_kernel`.
It reuses a binary already loaded by the process to avoid duplicate PyTorch
registrations. Errors from an installed wheel are reported without loading a
second binary.

The GPU and binary must support the requested operator. On SM120, older wheels
may provide NVFP4, MXFP4, MXFP6 with MXFP8 activations, and MXFP8 but lack FP8
Conv3D. Missing Conv3D support does not block quantized GEMM. The Triton
kernels included with LightX2V work without a CUDA wheel.

### Preparation
```
# Install torch, at least version 2.7

pip install scikit_build_core uv
```

### Build whl

The default target is `120a`; for H100, add `-Ccmake.define.LIGHTX2V_GPU_ARCH=90a` to the build command.

The Hopper build also provides FP8 GEMM with FP32 fast accumulation. H3 can
select it with `dit_quant_scheme` / `video_vae_quant_scheme: "fp8-f32-accum"`,
reusing the `fp8-f16-accum` checkpoints, quantization ranges, and fused epilogue.
The original `fp8-f16-accum` mode retains FP16 accumulation.

```
git clone https://github.com/NVIDIA/cutlass.git

git clone https://github.com/ModelTC/LightX2V.git

cd LightX2V/lightx2v_kernel/nvidia/cuda

# Set the /path/to/cutlass below to the absolute path of cutlass you download.

MAX_JOBS=$(nproc) && CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) \
uv build --wheel \
    -Cbuild-dir=build . \
    -Ccmake.define.CUTLASS_PATH=/path/to/cutlass \
    --verbose \
    --color=always \
    --no-build-isolation
```


### Install whl
```
pip install dist/*whl --force-reinstall --no-deps
```

### Test

##### cos and speed test, mm without bias
```
python test/nvfp4_nvfp4/test_bench2.py
```

##### cos and speed test, mm with bias
```
python test/nvfp4_nvfp4/test_bench3_bias.py
```

##### Bandwidth utilization test for quant
```
python test/nvfp4_nvfp4/test_quant_mem_utils.py
```

##### tflops test for mm
```
python test/nvfp4_nvfp4/test_mm_tflops.py
```
