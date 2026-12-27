# NVIDIA Triton kernels

LightX2V includes these kernels. Use PyTorch 2.11+ and Triton 3.6+. From the repository root, verify the import and run the tests.

```bash
python -c "from lightx2v_kernel.nvidia import triton as kernels; print(kernels.__file__)"
python -m pytest lightx2v_kernel/nvidia/triton/tests
```

The package provides inference-only quantization, scaled matrix multiplication, RMSNorm, packed GGUF decoding and SM90 SageAttention 2. Triton JIT compilation happens on first use. No LightX2V C++ extension is required. Use the optional [CUDA package](../cuda/README.md) for specialized accumulation modes.

| Hardware | Ordinary FP8 | INT8 |
| --- | --- | --- |
| H100 | E4M3 | signed INT8 |
| RTX 5090 | E4M3 | signed INT8 |
| RTX 4090 and L40S | E4M3 | signed INT8 |
| A100 | rejected | signed INT8 |

The hardware table describes target paths. Validate each target on its own GPU. SM90 can use TMA descriptors on eligible layouts and a persistent warp-specialized FP8/INT8 path with Triton 3.6. SM120 has a separate E4M3 kernel. Other layouts use a masked dot kernel. Accumulators use FP32 for ordinary FP8 and INT32 for INT8. Hardware FP8 fast accumulation can differ from strict FP32 rounding.

## Source layout

`lightx2v_kernel.nvidia.triton` exports the linear, quantization, scaled matrix multiplication and RMSNorm APIs. GGUF callers import `gguf_dequantize` from `lightx2v_kernel.nvidia.triton.gguf`.

| Path under `lightx2v_kernel/nvidia/triton/` | Responsibility |
| --- | --- |
| `compat/gluon.py` | Hopper TMA load and store bindings for SageAttention 2 and MAGI-2 MoE |
| `hardware.py` | CUDA device capabilities and native FP8 validation |
| `w8a8/api.py`, `w8a8/dispatch.py` | Public operations, layout checks, kernel selection and launch plans |
| `w8a8/quant.py` | Shared per-row FP8 and INT8 quantization |
| `w8a8/gemm/generic.py` | Common masked GEMM and TMA implementations |
| `w8a8/gemm/sm90.py` | SM90 warp-specialized FP8 and INT8 GEMM |
| `w8a8/gemm/sm120.py` | SM120 FP8 GEMM and overlapped projection pipeline |
| `w8a8/tuning.py` | Explicit tuning and cache management |
| `norm/rms_norm.py` | RMSNorm |
| `gguf/dequantize.py` | Packed weight decoding |
| `sage_attn2/` | Dense SM90 Sage2, automatic CTA selection and wave balancing |
| `sage_attn2_sparse/` | Sparse SM90 Sage2 and K/V block selection |

Architectures without a dedicated kernel reuse `generic.py`. Add an `sm<number>.py` module only for a specialized implementation and import it lazily from the selected path.

## Tensor contract

```python
import torch
from lightx2v_kernel.nvidia.triton import int8_linear, int8_quantize

x = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(8192, 4096, device="cuda", dtype=x.dtype)
wq, sw = int8_quantize(weight)  # once at load time
y = int8_linear(x, wq.T, sw)
```

Use `fp8_linear` and `fp8_quantize` for FP8. A linear receives X[..., K], logical B[K, N], FP32 weight scale per output channel and optional bias[N]. Prefer a transposed view of contiguous quantized W[N, K]. Activation scales have shape [M, 1] where M flattens the leading dimensions. Both scaled MM functions accept a prequantized pair, two scale vectors, output dtype and optional bias. The epilogue rescales the dot product before adding bias and converting to the requested output dtype.

On eligible Hopper devices, a producer warp loads successive tiles while consumer warps perform WGMMA and coalesced stores. The tile order and pipeline depth depend on reduction length and output geometry. For repeated dense applications, bounded per-process caches reuse compiled Triton launchers, reconstructing descriptors with the current tensor addresses and stream. Installing new tuning settings invalidates the prepared plans. No input tensors or CUDA graphs are cached.

For short, aligned, bias-free FP8 projections on Hopper with Triton 3.6, raw-pointer launch plans avoid constructing tensor maps on every call. Small row counts use narrow output tiles to expose more parallelism across columns. Larger projections use TMA or warp specialization, with shorter row groups for tall outputs and short reductions. Shifted views that fail the input alignment check retain the ordinary masked launch.

## SM90 SageAttention 2

`lightx2v_kernel.nvidia.triton.sage_attn2` provides long BF16 GQA with sink logits, INT8 QK, FP8 PV and a split-K tail. The SM90 path and the MAGI-2 MoE up projection share Gluon TMA bindings tested with Triton 3.6–3.9. The model checks local support with `is_supported`, agrees on a backend across the sequence parallel group and optionally supplies a request-scoped `WaveBalance` to `sage_attn2_triton`. See [MAGI-2 configuration and fallback](../../../scripts/magi2/README.md).

## SM120 FP8

Select `fp8-triton` on all supported GPUs. Dispatch uses the input device. SM120 uses 128-wide K and N tiles for aligned dense operands with contiguous K and safe 32-bit indexing. Variable M is masked. Unsupported layouts use the general Triton kernel.

Repeated dense BF16 projections without bias can overlap quantization of the next row range with the current GEMM on Triton 3.6. The choice depends on the grid, input size and number of SMs. The auxiliary stream rejoins the caller before return. Warm up each shape before timing or graph capture. For prequantized inputs, long reductions can split the last partial wave in two and sum the FP32 partials before applying scales. This requires at most 64 KiB per SM of temporary storage and can change rounding. Neither strategy needs a model name or a shape table.

## Tuning

Ordinary inference uses shape and architecture heuristics, without timing kernels or reading files. For explicit warmup, call `tune_linear(x, wq.T, sw, path="device.json")` from `lightx2v_kernel.nvidia.triton.w8a8.tuning` on representative 2-D inputs before compilation, graph capture and serving. Each rank may later call `load_cache("device.json")` once after selecting its CUDA device. Use one cache path per GPU type and software environment. A changed device, software stack or source fingerprint invalidates the cache. Checkpoint and model identifiers never enter the key.

For offline measurements prepare a JSON list of shapes with integer `m`, `n`, `k`, precision `kind` (`fp8` or `int8`), optional `count`, and optional `holdout` flag. Use real local dimensions after parallel sharding. Synthetic inputs are for candidate screening. Verify selected settings against actual weights, modules and requests.

```bash
python -m lightx2v_kernel.nvidia.triton.w8a8.tuning workloads.json device.json --report timing.json
```

Training shapes generate local exact entries. A bucket needs at least two distinct training shapes and a separate validation shape. The selected GEMM configuration must be within 5% of each sample's best measured latency. Screening uses the fastest valid quantizer for each sample. Held-out shapes use the default quantizer after the cache is loaded, so measure deployment latency again with that cache. Reserve a separate model or another unseen shape set for final testing. No exact cache is shipped.

The offline command updates the cache atomically. Each run clears exact entries for held-out inputs and replaces or drops affected bucket presets. Unrelated shapes are preserved. Use an empty cache for an entirely independent experiment.
