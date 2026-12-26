---
name: model-enable-intel-xpu
description: 对照当前 LightX2V 平台、模型、权重和内核实现，接入或诊断 Intel XPU 推理；核对算子契约、offload 支持、量化、构建与运行证据。
---

# Intel XPU 新模型接入 & 崩溃排查

LightX2V Intel XPU 模型接入与推理诊断。本文的 Arc 140V 故障经验只作排查线索，不能替代当前设备、驱动和模型的复现。仓库路径以根目录为基准。

新模型的目录布局、Runner 注册、请求字段和推理流程按 [support-new-model](../../../../support-new-model/SKILL.md) 实现。已有模型沿用现有 Runner、权重加载和推理代码，仅补齐 XPU 路径。

首次运行先看 [XPU 使用说明](../../../../../../scripts/platforms/intel_xpu/README_zh.md) 和 [xpu-exec](../xpu-exec/SKILL.md)。设备初始化与多卡通信见 [IntelXpuDevice](../../../../../../lightx2v_platform/base/intel_xpu.py)。

涉及 ESIMD、GEMM、SDP 或 Python wheel 构建时，按 [Intel GPU 内核索引](../../../../../README.md#intel-gpu-kernels) 查找对应的专项技能。

---

## Quick Start

**接入新模型**：
```
"Use model-enable-intel-xpu skill. 接入新模型 {ModelName}，DiT ~XX GB BF16，XX transformer blocks。
Model path: /path/to/{ModelName}"
```

**排查崩溃**：
```
"Use model-enable-intel-xpu skill. 进程静默消失，无任何输出。Stage: 权重加载。文件大小: ~XX GB"
"Use model-enable-intel-xpu skill. OOM at second infer. Error: Tried to allocate XX MiB."
"Use model-enable-intel-xpu skill. 推理中途日志截断，Stage: 文本编码器 forward"
```

---

# 常见场景

## Case 1: 接入新模型到 Intel XPU

先用目标模型的实际配置测量内存峰值。block offload 通常保留两个设备缓冲区，还要计入非 block 权重、激活、workspace、编码器和 VAE。只有模型支持从磁盘分块加载时才启用 `lazy_load`。

| 硬件 profile | 内存特点 | 建议 |
|---|---|---|
| 独立显卡 + 大内存服务器（如 Arc Pro B60） | 显存和系统内存分离，系统内存通常远大于模型体积 | 先评估 CPU 常驻权重和设备峰值；MiniMax H3 有 BF16 block offload 配置（`configs/platforms/intel_xpu/minimax_h3_t2av.json`，无 `dit_quantized`） |
| Arc 140V 等统一内存设备 | CPU/XPU 与 OS 共享物理内存，容量以实际机器为准 | 同时测量组件驻留和系统峰值；仅在模型支持时评估量化或 lazy loading |

按需比较同一模型和设备上 BF16、INT8 与 FP8 的精度、吞吐和内存占用。接入细节见 [XPU 算子与权重](references/model-integration.md)、[内核构建](references/model-integration.md#前置条件编译-sycl_kernels) 和 [运行验证](references/model-integration.md#运行验证)。

---

## Case 2: 进程静默消失，无任何输出

先检查 XPU 环境、动态库和退出前的最后日志，按实际失败阶段定位。

详见 [Case 2: 进程静默消失，无任何输出](references/troubleshooting.md#case-2-进程静默消失无任何输出)。

## Case 3: 推理中途静默 kill，日志截断

区分主机 OOM kill 与设备/扩展崩溃；用内存和退出证据定位，不凭日志截断猜测。

详见 [Case 3: 推理中途静默 kill，日志截断](references/troubleshooting.md#case-3-推理中途静默-kill日志截断)。

## Case 4: OOM（内存不足）

分别检查编码器加载、连续请求状态和量化中间态的峰值内存。

详见 [Case 4: OOM（内存不足）](references/troubleshooting.md#case-4-oom内存不足)。

## Case 5: KeyError / AttributeError 权重加载失败

核对真实 checkpoint key、转换映射和权重类继承；修正契约所在层。

详见 [Case 5: KeyError / AttributeError 权重加载失败](references/troubleshooting.md#case-5-keyerror--attributeerror-权重加载失败)。

## Case 6: NoneType / Stream / 注意力限制崩溃

核对平台能力、注意力语义和 stream 接口；配置字段不能替代缺失实现。

详见 [Case 6: NoneType / Stream / 注意力限制崩溃](references/troubleshooting.md#case-6-nonetype--stream--注意力限制崩溃)。

## Case 7: TP 报错 `torch.addmm` 维度不匹配（列并行 bias 未切分）

检查列并行 weight 与 bias 是否一致切分，并对照实际 TP 形状。

详见 [Case 7: TP 报错 `torch.addmm` 维度不匹配（列并行 bias 未切分）](references/troubleshooting.md#case-7-tp-报错-torchaddmm-维度不匹配列并行-bias-未切分)。

# XPU 平台约束

## 统一内存、Stream 与 pinned memory

统一内存设备的 CPU/XPU 会竞争整机物理内存。以实际设备属性、进程和系统峰值为准，offload 不保证任意大小的模型可运行。

- 复用 `WeightAsyncStreamManager` 和模型 XPU 分支。当前 `_sync()`、`swap_blocks()`、`swap_phases()` 对 XPU 使用设备同步；不要重复增加同步或直接套 CUDA compute-stream 循环。
- 异步 H2D 要检查 pinned source、`non_blocking`、stream 依赖与源存活期。实际重叠和带宽必须测量，不能从两个开关直接推导。
- 组件卸载使用 runner/encoder/VAE 的现有路径；不要假定 `unload_modules` 与 warmup、lazy 或所有模型均兼容。

## INT8 DiT 权重

[`MMWeightInt8IntelXpu`](../../../../../../lightx2v_platform/ops/mm/intel_xpu/mm_weight.py) 将 FP16/BF16 激活交给 `sycl_kernels.onednn_w8a8_int8`，内核按 token 动态量化激活并执行 INT8 GEMM。权重按输出通道保存 FP32 scale，形状为 `(out_dim, 1)`。先确认 [XPU 扩展](references/model-integration.md#前置条件编译-sycl_kernels) 导出了该内核。

---

## torch.compile 与融合算子（MiniMax H3 XPU 配置）

在 CUTE attention / INT8 GEMM 之上，MiniMax-H3 XPU 配置又叠加了三项可独立开关的性能优化，新模型稳定跑通后可评估是否适用：

**DiT torch.compile**：`"use_compile": true`。首次调用可能包含 JIT 编译；结合日志和 trace 确认进度，不按固定等待时间判定正常。

**融合 QKV Norm + RoPE**（省掉 QKV norm/RoPE 之间的中间 tensor 往返）：
```json
{
  "use_fused_qkv": true,
  "use_fused_qkv_norm_rope": true,
  "qkv_norm_rope_type": "intel_xpu"
}
```
[`use_fused_qkv`](../../../../../../lightx2v/models/networks/minimax_h3/model.py) 控制投影融合，未显式设置时跟随 `dit_quantized`。[`use_fused_qkv_norm_rope`](../../../../../../lightx2v/models/networks/minimax_h3/infer/transformer_infer.py) 单独控制 Norm/RoPE 融合，默认关闭。启用后 `qkv_norm_rope_type` 默认选用 `triton`。选择 [`intel_xpu`](../../../../../../lightx2v_platform/ops/norm/intel_xpu/xpu_qkv_norm_rope.py) 时，检查形状、内核导出和实际分派，区分 SYCL、Triton 和分步计算。

**VAE CUTE Attention + Compile**：
```json
{
  "vae_cpu_offload": false,
  "vae_use_compile": true,
  "vae_attn_type": "minimax_h3_xpu_cute"
}
```
`vae_attn_type` 除通用的 `torch_sdpa`/`sage_attn2` 外新增 XPU 专用的 `minimax_h3_xpu_cute`（D64 CUTE kernel，`lightx2v_platform/ops/attn/intel_xpu/minimax_h3_xpu_cute.py`）。用它时通常把 VAE 从 `vae_cpu_offload: true` 切回 `false`（常驻 XPU）+ `vae_use_compile: true` 一起开，前提是显存够用。**注意**：VAE 的 `shared`/`block` 权重 offload 模式与 `vae_use_compile` 互斥，两者不能同时开。

---

## 多卡分布式推理

当前 `IntelXpuDevice.init_parallel_env()` 使用 `backend="xccl"`。非 Linux 系统仅在 PyTorch `< 2.10.0+xpu` 时被代码拒绝；通过版本检查不等于目标 Windows/驱动组合已验证。示例使用 Linux。

**进程数和并行大小关系**：
```
进程数 = tensor_p_size × seq_p_size × cfg_p_size
```

[多卡启动示例](../xpu-exec/SKILL.md#多卡分布式推理) 包含 4 卡 TP、8 卡 SP+TP 的命令和 CCL 调优参数。

**并行策略**：
- **TP**：模型不适合单卡或需要分割 linear layer
- **SP**：长视频或高分辨率，使用 Ulysses all-to-all 通信
- **CFG**：两组设备分别计算正负条件分支（通常 `cfg_p_size=2`）
- **SP+TP**：先单独验证 TP 和 SP，再组合

**要点**：
- `ZE_AFFINITY_MASK` 选择卡（不用 `CUDA_VISIBLE_DEVICES`）
- CCL 变量来自现有示例的调优设置，不是所有 XCCL 环境的必需值；按实际 backend、版本和通信测试确认
- 多卡不一定线性加速，小模型/低分辨率可能通信开销更大
- 文本编码器/VAE 可能仍在所有卡上复制，不能简单按卡数除以内存

---

## 长序列稀疏注意力（Turbo-SLA / `dynamic_sparse_attn`）

长视频/长序列场景下，MiniMax-H3 在 XPU 上支持稀疏注意力路由（SLA）：只计算 top-k block，比全量 CUTE attention 更快，通常配合专门蒸馏的 Turbo-SLA LoRA 权重、少数几步（如 4-5 步）推理使用：

```json
{
  "attn_type": "dynamic_sparse_attn",
  "refiner_attn_type": "intel_xpu_cute_attn",
  "dynamic_sparse_attn_setting": {
    "sparsity_ratio": 0.85,
    "operator": "intel_xpu_cute_attn"
  }
}
```

- **主 transformer**：`attn_type: dynamic_sparse_attn`，`operator: intel_xpu_cute_attn` 时走 XPU 版 SLA block-map + sparse-block attention；`sparsity_ratio` 越高跳过的 block 越多、越快，可能损失精度（`0.85` 是 Turbo-SLA 4-step 配置验证过的值，不是通用默认）。
- **refiner**（早期少数精度敏感的 step/block）单独用 `refiner_attn_type: intel_xpu_cute_attn` 走稠密 CUTE attention，不做稀疏化。
- XPU 实现依赖 `sycl_kernels` 新增的 `sla_block_map` / `sparse_block_attention` / `sla_sparse_attention` 三个 API（封装在 `lightx2v_platform/ops/attn/intel_xpu/xpu_sla_attn.py`），编译 `sycl_kernels` 时需要打开 SLA/CUTE sparse attention 支持，否则运行时报 `RuntimeError: sycl_kernels.xxx is unavailable`。
- 该路径是长序列专用优化，不是常规接入新模型的必需项。

---

## INT8 文本编码器

仅对已实现该方案的文本编码器使用。按模型 wrapper 核对量化格式、加载与 forward；不存在适用于所有编码器的自动 INT8 阈值。设计在线量化时可参考：

1. `init_empty_weights` 建模型骨架（0 RAM，全是 meta tensor）
2. `_replace_linear_int8` 递归替换所有 `nn.Linear`（仍 0 RAM）
3. 逐 shard `struct+readinto` 读取，fp16 → int8 即时量化赋值，peak RAM ≈ 单 shard

`DequantLinearInt8.forward` 关键（两步 cast，绕过 oneDNN SIGABRT）：
```python
def forward(self, x):
    w = self.weight.to(torch.float32) * self.weight_scale  # int8→fp32
    return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
```

**non-persistent buffer**：`init_empty_weights` 后 `register_buffer(..., persistent=False)`（如 RoPE `inv_freq`）仍是 meta tensor，加载权重后需手动重算。

---

# 快速参考

## 多卡快速检查

```bash
# 1. 验证设备可见
python -c 'import torch; print(torch.xpu.is_available(), torch.xpu.device_count())'

# 2. 计算进程数 = TP_SIZE × SP_SIZE × CFG_SIZE
# 3. 设置 ZE_AFFINITY_MASK，按当前通信环境评估示例 CCL 调优变量
# 4. 检查配置文件中的 parallel 部分
# 5. 启动 torchrun --nproc_per_node=<进程数>
```

---

## 移植检查清单

- [ ] checkpoint/key/dtype/scale 与目标加载器一致；转换与 lazy 支持分开确认。
- [ ] 每个目标 offload 模式的 CPU 源、设备 slots、prefetch/swap 与 cleanup 闭合。
- [ ] attention 的 layout、head_dim、causal/mask 与 RoPE 数学契约匹配。
- [ ] sycl_kernels 的实际导出、构建目标与依赖版本正确；最小算子和目标模型分别验证。
- [ ] 连续请求无状态残留；内存不足按组件峰值定位，不用固定 GB 阈值判断。
- [ ] TP 列并行的 1-D bias/scale 随权重切分，行并行 bias 保持正确合并语义。
- [ ] compile、融合算子、稀疏 attention 按需逐项验证，不由开关存在推断支持。

## 调试工具

```python
# 定位退出前的最后位置（stderr + flush）
import sys
import torch

print("[debug] before op", file=sys.stderr, flush=True)

# XPU 内存状态
print(f"alloc: {torch.xpu.memory_allocated()/1e9:.2f} GB  "
      f"reserved: {torch.xpu.memory_reserved()/1e9:.2f} GB")
torch.xpu.empty_cache()
```

## 关键文件

| 文件 | 用途 |
|------|------|
| `lightx2v/common/offload/manager.py` | `WeightAsyncStreamManager`：双缓冲核心，Stream 配置 |
| `lightx2v/common/modules/weight_module.py` | `WeightModule` / `WeightModuleList` 基类 |
| `lightx2v/common/ops/utils.py` | `create_cuda_buffers`、`create_cpu_buffers` 和权重复制 |
| [convert-weights](../../../../convert-weights/SKILL.md) | 键名映射、LoRA 合并、量化与分片 |
| `lightx2v/common/quantization.py` | `quantize_weight_per_channel` 按输出通道量化 INT8 和 FP8 权重，返回 FP32 缩放值 |
| `lightx2v_platform/ops/mm/intel_xpu/mm_weight.py` | `MM_WEIGHT_REGISTER`；`MMWeightInt8IntelXpu`；`MMWeightFp8IntelXpu` |
| `lightx2v_platform/ops/norm/intel_xpu/xpu_rms_norm.py` | `PLATFORM_RMS_WEIGHT_REGISTER`（合并进 `RMS_WEIGHT_REGISTER`）；`IntelXpuRMSWeight` |
| `lightx2v_platform/ops/rope/intel_xpu/minimax_h3_rope.py` | `PLATFORM_ROPE_REGISTER`（合并进 `ROPE_REGISTER`）；`MiniMaxH3XpuRope` |
| `lightx2v/models/networks/base_model.py` | `BaseTransformerModel`；`_init_offload_manager` |
| [通用注册表](../../../../../../lightx2v/utils/registry_factory.py) · [平台注册表](../../../../../../lightx2v_platform/registry_factory.py) | 检查平台算子的注册与分派 |
| `lightx2v_platform/ops/attn/template.py` | 平台 attention 模板；当前没有 `load_state_dict_from_disk` |
| `lightx2v_platform/ops/attn/intel_xpu/xpu_cute_attn.py` | `IntelXpuCuteAttnWeight`（CUTE 优化注意力） |
| `lightx2v_platform/ops/attn/intel_xpu/xpu_sla_attn.py` | `sla_block_map`/`sparse_block_attention`/`sla_sparse_attention` XPU 封装，供 `dynamic_sparse_attn` 调用 |
| `lightx2v_platform/ops/attn/intel_xpu/minimax_h3_xpu_cute.py` | VAE 专用 D64 CUTE attention，`vae_attn_type: minimax_h3_xpu_cute` |
| `lightx2v_platform/ops/norm/intel_xpu/xpu_qkv_norm_rope.py` | `"intel_xpu"` 融合 QKV Norm+RoPE 后端，注册进 `QKV_NORM_ROPE_REGISTER` |
| `lightx2v/models/networks/minimax_h3/infer/fused_qkv.py` | 融合 QKV Norm+RoPE 的通用 Triton fallback（`qkv_norm_rope_type: "triton"`） |
| `lightx2v/models/networks/minimax_h3/model.py` | TP 权重切分 `_tp_split`：0-D 标量复制，列并行 1-D bias/scale 切分，行并行 bias 复制 |
