# Intel XPU 算子与权重

通用模型接入见 [support-new-model](../../../../../support-new-model/SKILL.md)。从 [XPU 启动脚本](../../../../../../../scripts/platforms/intel_xpu/) 找到匹配的 [部署配置](../../../../../../../configs/platforms/intel_xpu/)，沿模型实际加载的权重类和推理类确认算子与设备要求。

## INT8/FP8 转换

先核对 checkpoint 的键名、block 前缀、线性层布局和需保留原精度的张量。按 [convert-weights](../../../../../convert-weights/SKILL.md) 选择映射、量化或分片工具。转换峰值内存过高时，参考[流式转换](streaming-conversion.md)中的限制和验证方法。

[XPU 矩阵乘实现](../../../../../../../lightx2v_platform/ops/mm/intel_xpu/mm_weight.py) 对以下两种格式均使用按输出通道保存的权重 scale。抽查权重、scale 的形状与 dtype，核对加载后的实际执行路径。

| 后端 | 执行要求 |
| --- | --- |
| `int8-intel-xpu` | 需要 `onednn_w8a8_int8` 和 FP16/BF16 激活，详见 [INT8 DiT 权重](../SKILL.md#int8-dit-权重) |
| `fp8-intel-xpu` | 优先使用 `onednn_w8a16_fp8`。内核不可用或调用失败时可能反量化后执行线性层，测量前确认实际分支 |

## 注意力、归一化与 RoPE

- Wan 使用 `self_attn_1_type`、`cross_attn_1_type` 和按需启用的 `cross_attn_2_type`。MiniMax H3 使用 `attn_type` 和 `refiner_attn_type`。按模型核对 head_dim、layout 和 mask。
- [`intel_xpu_cute_attn`](../../../../../../../lightx2v_platform/ops/attn/intel_xpu/xpu_cute_attn.py) 依赖 Linux CUTE 构建。[`intel_xpu_flash_attn`](../../../../../../../lightx2v_platform/ops/attn/intel_xpu/xpu_flash_attn.py) 缺少 ESIMD SDP 时回退到输入设备上的 torch SDPA。两个适配器均不传递 causal 或 mask。需要这些语义时，选择 [`torch_sdpa`](../../../../../../../lightx2v/common/ops/attn/torch_sdpa.py) 并检查调用方传递的 `causal` 或 `attn_mask`。
- Wan 的 `rms_norm_type` 和 H3 的 `rms_type` 可选择 [`intel_xpu`](../../../../../../../lightx2v_platform/ops/norm/intel_xpu/xpu_rms_norm.py)。检查设备、隐藏维度、精度和内核可用性，确认是否执行 ESIMD。
- 依据模型布局选择 `torch_real_rope` 或 `torch_complex_rope`。H3 的部分旋转使用 `minimax_h3_xpu_rope`。投影融合和 Norm/RoPE 融合由不同开关控制，见 [H3 融合配置](../SKILL.md#torchcompile-与融合算子minimax-h3-xpu-配置)。

## 权重卸载

- 复用 [WeightAsyncStreamManager](../../../../../../../lightx2v/common/offload/manager.py) 的 XPU 同步逻辑。检查 pinned 源张量在搬运期间的存活期以及设备缓冲区的复用顺序，避免在交换缓冲区前后重复同步。
- [Wan](../../../../../../../lightx2v/models/networks/wan/infer/offload/transformer_infer.py) 可参考 block、phase 和 lazy 路径。仅当加载器按 block 从磁盘读取时才[按块分片](../../../../../../../tools/convert/shard/SKILL.md)。
- [MiniMax H3](../../../../../../../lightx2v/models/networks/minimax_h3/model.py) 仅支持 model 和 block 卸载，要求 `lazy_load=false`。按 [XPU 启动指南](../../xpu-exec/SKILL.md#步骤-3确认组件完整) 核对 AdaLN cache。

## 前置条件：编译 sycl_kernels

使用 CUTE attention 或 INT8 GEMM 前，先确认已安装的 `sycl_kernels` 包含目标内核。

当前 LightX2V 使用仓库根目录的 `lightx2v_kernel/intel_xpu/`。skill 内旧 Windows 工程保留为独立历史参考包，其接口、构建和二进制不代表当前支持。构建细节见 [wheel 集成说明](../../../integration/sycl-esimd-to-python-wheel/SKILL.md)。

- Linux `build.sh` 将 `XPU_TARGET=bmg|ptl-h`（默认 `bmg`）传给 CMake/CUTE，`build_version.py` 添加 `+bmg` / `+ptlh` 后缀。但独立的 `lgrf_uni/build.sh` 仍写死 legacy ESIMD SDP 的 `ptl-h` 目标，不读取该变量；wheel 后缀不代表其中所有内核均适用于该设备。
- Windows `build.bat` 当前在 ESIMD 编译命令中写死 `ptl-h`，没有读取 `XPU_TARGET`，并关闭 CUTE。仅设置环境变量不能把它变为另一硬件目标；先核对 DLL 和 CMake 目标是否与实际设备一致。
- 不按“Arc”名称猜 AOT target；先读取设备信息并核对编译器支持。按实际产物选择一个 wheel，避免通配符同时安装多个 target 的 wheel。
- oneAPI、oneDNN 和 PyTorch ABI 必须匹配。以当前项目构建文件、[环境说明](../../../../../../../lightx2v_kernel/intel_xpu/README.md) 和目标机器实测为依据，不在 skill 中另维护固定版本推荐。

Linux 示例（CUTE 目标为 BMG；使用 legacy SDP 前还须核对或修改其独立构建目标）：
```bash
source /opt/intel/oneapi/setvars.sh
cd lightx2v_kernel/intel_xpu
XPU_TARGET=bmg ./build.sh
ls dist/*.whl
# 从输出中选择本次构建的 wheel，再用 python -m pip install <wheel> 安装
```

## 运行验证

以现有 Wan 1.3B 通用 SDPA 配置做入口示例（运行前填模型路径）：
```bash
export PLATFORM=intel_xpu
python -m lightx2v.infer \
    --model_cls wan2.1 --task t2v \
    --model_path /path/to/Wan2.1-T2V-1.3B \
    --config_json configs/platforms/intel_xpu/wan_t2v_1_3.json \
    --prompt "A red ball bouncing" \
    --save_result_path output/test.mp4
```

固定模型、输入、精度和 seed，逐项替换算子并与基线比较。记录实际执行的内核、数值差异和设备内存峰值。验证连续请求，并区分算子测试和完整生成结果。
