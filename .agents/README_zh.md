# Codex 技能

[English](README.md) | 简体中文

从 LightX2V 仓库根目录或子目录启动 Codex。扫描从工作目录向上到 Git 根目录，直接打开仓库的父目录会漏掉项目技能。按任务查找入口可看 [AGENTS.md](../AGENTS.md)。[官方加载规则](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills)

Codex 可根据任务自动选择 `skills/` 下的所有技能，包括嵌套目录中的 Intel XPU 和 GPU 内核技能。可在 Codex CLI 或 IDE 扩展中用 `/skills` 浏览全部入口，用 `$技能名` 指定任一技能，例如 `$convert-weights`。[调用说明](https://learn.chatgpt.com/docs/build-skills#how-chatgpt-and-codex-use-skills)

## 代码、权重、视频与网格工具

| 任务 | 入口 |
|---|---|
| 代码贡献与交付检查 | [contribute-code](skills/contribute-code/SKILL.md) |
| 精简冗余代码与重复校验 | [remove-ai-code-smell](skills/remove-ai-code-smell/SKILL.md) |
| 权重键名映射、合并 LoRA、量化、按 block 分片、导出 dummy 元数据 | [convert-weights](skills/convert-weights/SKILL.md) |
| 提取 LoRA、导出学生权重、采集轨迹和重建 Qwen-Image 2.1 LoRA | [extract-weights](skills/extract-weights/SKILL.md) |
| 准备 Wan Animate 的姿态、人脸和替换蒙版，或 LTX-2.3 的姿态和边缘控制视频 | [preprocess-video](skills/preprocess-video/SKILL.md) |
| 用 Hunyuan3D-2.1 根据参考图生成网格纹理 | [paint-mesh](skills/paint-mesh/SKILL.md) |

任务脚本和指南分别位于 [权重转换](../tools/convert/)、[权重提取](../tools/extract/)、[视频预处理](../tools/preprocess/) 和 [网格纹理生成](../tools/postprocess/hunyuan3d/)。

## 性能工具

| 任务 | 入口 |
|---|---|
| 核心算子后端比较，含独立 SP attention 调优 | [benchmark-core-ops](skills/benchmark-core-ops/SKILL.md) |
| 真实函数/模块性能采集与分析，含多 rank | [profile-model-module](skills/profile-model-module/SKILL.md) |
| 同一完整模块的 TP/SP 执行方案比较 | [benchmark-module-parallelism](skills/benchmark-module-parallelism/SKILL.md) |

模块并行比较可按需复用 SP 算子筛选和模块分析。每个技能都链接到对应的报告模板和共用的 [GPU 资源观测指南](../tools/runtime/AGENTS.md)。

## 模型与推理

| 任务 | 入口 |
|---|---|
| 新模型原生接入 | [support-new-model](skills/support-new-model/SKILL.md) |
| 编写和审查 MiniMax H3 参考视频编辑提示词 | [h3-video-edit](skills/h3-video-edit/SKILL.md) |
| Eager warmup | [support-model-warmup](skills/support-model-warmup/SKILL.md) |
| torch.compile | [support-model-compile](skills/support-model-compile/SKILL.md) |
| CPU block offload 与共享权重 | [support-cpu-block-offload](skills/support-cpu-block-offload/SKILL.md) |
| 静态 block 常驻权重与独立估测 | [support-static-block-residency](skills/support-static-block-residency/SKILL.md) |
| 连续 pinned 权重布局 | [support-contiguous-block-offload](skills/support-contiguous-block-offload/SKILL.md) |

## 平台技能

通用流程放在 `skills/` 下。平台专属技能放在 `skills/platforms/<平台名>/` 下，平台名沿用 `scripts/platforms/` 和 `configs/platforms/` 的目录名。各平台按实际任务分组。

### Intel XPU

| 任务 | 入口 |
|---|---|
| Intel XPU 接入与排障 | [model-enable-intel-xpu](skills/platforms/intel_xpu/inference/model-enable-intel-xpu/SKILL.md) |
| XPU 首次运行诊断 | [xpu-exec](skills/platforms/intel_xpu/inference/xpu-exec/SKILL.md) |

#### Intel GPU 内核

- 硬件、ESIMD、内存、DPAS、barrier 与性能分析。[基础能力索引](skills/platforms/intel_xpu/kernel-basics/README.md)
- GEMM、GEMV、Flash Attention 与量化。[具体内核索引](skills/platforms/intel_xpu/operators/README.md)
- Python wheel 集成涵盖当前仓库的构建入口和旧 Windows 示例工程。[集成 skill](skills/platforms/intel_xpu/integration/sycl-esimd-to-python-wheel/SKILL.md) · [Windows 示例](skills/platforms/intel_xpu/integration/sycl-esimd-to-python-wheel/assets/lightx2v_kernel_xpu/README.md)

## 技能文件

每个技能只维护一份 `SKILL.md`。调用策略和界面信息写在 `agents/openai.yaml` 中，参考资料和示例按需放在 `references/` 和 `assets/` 中。`kernel-basics/` 和 `operators/` 的 `README.md` 用作索引。
