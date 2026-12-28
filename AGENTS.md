# LightX2V Task Guide

Read the `SKILL.md` for your task. Follow [contribute-code](.agents/skills/contribute-code/SKILL.md) when changing code. For inference tasks, start with the target model's launch scripts in `scripts/` and settings in `configs/` to trace the actual call path.

| Task | Skill or guide |
| --- | --- |
| Add a model or inference task | [support-new-model](.agents/skills/support-new-model/SKILL.md) |
| Add startup warmup or `torch.compile` support | [support-model-warmup](.agents/skills/support-model-warmup/SKILL.md) · [support-model-compile](.agents/skills/support-model-compile/SKILL.md) |
| Offload blocks to the CPU or share weights across processes | [support-cpu-block-offload](.agents/skills/support-cpu-block-offload/SKILL.md) |
| Store weights in contiguous pinned memory | [support-contiguous-block-offload](.agents/skills/support-contiguous-block-offload/SKILL.md) |
| Estimate how many blocks fit on the device or configure static block residency | [support-static-block-residency](.agents/skills/support-static-block-residency/SKILL.md) |
| Map checkpoint keys, merge LoRA adapters, quantize weights, shard by block, or export dummy model metadata | [convert-weights](.agents/skills/convert-weights/SKILL.md) |
| Extract a LoRA, export student weights or reconstruct a Qwen-Image 2.1 LoRA | [extract-weights](.agents/skills/extract-weights/SKILL.md) |
| Prepare or reuse Wan Animate conditioning videos or LTX-2.3 motion controls | [preprocess-video](.agents/skills/preprocess-video/SKILL.md) |
| Texture a mesh from a reference image with Hunyuan3D-2.1 | [paint-mesh](.agents/skills/paint-mesh/SKILL.md) |
| Find performance bottlenecks in a real model function or module | [profile-model-module](.agents/skills/profile-model-module/SKILL.md) |
| Compare operator backends or tune standalone SP attention | [benchmark-core-ops](.agents/skills/benchmark-core-ops/SKILL.md) |
| Compare TP/SP strategies for the same complete module | [benchmark-module-parallelism](.agents/skills/benchmark-module-parallelism/SKILL.md) |
| Monitor GPU usage and check for interference during measurements | [Resource guide](tools/runtime/AGENTS.md) · [gpu_watch usage](tools/runtime/README.md) |
| Run a model on Intel XPU for the first time | [xpu-exec](.agents/skills/platforms/intel_xpu/inference/xpu-exec/SKILL.md) |
| Enable or troubleshoot models on Intel XPU | [model-enable-intel-xpu](.agents/skills/platforms/intel_xpu/inference/model-enable-intel-xpu/SKILL.md) |
| Optimize Intel GPU kernels | [Intel GPU kernel index](.agents/README.md#intel-gpu-kernels) |
| Write or review MiniMax H3 prompts for reference video editing | [h3-video-edit](.agents/skills/h3-video-edit/SKILL.md) |
| Remove redundant code and duplicate checks | [remove-ai-code-smell](.agents/skills/remove-ai-code-smell/SKILL.md) |

Browse the full skill catalog in [English](.agents/README.md) or [Chinese](.agents/README_zh.md).
