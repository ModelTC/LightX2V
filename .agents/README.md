# Codex skills

English | [简体中文](README_zh.md)

Start Codex in the LightX2V checkout or a subdirectory. Discovery walks up to the Git root, so starting in the parent of the checkout skips these skills. See [AGENTS.md](../AGENTS.md) for the task guide and [Codex discovery rules](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills) for details.

Codex can automatically select any skill under `skills/`, including the nested Intel XPU and GPU kernel skills. In Codex CLI or the IDE extension, use `/skills` to browse all entries or type `$skill-name` to select one, for example `$convert-weights`. [Invocation guide](https://learn.chatgpt.com/docs/build-skills#how-chatgpt-and-codex-use-skills)

## Code, checkpoint, video and mesh tools

| Task | Skill |
|---|---|
| Code contributions and delivery checks | [contribute-code](skills/contribute-code/SKILL.md) |
| Remove redundant code and excessive defensive checks | [remove-ai-code-smell](skills/remove-ai-code-smell/SKILL.md) |
| Map keys, merge LoRA, quantize, shard by block or export dummy metadata | [convert-weights](skills/convert-weights/SKILL.md) |
| Extract a LoRA, export student weights or reconstruct a Qwen-Image 2.1 LoRA | [extract-weights](skills/extract-weights/SKILL.md) |
| Prepare Wan Animate pose, face and replacement inputs or LTX-2.3 pose and edge controls | [preprocess-video](skills/preprocess-video/SKILL.md) |
| Texture a mesh from a reference image with Hunyuan3D-2.1 | [paint-mesh](skills/paint-mesh/SKILL.md) |

Find task guides and scripts under [weight conversion](../tools/convert/), [weight extraction](../tools/extract/), [video preprocessing](../tools/preprocess/) and [mesh texturing](../tools/postprocess/hunyuan3d/).

## Performance tools

| Task | Skill |
|---|---|
| Compare core operator backends, including standalone SP attention tuning | [benchmark-core-ops](skills/benchmark-core-ops/SKILL.md) |
| Capture and analyze performance of real functions or modules, including multi-rank runs | [profile-model-module](skills/profile-model-module/SKILL.md) |
| Compare TP/SP strategies for the same complete module | [benchmark-module-parallelism](skills/benchmark-module-parallelism/SKILL.md) |

Module parallelism comparisons can reuse SP operator screening and module profiling. Each skill links to its report templates and the shared [GPU resource guide](../tools/runtime/AGENTS.md).

## Models and inference

| Task | Skill |
|---|---|
| Native integration of a new model | [support-new-model](skills/support-new-model/SKILL.md) |
| Write and review MiniMax H3 reference video editing prompts | [h3-video-edit](skills/h3-video-edit/SKILL.md) |
| Eager warmup | [support-model-warmup](skills/support-model-warmup/SKILL.md) |
| torch.compile | [support-model-compile](skills/support-model-compile/SKILL.md) |
| CPU block offload and shared weights | [support-cpu-block-offload](skills/support-cpu-block-offload/SKILL.md) |
| Static block weight residency and standalone estimates | [support-static-block-residency](skills/support-static-block-residency/SKILL.md) |
| Contiguous pinned weight layout | [support-contiguous-block-offload](skills/support-contiguous-block-offload/SKILL.md) |

## Platform skills

Keep shared workflows in `skills/`. Place platform-specific skills under `skills/platforms/<platform>/`, using the platform name from `scripts/platforms/` and `configs/platforms/`. Group skills by task as needed.

### Intel XPU

| Task | Skill |
|---|---|
| Intel XPU integration and troubleshooting | [model-enable-intel-xpu](skills/platforms/intel_xpu/inference/model-enable-intel-xpu/SKILL.md) |
| Intel XPU first-run diagnostics | [xpu-exec](skills/platforms/intel_xpu/inference/xpu-exec/SKILL.md) |

#### Intel GPU kernels

- Hardware, ESIMD, memory, DPAS, barriers, and performance analysis. [Kernel fundamentals index](skills/platforms/intel_xpu/kernel-basics/README.md)
- GEMM, GEMV, Flash Attention, and quantization. [Kernel-specific skills index](skills/platforms/intel_xpu/operators/README.md)
- Python wheel integration covers the current repository build and an older Windows example project. [Integration skill](skills/platforms/intel_xpu/integration/sycl-esimd-to-python-wheel/SKILL.md) · [Windows example](skills/platforms/intel_xpu/integration/sycl-esimd-to-python-wheel/assets/lightx2v_kernel_xpu/README.md)

## Skill files

Keep one `SKILL.md` per skill. Use `agents/openai.yaml` for invocation policy and UI metadata, and `references/` and `assets/` for supporting material. The `README.md` files in `kernel-basics/` and `operators/` serve as indexes.
