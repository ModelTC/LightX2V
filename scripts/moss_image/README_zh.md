# MOSS-Image

[English](README.md) | 简体中文

[MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 和 [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) 共用 `--model_cls moss_image --task t2i`。切换权重目录即可切换模型。两者都可以用自然语言或官方 Layout JSON 字符串生成单张图片。

## 准备权重

先安装 LightX2V 和对应设备的依赖。验证环境使用 PyTorch 2.11、Transformers 5.12.1（Qwen3.5）和 Diffusers 0.38.0（FLUX.2 VAE）。下载所选权重，使用 Base 时将命令中的两处 `SFT` 改成 `Base`。

```bash
hf download OpenMOSS-Team/MOSS-Image-SFT --local-dir /path/to/MOSS-Image-SFT
```

运行前，在要使用的 CLI 或服务脚本顶部填写本机路径和 GPU 编号。下文命令均从仓库根目录执行。

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/MOSS-Image-SFT
export CUDA_VISIBLE_DEVICES=0
```

`model_path` 下需要有 `transformer/`、`text_encoder/`、`tokenizer/`、`vae/` 和 `scheduler/`。脚本沿用官方精度设置，`DTYPE=BF16` 用于文本编码器和 DiT，`SENSITIVE_LAYER_DTYPE=FP32` 用于 VAE 解码。初始噪声、CFG 合成和 Euler 更新在代码中使用 FP32。

## 命令行

按场景选择脚本。脚本会加载 `scripts/base/base.sh`，使用 seed 42，并把 PNG 保存到 `save_results/`。单卡默认使用 GPU 0，双卡默认使用 GPU 0 和 1，可通过 `CUDA_VISIBLE_DEVICES` 指定其他设备。

| 场景 | 脚本 | 默认宽 × 高 |
| --- | --- | --- |
| 普通文生图 | [run_moss_image_t2i.sh](run_moss_image_t2i.sh) | 1024 × 1024 |
| 双卡序列并行 | [run_moss_image_t2i_sp2.sh](run_moss_image_t2i_sp2.sh) | 1024 × 1024 |
| Layout 排版 | [run_moss_image_t2i_layout.sh](run_moss_image_t2i_layout.sh) | 1536 × 864 |
| SFT + DMD2，需先[下载 LoRA](#diffsynth-dmd2-8-步-lora) | [run_moss_image_t2i_dmd2.sh](run_moss_image_t2i_dmd2.sh) | 2048 × 2048 |

```bash
bash scripts/moss_image/run_moss_image_t2i.sh
bash scripts/moss_image/run_moss_image_t2i_sp2.sh
bash scripts/moss_image/run_moss_image_t2i_layout.sh
```

直接在脚本中修改 `prompt`、`--size`、`--seed` 和 `--save_result_path`。`--size` 依次填写高、宽，均须为 16 的正整数倍。默认配置为 50 步、CFG 3，负向分支跳过从 0 编号的第 22 层。可在推理命令中添加 `--negative_prompt`，也可在配置中设置 `"uncond_skip_layers": []` 关闭跳层。

要用 SP2 或 DMD2 生成同一版式，将对应脚本中的 `prompt` 改为 `prompt=$(cat "$lightx2v_path/scripts/moss_image/layout.json")`，尺寸改为 `--size 864 1536`。

[版式示例](layout.json) 的画布为 1536 × 864。模型将整个 `prompt` 作为文本编码，包含聊天模板在内最长 4096 个 token。修改 `summary.caption` 描述整体画面，在 `items` 中修改文字、插图和位置。示例使用 `abs_centralized` 和 `yxyx`，以画布中心为原点，框依次写上、左、下、右的像素坐标。向右、向下为正。生成结果是位图，排版位置和字形可能有偏差。

## 服务与 POST 客户端

### 启动服务

从[单卡](server/start_server.sh)、[双卡 SP2](server/start_server_sp2.sh) 和 [SFT + DMD2](server/start_server_dmd2.sh) 中选一个启动。DMD2 需要先[下载 LoRA](#diffsynth-dmd2-8-步-lora)。服务默认监听 `127.0.0.1:8000`，同一个服务即可接收普通提示词和 Layout。

```bash
bash scripts/moss_image/server/start_server.sh
# 或
bash scripts/moss_image/server/start_server_sp2.sh
# 或
bash scripts/moss_image/server/start_server_dmd2.sh
```

### 提交请求

等待服务就绪后，在另一个终端运行[普通文生图](server/post_t2i.py)或 [Layout](server/post_t2i_layout.py) 客户端。

```bash
python scripts/moss_image/server/post_t2i.py
python scripts/moss_image/server/post_t2i_layout.py
```

两个客户端均向 `POST /v1/tasks/image/` 提交请求，返回 `task_id`。普通文本直接赋给 `prompt`。Layout 客户端读取 [layout.json](layout.json)，使用 `json.dumps(layout, ensure_ascii=False, separators=(",", ":"))` 生成 `prompt` 字符串。生成完成后，服务端将两张图分别保存为 `save_results/server_cache/outputs/` 下的 `moss_image_t2i.png` 和 `moss_image_t2i_layout.png`。可通过 `GET /v1/tasks/{task_id}/status` 查询进度，完成后通过 `GET /v1/tasks/{task_id}/result` 下载图片。

如需同步返回 PNG，可使用仓库的 [同步客户端](../server/post_sync_t2i_base64.py) 调用 `POST /v1/tasks/sync`。

```bash
python scripts/server/post_sync_t2i_base64.py \
  --prompt "$(cat scripts/moss_image/layout.json)" --size 864 1536 --seed 42 \
  --output save_results/moss_image_server.png
```

## 推理配置

普通推理、Layout、双卡 SP2、CPU 卸载和 DMD2 均默认开启编译和启动预热。要使用 CPU 卸载，将单卡脚本中的配置参数改为 `--config_json "$lightx2v_path/configs/moss_image/moss_image_offload.json"`。

- `cpu_offload` 按模型卸载。文本编码器、DiT、VAE 依次移入 GPU，各自执行完即返回 CPU。显存需要容纳最大的单个组件及中间张量。
- 双卡脚本用 `torchrun` 启动两个进程，按序列切分同一个请求的图文 token，用 Ulysses 交换注意力头。每卡各有一份权重。
- `use_compile` 使用 `torch.compile` 编译 DiT 块。`warmup` 在启动时执行一次文本编码、一步去噪和 VAE 解码。可在当前配置中将任一开关独立设为 `false`。首次编译会增加启动时间。可在 `request_defaults` 中设置代表性的 `size` 和 `prompt`，其他尺寸或提示词长度可能触发额外编译。

## DiffSynth DMD2 8 步 LoRA

[DiffSynth-Studio 的 DMD2 权重](https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA) 在 **SFT** 上训练。保持脚本中的 `model_path` 指向 MOSS-Image-SFT。在仓库根目录下载带 `-dmd2` 后缀的文件，或修改 [8 步配置](../../configs/moss_image/moss_image_dmd2.json) 中的 `lora_configs[0].path` 指向已有文件。

```bash
mkdir -p models/MOSS-Image-SFT-TurboLoRA
curl -fL https://modelscope.cn/models/DiffSynth-Studio/MOSS-Image-SFT-TurboLoRA/resolve/master/model-8steps-dmd2.safetensors \
  -o models/MOSS-Image-SFT-TurboLoRA/model-8steps-dmd2.safetensors

bash scripts/moss_image/run_moss_image_t2i_dmd2.sh
bash scripts/moss_image/server/start_server_dmd2.sh
```

服务端仍使用上面的客户端。配置按强度 1 在启动时合并 LoRA，使用 8 步和 CFG 1，每步仅计算正向分支。日志应显示 `Applied 252 LoRA weight adjustments out of 252 possible`。普通请求省略尺寸时默认 2048 × 2048。为了和 DiffSynth 对齐，配置用 `latent_dtype: bf16` 在每步开始时把 latent 转成 BF16，Euler 更新仍用 FP32。切回普通配置并重启即可恢复 50 步推理，原始权重文件保持不变。
