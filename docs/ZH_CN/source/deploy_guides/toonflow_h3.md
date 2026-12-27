# 从一段剧本到数十段分镜，Toonflow 如何调用 LightX2V 的本地 H3 服务

[Toonflow](https://github.com/HBAI-Ltd/Toonflow-app) 是一个强大的 video harness，包含白模预演、无限画布、短剧生成等多种当前 AI 视频应用强需求。依托于 Toonflow 的 Agent，我们期望将 LightX2V 的本地推理能力集成于其中。我们利用 LightX2V 的本地 H3 服务，实现了剧本 → 分镜 → 成片的完整流程，以下分享细节。

## Toonflow 怎样把任务交给 GPU

Toonflow Agent 用语言模型（LLM）读剧本、写分镜和调用画布工具。对于图像和视频节点，Toonflow 后端适配器发送 HTTP 请求，Toonflow 将返回的 PNG 或 MP4 保存为项目素材。在 LightX2V 服务端，H3 Image 和 H3 Video（本文使用 Ref2AV）分别提供一个 HTTP 地址，每个服务都可以用一张或多张 GPU。Toonflow 后端适配器只需要知道这两个地址。

```text
Toonflow 画布 / Agent
        │
        ▼
Toonflow 后端 · lightx2vHttpH3.ts
        ├── H3 Image HTTP  :18540  →  图像服务的 GPU  →  定妆图、场景图、道具图
        └── H3 Ref2AV HTTP :18541  →  视频服务的 GPU  →  带声音的分镜
```

接入时导入 LightX2V 预配置 `lightx2vHttpH3.ts`。文本模型在 Toonflow 中单独配置。[获取预配置](../../../../scripts/server/toonflow/lightx2vHttpH3.ts)

## 在 GPU 主机上部署两个 HTTP 服务

### 为图像和视频分别选卡

下文的启动命令在同一台 Linux 主机上使用两张 H200。H3 Image 单独使用 GPU `0`，H3 Ref2AV 单独使用 GPU `1`。如果空闲卡的编号不同，调整两条启动命令里的 `CUDA_VISIBLE_DEVICES`，让两个服务各用一张卡。

### 准备环境、权重与缓存

请激活支持 CUDA 的 LightX2V 环境，也可直接使用现有 Docker 镜像。示例使用 SageAttention 2。在仓库根目录执行 `pip install -e lightx2v_kernel/nvidia/triton`，供视频模型的量化和归一化算子使用。H3 Image 的 Qwen3-VL 编码器需要 `transformers>=5.15.0`。主机内存需能容纳配置卸载到 CPU 的权重。详见 [LightX2V 环境安装](../getting_started/quickstart.md)。

在 GPU 主机上开两个终端，各自进入同一个 LightX2V 仓库的根目录、激活同一个 Python 环境，并执行以下公共设置。已有权重时把路径改成现有的模型根目录。两个服务都使用仓库自带的单卡配置。

```bash
export H3_IMAGE_MODEL="$HOME/models/MiniMax-H3-Image"
export H3_VIDEO_MODEL="$HOME/models/MiniMax-H3"
export H3_IMAGE_CONFIG="$PWD/configs/minimax_h3_image/minimax_h3_image.json"
export H3_VIDEO_CONFIG="$PWD/configs/minimax_h3/minimax_h3.json"
```

首次部署可在任一终端用 Hugging Face CLI 下载权重，每个模型下载一次。图像端需要模型附带的 Qwen3-VL、VAE 和 PDD 文件，视频端的 `ref2av` 分支需要 `transformer_ref/`。

```bash
hf download MiniMaxAI/MiniMax-H3-Image --local-dir "$H3_IMAGE_MODEL"
hf download MiniMaxAI/MiniMax-H3 --local-dir "$H3_VIDEO_MODEL"
```

**视频生成推荐使用 Ref2AV 的 8 步 Turbo Fusion LoRA。** 从模型页下载 LightX2V 格式的 `minimax_h3_ref2v_turbo_fusion_8step_v1.0.safetensors`。复制上面的单卡视频配置，将 `infer_steps` 设为 `8`、`scheduler_type` 设为 `euler`，并在 `lora_configs` 中添加一个条目，将其 `path` 设为下载文件的本地路径。将 `H3_VIDEO_CONFIG` 指向这份配置。[下载 MiniMax-H3 Turbo Fusion 权重](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/tree/main)

示例配置默认启用 AdaLN 缓存。首次部署时，用各服务选定的模型权重、分支和配置 JSON 生成缓存。下面两条命令在同一张空闲 GPU 上依次运行，分别导出 H3 Image 和 H3 Video（Ref2AV）的缓存。已有匹配缓存的模型可跳过对应命令。

```bash
python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_cls minimax_h3_image --model_path "$H3_IMAGE_MODEL" \
  --config_json "$H3_IMAGE_CONFIG"

python tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
  --model_cls minimax_h3 --model-variant ref2av --model_path "$H3_VIDEO_MODEL" \
  --config_json "$H3_VIDEO_CONFIG"
```

H3 Video 改用张量并行（TP）或序列并行（SP）时，各进程从 `adaln_cache_dir` 加载同一份视频缓存。只调整并行卡数或 TP/SP 划分时，可以直接复用已有缓存。更换基模型、LoRA 或调度时间步时，请使用与新配置匹配的缓存。

### 分别启动图像与视频服务

**GPU 终端一**用 `python` 在 GPU `0` 上启动单卡图像服务。省略 `--task` 后，同一服务可以接收文生图 `t2i` 和参考图编辑 `i2i`。

```bash
CUDA_VISIBLE_DEVICES="0" LIGHTX2V_CACHE_DIR="$PWD/save_results/toonflow/image" \
  python -m lightx2v.server \
    --model_cls minimax_h3_image --model_path "$H3_IMAGE_MODEL" \
    --config_json "$H3_IMAGE_CONFIG" \
    --host 127.0.0.1 --port 18540 --metric_port 18542
```

**GPU 终端二**用 `python` 在 GPU `1` 上启动单卡视频服务。`--model-variant ref2av` 加载参考生成分支 `transformer_ref/`。每个视频请求通过 `task` 指定 `ref2av`。图像和视频服务各有自己的 API 端口、指标端口和任务文件目录。

```bash
CUDA_VISIBLE_DEVICES="1" LIGHTX2V_CACHE_DIR="$PWD/save_results/toonflow/video" \
  python -m lightx2v.server \
    --model_cls minimax_h3 --model-variant ref2av --model_path "$H3_VIDEO_MODEL" \
    --config_json "$H3_VIDEO_CONFIG" \
    --host 127.0.0.1 --port 18541 --metric_port 18543
```

需要多卡推理时，仓库提供 H3 Image 和 H3 Video 的 `torchrun` 启动脚本，默认均为四卡 SP4。视频也可选 `minimax_h3_tp.json` 做双卡 TP2。使用脚本时，填入实际的仓库路径、模型路径和 GPU 编号，将 `--nproc_per_node` 设为该服务的卡数。在 H3 Video 启动脚本中，将 `--model-variant` 设为 `ref2av`。两个服务沿用上面各自的监听地址、API 端口和指标端口。[H3 Image 多卡启动脚本](../../../../scripts/minimax_h3_image/server/start_server_sp4.sh) · [H3 Video 多卡启动脚本](../../../../scripts/minimax_h3/server/start_server_parallel.sh)

### 服务地址转发（可选）

如果 Toonflow 后端与 H3 都直接运行在同一台主机上，可以用 `localhost` 连接。本例将 H3 绑定在远端 GPU 主机的 `localhost` 地址，在运行 Toonflow 后端的机器上建立 SSH 转发。把 `gpu-user@gpu-host` 换成自己的 SSH 登录目标，保持该终端打开。

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18540:127.0.0.1:18540 \
  -L 127.0.0.1:18541:127.0.0.1:18541 \
  gpu-user@gpu-host
```

转发右侧的 `127.0.0.1` 是 SSH 服务器看到的地址。

## 在 Toonflow 导入适配器，生成第一条分镜

1. 首次使用时，可在 Windows、macOS 或 Linux 上启动 Toonflow 桌面版或 Web 版。[Toonflow 安装说明](https://github.com/HBAI-Ltd/Toonflow-app#4--%E4%B8%8B%E8%BD%BD%E5%B9%B6%E5%AE%89%E8%A3%85)
2. 打开 Toonflow，进入「设置 → 媒体模型 → 添加供应商 → 自定义供应商 → 文件导入」。选择 LightX2V 仓库中的 `scripts/server/toonflow/lightx2vHttpH3.ts`，点击「添加供应商」。
3. 在「LightX2V H3 · Native HTTP」卡片点击「编辑模型」，按下表填入**服务根地址**并保存。这两个字段对应适配器里的 `rules`，换主机、改端口都在这里设置。
4. 使用 Agent 时，在「设置 → 文本模型」配置支持工具调用的**语言模型**，在项目对话中指定上述两个**本地 H3 媒体模型**。可以请 Agent「用 H3 Image 生成一张人物参考图，再用这张图和 H3 Ref2AV 生成一段 8 秒的竖屏视频，放回画布」，走完一次从图像到视频的流程。

| 供应商设置字段 | 本例从 Toonflow 后端访问的地址 | 画布模型 ID |
| --- | --- | --- |
| H3 Image HTTP base URL | `http://127.0.0.1:18540` | `h3HttpImage` |
| H3 Ref2AV HTTP base URL | `http://127.0.0.1:18541` | `h3HttpRef2av` |

## 一次生成请求里有什么

下面是一次同类视频请求的字段示意，省略了参考图字节，并缩短了提示词。`size` 的顺序是**高、宽**。

```json
{
  "task": "ref2av",
  "prompt": "人物外观参照 <Picture 1>，服装参照 <Picture 2>，室内场景参照 <Picture 3>。人物转身看向镜头，镜头从中景缓缓推进到近景。",
  "image_path": ["第一张图的 Base64", "第二张图的 Base64", "第三张图的 Base64"],
  "size": [1024, 576],
  "num_frames": 192,
  "save_result_path": "shot-01.mp4"
}
```

| 环节 | LightX2V 原生 HTTP 协议 |
| --- | --- |
| 提交任务 | `POST /v1/tasks/image/` 或 `POST /v1/tasks/video/` 返回 `task_id`。图像端根据 `/openapi.json` 识别单任务或多任务模式，多任务时随请求提交 `t2i` 或 `i2i`。 |
| 等待推理 | `GET /v1/tasks/{task_id}/status` 从 `pending`、`processing` 进入 `completed`。适配器也会将 `failed` 和 `cancelled` 反馈给 Toonflow。 |
| 取回成品 | `GET /v1/tasks/{task_id}/result` 返回 PNG 或 MP4 文件内容。适配器交回二进制素材，Toonflow 保存至工作区，画布即可预览。 |

详见 [LightX2V 服务接口](deploy_service.md)。

## 从剧本到成片的几轮对话

把剧本贴进同一个 Toonflow 项目对话，后续可以一边看画布，一边告诉 Agent 怎么剪。H3 Image 和 H3 Ref2AV 负责生成素材。到了剪辑阶段，Agent 可以调用 Toonflow 中已配置的 FFmpeg 裁切、拼接镜头并导出 MP4。下面是一组示例指令。

1. **先看分镜。** 「把下面的剧本拆成约一分钟的竖屏短剧。按顺序给镜头编号，写出每一镜的动作、台词和预计时长，把分镜表放到画布上。」把剧本接在这条消息后面。
2. **生成素材，看粗剪。** 「按确认的分镜，用 H3 Image 生成人物和场景参考图，再用 H3 Ref2AV 逐镜生成带原声的片段。按剧本顺序剪一版粗剪，放回画布让我从头看到尾。」
3. **给粗剪配 BGM。** 把选好的音乐放到画布上，然后告诉 Agent：「用这段音乐给粗剪配乐，保留原有的对白和环境声，人物说话时把音乐压低。把配乐版作为新的视频节点放回画布，我想和原版对照听。」
4. **确认后导出。** 「用刚确认的版本导出整集 MP4，在画布上单独放一个名为『成片』的视频节点。保留原始分镜和粗剪，方便回看。」
