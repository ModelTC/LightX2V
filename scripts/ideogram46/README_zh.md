# Ideogram 4.6 dev

[English](README.md)

`Ideogram-4.6-dev` 使用同一套权重提供文生图（`t2i`）、单图编辑和多图参考编辑（`i2i`）。LightX2V 原生 DiT 默认执行 12 步 Euler 采样，每步预测一次。

## 环境与权重

使用安装好 PyTorch、Transformers（Qwen3-VL）、Diffusers（AutoencoderKLFlux2）、OpenCV、Pillow 和 pillow-heif 的 LightX2V CUDA 环境。验证环境为 PyTorch 2.11.0+cu130、Transformers 5.12.1 和 Diffusers 0.38.0。

请先阅读[权重许可和访问条件](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)。从 Hugging Face 下载时，登录已获权的账号。也可以从 [ModelScope](https://modelscope.cn/models/ideogram-ai/Ideogram-4.6-dev) 下载同名 BF16 权重。

```bash
hf auth login
hf download ideogram-ai/Ideogram-4.6-dev --local-dir /path/to/Ideogram-4.6-dev
```

上述命令下载完整的模型仓库，其中的 `magic_prompt_lora/` 可供下方的 vLLM 服务直接使用。将启动脚本中的 `model_path` 指向下载目录，`lightx2v_path` 指向 LightX2V 仓库根目录，按空闲卡号设置 `CUDA_VISIBLE_DEVICES`。以下命令均在 LightX2V 仓库根目录执行。

LightX2V 直接编码 `prompt`，不会加载 Magic Prompt LoRA 或调用外部服务。可以直接输入自然语言，也可以传入增强后的 JSON 字符串。命令行和 HTTP 示例共用预先生成的[编辑提示词](prompts/i2i.json)和[文生图提示词](prompts/t2i.json)，原始提示词见启动脚本注释。

## 命令行推理

```bash
bash scripts/ideogram46/run_ideogram46_dev_i2i.sh
bash scripts/ideogram46/run_ideogram46_dev_t2i.sh
bash scripts/ideogram46/run_ideogram46_dev_i2i_offload.sh
bash scripts/ideogram46/run_ideogram46_dev_i2i_sp2.sh
```

每个脚本在 `save_results/` 下生成一张 PNG，文件名沿用脚本名并去掉 `run_`。编辑示例给[戴墨镜的猫](../../assets/inputs/imgs/img_0.jpg)加一顶红色渔夫帽。文生图示例输出 1024 × 1024。

- 用 `--prompt` 传入非空提示词，用 `--seed` 控制随机种子。文生图需指定 `--size 高 宽`，也可在启动配置的 `request_defaults.size` 里设置默认值。
- 编辑时用 `--image_path 第一张.jpg 第二张.jpg` 按提示词中的顺序传入参考图。每张图按需缩小，宽高向下对齐到 32 的倍数后独立编码。参考图合计最多 20,480 个 token。省略输出尺寸时，按首图的对齐尺寸生成，再恢复到首图原始宽高。
- 可用 `--size 高 宽` 覆盖输出尺寸。每边须在 256 到 8192 像素之间且为 16 的倍数，总像素不超过 4096²，长短边之比不超过 6。
- 输出尺寸与首图相同时，默认用 Snapback 恢复未修改区域的像素。可通过 `--no-snapback` 或 HTTP 的 `"snapback": false` 查看未恢复的结果。将结果作为下一次请求的参考图即可连续编辑。

## 推理配置

| [配置文件](../../configs/ideogram46) | 卡数 | 权重与计算分配 |
| --- | --- | --- |
| `ideogram46_dev.json` | 1 | 全部组件常驻 GPU |
| `ideogram46_dev_offload.json` | 1 | DiT 各层权重保存在 CPU 锁页内存中，GPU 通过 CUDA 事件交替复用两个缓冲区。输入输出投影、Qwen3-VL 和 VAE 常驻 GPU。 |
| `ideogram46_dev_sp2.json` | 2 | Ulysses 序列并行。每卡持有完整权重，处理补齐后一半的 token，注意力阶段每卡计算 18 个头中的 9 个。 |

三份配置都可以用于两种任务。

## HTTP 服务

修改 [start_server.sh](server/start_server.sh) 中的路径，启动服务。默认监听本机 8000 端口。

```bash
bash scripts/ideogram46/server/start_server.sh
```

预热完成后在另一个终端发起请求。

```bash
python scripts/ideogram46/server/post_i2i.py
python scripts/ideogram46/server/post_t2i.py
```

示例通过 `POST /v1/tasks/sync` 获取 PNG 数据，在客户端分别保存到 `save_results/ideogram46_dev_server_i2i.png` 和 `save_results/ideogram46_dev_server_t2i.png`。编辑客户端将图片编码为 Base64 列表。若需要异步执行，可将同样的请求体发送到 `POST /v1/tasks/`，通过 `GET /v1/tasks/{task_id}/status` 查询进度，完成后从 `GET /v1/tasks/{task_id}/result` 下载图片。

## 可选的外部提示词增强服务（PE）

如需提示词增强，可参考 [Ideogram 官方部署指南](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#faster-magic-prompt-on-a-separate-server)，用 vLLM 等在独立环境中部署 Qwen3-VL-8B-Instruct 和官方 [Magic Prompt LoRA](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/magic_prompt_lora)。以下示例使用本机 8100 端口。`--enable-tower-connector-lora` 让 LoRA 也作用于视觉编码器，编辑时需要它处理参考图。

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8100 --dtype bfloat16 --max-model-len 16384 \
  --enable-lora --max-lora-rank 128 --enable-tower-connector-lora \
  --lora-modules magic-prompt-llm=/path/to/Ideogram-4.6-dev/magic_prompt_lora \
  --limit-mm-per-prompt '{"image":8,"video":0}'
```

在调用方安装 [Ideogram 官方 Python 包](https://github.com/ideogram-oss/ideogram4.6)，用它读取 LoRA 目录中的系统提示词和采样配置，向 PE 服务请求改写。

```python
from PIL import Image
from ideogram4 import Qwen3VlLoraServerMagicPrompt

pe = Qwen3VlLoraServerMagicPrompt("http://127.0.0.1:8100/v1", "/path/to/Ideogram-4.6-dev/magic_prompt_lora", seed=42)
with Image.open("assets/inputs/imgs/img_0.jpg") as image:
    prompt = pe.expand("Add a red bucket hat between the cat's ears.", reference_images=[image])
```

把返回的 `prompt` 字符串直接传给 LightX2V 的 `--prompt` 或 HTTP 请求的 `prompt` 字段。
