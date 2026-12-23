# YingMusic-SVC 端到端音频推理

[English](README.md)

## Apple Silicon 单设备推理

在仓库根目录激活带 MPS 版 PyTorch 的 arm64 LightX2V 环境，按下文准备权重。运行 CLI 样例 1，或启动 HTTP 服务，再用下文的客户端提交同一样例。

```bash
export PLATFORM=mps
export MODEL_PATH="/path/to/models/YingMusic-SVC"
export DATA_DIR="/path/to/lightx2v_examples/a2a/yingmusic"
bash scripts/yingmusic/run_yingmusic.sh 1
bash scripts/yingmusic/server/start_server.sh
```

在另一个终端激活相同环境，并使用相同的数据目录。

```bash
export DATA_DIR="/path/to/lightx2v_examples/a2a/yingmusic"
python scripts/yingmusic/server/post_a2a.py --data-dir "$DATA_DIR" --function-id 1 --output yingmusic.wav
```

环境默认已经配置好，脚本直接使用当前环境的 `python` / `torchrun`。3 个样例共用一个数据目录和一个 `run_yingmusic.sh`，第一个参数指定样例序号。

以下命令均在 LightX2V 仓库根目录执行。运行前，按实际位置设置启动脚本顶部的 `lightx2v_path` 和 `model_path`；样例数据默认读取仓库同级的 `lightx2v_examples/a2a/yingmusic`。

CLI、双卡及 HTTP 启动脚本在加载 `scripts/base/base.sh` 前，直接设置 `DTYPE=FP16` 和 `SENSITIVE_LAYER_DTYPE=FP32`，使用已验证的 YingMusic 混合精度组合。激活环境后直接执行下方命令即可。

```text
bash scripts/yingmusic/run_yingmusic.sh [样例序号 1、2、3]
```

- 样例序号默认 1，对应下表；编号只在示例脚本中选择输入，后端任务统一为 `yingmusic / a2a`。
- 输出默认 `save_results/yingmusic/function_<序号>.wav`，同目录保存参数与耗时记录；需要其他 `.wav` 或 `.flac` 路径时，修改脚本中的 `--save_result_path`。
- 部署配置默认 `configs/yingmusic/yingmusic.json`，3 个样例共用这一份配置；需要切换时修改脚本中的 `--config_json`。
- `lightx2v_path` 和 `model_path` 在脚本顶部直接填写，`data_dir` 默认由仓库路径推导。单卡脚本默认 GPU 0，双卡脚本默认 GPU 0、1；修改 `CUDA_VISIBLE_DEVICES` 或从外部设置该变量可换卡。

## 共享数据

将 [lightx2v_examples](https://github.com/ModelTC/lightx2v_examples) 放在 LightX2V 仓库同级目录。样例目录为 `../lightx2v_examples/a2a/yingmusic`，下列 3 个样例使用 2 份源主唱和 1 份参考音频。CLI 和 HTTP 客户端默认读取同一目录。

使用自定义样例时，修改 CLI 脚本顶部的 `data_dir`，或向 HTTP 客户端传入 `--data-dir`。

```text
../lightx2v_examples/a2a/yingmusic/
├── presets.json
├── source/
│   ├── lvzhou_lead_short.wav
│   └── lvzhou_lead.wav
└── reference/
    └── sun_yanzi.wav
```

共享目录保留音频和 `presets.json`。JSON 文件仅记录样例 ID、源主唱和参考音频路径，路径相对于共享目录解析；CLI 与 HTTP 客户端共用同一套编号输入。

音频各保存一份，不为每个样例复制参考音色。修改共享文件会影响所有引用它的样例；CLI 和 HTTP 都在运行时读取这些文件。生成结果保存在代码仓库的 `save_results/yingmusic`，不写入共享输入目录。

## 样例编号与输入区别

所有样例均输出 44.1 kHz 单声道主唱。参考音色统一使用 16 秒的 `sun_yanzi.wav`。

| 编号 | 样例 | 源主唱 | 参考音频 | 手动移调 |
|---:|---|---|---|---:|
| 1 | 短片段音色转换 | `lvzhou_lead_short.wav`，36–68 秒 | `sun_yanzi.wav` | 0 |
| 2 | 完整主唱转换 | `lvzhou_lead.wav` | `sun_yanzi.wav` | 0 |
| 3 | 短片段升高两个半音 | 与编号 1 相同 | `sun_yanzi.wav` | +2 |

推理默认参数来自 `configs/yingmusic` 中所选部署配置的 `request_defaults`：`seed=2026`、`diffusion_steps=100`、`cfg_rate=0.7`、`length_adjust=1.0`、`semitone_shift=0`、`auto_f0_adjust=false`。100 步对齐官方启动设置。编号 3 由 `server/sample_utils.py` 显式设置 `semitone_shift=2`，其他推理参数均使用部署配置的默认值。

参考音频须为 1–25 秒，超长参考需要先选定片段。需要官方的自动八度调整时，将 `auto_f0_adjust` 设为 true，并保持 `semitone_shift=0`；手动移调与自动调整不能同时开启。

本接入使用 YingMusic-SVC full 权重，完整链路包含内容与音高提取、参考音色编码、DiT 音色转换和 BigVGAN 解码。输入应为已分离的主唱；分轨、伴唱保留、伴奏混合和 MP3 导出由应用侧完成。

## 3 条可直接执行的命令

完成上述环境设置后，每条命令均可独立运行。输入统一来自上述共享目录。命令只传样例序号，配置和输出路径直接写在脚本内，不通过第二、第三个位置参数覆盖。

### 1. 短片段音色转换

```bash
bash scripts/yingmusic/run_yingmusic.sh 1
```

输出：`save_results/yingmusic/function_1.wav`

### 2. 完整主唱转换

```bash
bash scripts/yingmusic/run_yingmusic.sh 2
```

输出：`save_results/yingmusic/function_2.wav`

### 3. 短片段升高两个半音

```bash
bash scripts/yingmusic/run_yingmusic.sh 3
```

输出：`save_results/yingmusic/function_3.wav`

## 在 CUDA 上使用 LightMusic LoRA

使用 [LightMusic](https://github.com/ModelTC/LightMusic) 导出的 `adapter.pt` 和训练时使用的同一份 `YingMusic-SVC-full.pt`。把适配器放到模型目录，或修改 [yingmusic_lora.json](../../configs/yingmusic/yingmusic_lora.json) 中的 `path`。相对路径以 `--model_path` 为基准。`lora_configs` 放在部署 JSON 的顶层。

```json
{
  "lora_configs": [{"path": "adapter.pt", "strength": 1.0}]
}
```

启动时，LightX2V 会校验基座权重的 SHA-256，并在 CPU 上合并一个 `yingmusic-lora-v1` 适配器。`strength` 默认为 `1.0`，应用完整的权重增量。设为 `0.5` 时应用一半增量，设为 `0.0` 时保留基座权重。无需适配器文件的零样本推理使用 `yingmusic.json`。

修改以下路径，提供已分离的主唱干声和目标音色的 1–25 秒参考音频。启用 LoRA 后仍需提供参考音频。

```bash
lightx2v_path=/path/to/LightX2V
model_path=/path/to/models/YingMusic-SVC
cd "$lightx2v_path"
export PLATFORM=cuda DTYPE=FP16 SENSITIVE_LAYER_DTYPE=FP32
python -m lightx2v.infer --model_cls yingmusic --task a2a \
  --model_path "$model_path" --config_json "$lightx2v_path/configs/yingmusic/yingmusic_lora.json" \
  --source_audio /path/to/lead.wav --reference_audio /path/to/reference.wav \
  --save_result_path save_results/yingmusic/lora.wav
```

输出 WAV 同目录下的同名 JSON 会记录 `lora.step`、`lora.rank`、`lora.alpha`、`lora.strength` 和 `lora.base_sha256`。`lora.step` 表示导出权重时的训练步数，`diffusion_steps` 控制推理时的扩散步数。

如需使用相同适配器提供 HTTP 服务，在同一终端执行以下命令，再从另一终端运行 [HTTP 客户端](#http-服务)。所有请求共用启动时配置的适配器和强度，修改任一设置后需重启服务。

```bash
MODEL_PATH="$model_path" bash scripts/yingmusic/server/start_server.sh \
  "$lightx2v_path/configs/yingmusic/yingmusic_lora.json"
```

使用 TP2、CPU 卸载或编译预热时，将相同的 `lora_configs` 添加到对应的部署 JSON。MPS 使用 LightMusic 已合并的 `model.pt`，将 `dit_original_ckpt` 设为该文件的路径，并省略 `lora_configs`。

## 部署方式：与样例选择相互独立

上述 3 个样例都可以继续通过序号切换。普通推理使用 `run_yingmusic.sh`；`run_yingmusic_tp2.sh` 是双卡部署示例。

| 配置 | 用途 |
|---|---|
| `yingmusic.json` | 默认单卡 eager，关闭预热 |
| `yingmusic_lora.json` | 在 CUDA 上[启动时合并一个 LightMusic 适配器](#在-cuda-上使用-lightmusic-lora) |
| `yingmusic_offload.json` | DiT block 权重放 CPU，两类 block 各使用两个 GPU 复用缓冲区；前端、长度对齐模块、投影和声码器留在 GPU |
| `yingmusic_tp2.json` | DiT 两卡张量并行，每卡六个注意力头；rank 0 提取音频条件、广播初始噪声并解码 |
| `yingmusic_compile_warmup.json` | 编译 DiT block，并开启框架启动预热 |

单卡默认使用 `yingmusic.json`。CPU offload 或编译模式直接修改 `run_yingmusic.sh` 中的 `--config_json`：

```text
CPU offload: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic_offload.json
编译与预热: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic_compile_warmup.json
恢复默认: --config_json ${lightx2v_path}/configs/yingmusic/yingmusic.json
```

修改后仍按样例序号运行，例如：

```bash
bash scripts/yingmusic/run_yingmusic.sh 1
```

双卡脚本已填写 `yingmusic_tp2.json`（默认 GPU 0、1）：

```bash
bash scripts/yingmusic/run_yingmusic_tp2.sh 1
```

双卡输出为 `save_results/yingmusic/function_<序号>_tp2.wav`。需要分别保留其他部署方式的结果时，修改对应脚本中的 `--save_result_path`。

`use_compile` 和 `warmup` 是部署 JSON 中相互独立的开关，均默认 false。开启预热时须通过 `warmup_requests` 指定代表性输入；相对路径以配置文件所在目录为基准。示例配置使用编号 1 的源主唱和参考音频，覆盖 CFG 开关及完整块、尾块。CLI 与服务端统一由 runner 执行一次启动预热，隔离 RNG 并清理请求状态；其他输入长度仍可能触发首次编译。

脚本共用 `scripts/base/base.sh`，继承终端中的精度设置，注意力使用 PyTorch SDPA；编译配置保留 `emulate_precision_casts=true`。双卡通过当前 Python 调用 torchrun 模块 `python -m torch.distributed.run`，无需单独的 `torchrun` 命令入口。

## HTTP 服务

单卡启动（第一个可选参数为部署配置，第二个为端口，默认 8020）：

```bash
bash scripts/yingmusic/server/start_server.sh
```

双卡启动时改用下方脚本，参数顺序同样为部署配置、端口：

```bash
bash scripts/yingmusic/server/start_server_tp2.sh
```

另开终端，按编号提交请求并下载最终音频；修改 `--function-id` 即可切换上表的 3 个样例：

```bash
python scripts/yingmusic/server/post_a2a.py \
  --function-id 1 \
  --url http://127.0.0.1:8020 \
  --output save_results/yingmusic/1_lvzhou_http.wav
```

服务端使用 `python -m lightx2v.server`（双卡通过 torchrun 模块启动），默认指标端口为服务端口加 1。客户端使用相同的共享数据和编号组装请求，提交 `/v1/tasks/`，轮询后下载 `audio` 结果。音频路径须在服务端可读。客户端等待超时不会取消服务端任务，可用打印的 task_id 继续查询。

## 模型权重

核心模型使用官方 [GiantAILab/YingMusic-SVC](https://huggingface.co/GiantAILab/YingMusic-SVC) 的 `YingMusic-SVC-full.pt`。将核心权重和辅助模型放到以下目录，也可以复用已有文件的本地链接：

```text
models/
└── YingMusic-SVC/
    ├── YingMusic-SVC-full.pt
    ├── YingMusic-SVC.yml
    ├── rmvpe.pt
    ├── campplus_cn_common.bin
    ├── whisper/
    │   ├── config.json
    │   ├── generation_config.json
    │   ├── model.safetensors
    │   ├── preprocessor_config.json
    │   ├── tokenizer.json
    │   ├── tokenizer_config.json
    │   ├── special_tokens_map.json
    │   ├── added_tokens.json
    │   ├── normalizer.json
    │   ├── merges.txt
    │   └── vocab.json
    └── vocoder/
        ├── config.json
        └── bigvgan_generator.pt
```

将 `configs/yingmusic/YingMusic-SVC.yml` 复制到模型目录。辅助模型分别为 [Whisper-small](https://huggingface.co/openai/whisper-small)、[RMVPE](https://huggingface.co/lj1995/VoiceConversionWebUI)、[CAMPPlus](https://huggingface.co/funasr/campplus) 和 [44.1 kHz BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x)。`whisper/` 保存完整的模型与特征提取配置。推理使用本地文件，不在请求时下载权重。

将启动脚本中的 `model_path` 设置为上述目录的绝对路径。
