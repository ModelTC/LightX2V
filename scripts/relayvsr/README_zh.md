# RelayVSR 视频超分

[English](README.md) | [简体中文](README_zh.md)

## 模型下载

[RelayVSR 官方 GitHub 仓库](https://github.com/kopperx/RelayVSR)

- 原版 4× 模型：[kopper/RelayVSR](https://huggingface.co/kopper/RelayVSR)
- LightX2V 训练的原生 2× 模型：[lightx2v/RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)

根据所选模型版本，将下表中对应的两个权重文件下载到同一模型目录。

## 模型入口

| `model_cls` | 权重 | 默认 `sr_ratio` | 输出规则 |
| --- | --- | --- | --- |
| `relayvsr_x4` | RelayVSR HF `wan.safetensors`、`flash.safetensors` | `2.0` | 计算 4×，接受 `[1, 4]` 范围内任意浮点数 `sr_ratio` |
| `relayvsr_x2` | LightX2V HF `wan_x2.safetensors`、`flash_x2.safetensors` | `2.0` | 计算 2×，接受 `[1, 2]` 范围内任意浮点数 `sr_ratio` |

两个入口会校验权重格式、倍率及关键结构，混用 2×/4× 权重会直接报错。
两个入口均不接受 `size`；输出尺寸由输入尺寸和 `sr_ratio` 决定。
低于原生倍率时，模型先完成原生推理，再沿用带抗锯齿的 bicubic 缩放。宽高分别向下取整到整数像素，视频为兼容 YUV420 编码，进一步向下对齐到偶数（最小 2 像素）。

4× 与 2× 的配置分别带 `_x4`、`_x2` 后缀，须与 `model_cls` 对应。

## 4× 用法

修改脚本中的路径后，在仓库根目录运行：

```bash
bash scripts/relayvsr/run_relayvsr_x4_sr.sh
```

x4 模型也支持 2 倍超分：将脚本中的 `--sr_ratio 4` 改为 `--sr_ratio 2` 即可。模型内部先计算 4×，再将结果缩小到 2×。

### 单卡卸载（RTX 4090 系列）

在 [run_relayvsr_x4_offload.sh](run_relayvsr_x4_offload.sh) 中填写仓库路径 `lightx2v_path`、权重目录 `model_path` 和输入视频路径 `video_path`，按需调整 `CUDA_VISIBLE_DEVICES`。然后在仓库根目录运行以下命令。

```bash
bash scripts/relayvsr/run_relayvsr_x4_offload.sh
```

脚本使用 [configs/relayvsr/4090/relayvsr_x4_offload.json](../../configs/relayvsr/4090/relayvsr_x4_offload.json)。

## 2× 用法

修改脚本中的路径后，在仓库根目录运行：

```bash
bash scripts/relayvsr/run_relayvsr_x2_sr.sh
```

## 执行模式

| 配置 | 行为 |
| --- | --- |
| `relayvsr_x4.json`、`relayvsr_x2.json` | 权重常驻显存 |
| `4090/relayvsr_x4_offload.json`、`4090/relayvsr_x2_offload.json` | 单卡按 block 卸载 Wan 权重，异步双缓冲卸载全部 Wan 自注意力 KV |
| `relayvsr_x4_sp.json`、`relayvsr_x2_sp.json` | 双卡序列并行 |

在脚本中通过 `--config_json` 选择与 `model_cls` 对应的配置。

所有配置默认开启编译和预热；需要关闭时，在所选配置中将 `use_compile` 和 `warmup` 都设为 `false`。

设置 `PROFILING_DEBUG_LEVEL=1` 或 `2` 时，RelayVSR 记录完整 `run_pipeline` 的耗时，不含模型加载和启动预热。

## 服务启动与请求

修改仓库和模型路径后，启动单卡服务：

```bash
lightx2v_path=/path/to/LightX2V
model_path=/models/RelayVSR

export CUDA_VISIBLE_DEVICES=0
source "${lightx2v_path}/scripts/base/base.sh"

python -m lightx2v.server \
  --model_cls relayvsr_x4 --task sr \
  --model_path "${model_path}" \
  --config_json "${lightx2v_path}/configs/relayvsr/relayvsr_x4.json" \
  --host 0.0.0.0 --port 8000
```

示例通过启动配置开启编译和预热。等待模型加载、预热完成后，在另一终端检查服务状态并提交 x4 请求。输入和输出路径都应填写服务端可访问的绝对路径：

```bash
curl -fsS http://127.0.0.1:8000/v1/service/status

curl -fsS -X POST http://127.0.0.1:8000/v1/tasks/video/ \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "/videos/input.mp4",
    "sr_ratio": 4,
    "save_result_path": "/videos/output_x4.mp4",
    "seed": 42
  }'
```

常驻服务可连续提交请求，复用已加载的模型；每个请求分别设置输入路径、输出路径和 `seed`。将 `sr_ratio` 改为 `2` 即可输出 x2。
