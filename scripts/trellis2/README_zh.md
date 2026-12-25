# TRELLIS.2 图像生成三维模型

[English](README.md) | [简体中文](README_zh.md)

根据单张 RGB/RGBA 图片生成网格及 PBR 材质体素，支持通过命令行或 HTTP 服务启动，保存网格几何、材质体素或带纹理的三维模型。

支持 `512`、`1024`、`1024_cascade`、`1536_cascade` 四种流程。以下命令均在 LightX2V 仓库根目录执行。

## 环境与权重

先按设备完成 [LightX2V 环境安装](../../docs/ZH_CN/source/getting_started/quickstart.md)，再执行 `pip install -e .`。使用与平台 SDK 匹配的 PyTorch/torchvision：NVIDIA 使用 CUDA，MLU 使用 Neuware/torch_mlu，MetaX 使用 MACA，Ascend 使用 CANN/torch_npu。

所有平台都需要 TRELLIS.2 的 Python 模块。首次使用时下载源码，在每个启动推理或 HTTP 服务的终端中设置 `PYTHONPATH`。

```bash
git clone https://github.com/microsoft/TRELLIS.2.git ../TRELLIS.2
git -C ../TRELLIS.2 checkout --detach 75fbf0183001ed9876c8dbb35de6b68552ee08bd
export TRELLIS2_ROOT="$(cd ../TRELLIS.2 && pwd)"
export PYTHONPATH="${TRELLIS2_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
```

NVIDIA 推理需要 FlashAttention 2、FlexGEMM 和 CuMesh；带纹理的 GLB 导出还需要 O-Voxel、nvdiffrast。在同一 Python 环境中，使用与 PyTorch 匹配的 CUDA 编译器安装以下扩展：

```bash
pip install ninja
git -C "$TRELLIS2_ROOT" submodule update --init --recursive
(cd "$TRELLIS2_ROOT" && bash setup.sh --flash-attn --flexgemm --cumesh --o-voxel --nvdiffrast)
```

MLU 补洞需要编译 [lightx2v_kernel/cambricon_mlu](../../lightx2v_kernel/cambricon_mlu/README.md)。带纹理 GLB 烘焙需要 CUDA 导出扩展；各平台均可保存包含完整几何与材质体素的 NPZ，或仅包含几何的 PLY。

一次性下载发布的模型组件，运行时只读取本地文件，不自动下载：

```bash
hf download microsoft/TRELLIS.2-4B --local-dir weights/trellis2 \
  --include pipeline.json 'ckpts/ss_flow_img_dit_1_3B_64_bf16.*' \
    'ckpts/slat_flow_img2shape_dit_1_3B_*_bf16.*' \
    'ckpts/slat_flow_imgshape2tex_dit_1_3B_*_bf16.*' \
    'ckpts/shape_dec_next_dc_f16c32_fp16.*' 'ckpts/tex_dec_next_dc_f16c32_fp16.*'
hf download microsoft/TRELLIS-image-large --local-dir weights/trellis2/base \
  --include 'ckpts/ss_dec_conv3d_16l8_fp16.*'
hf download camenduru/dinov3-vitl16-pretrain-lvd1689m --local-dir weights/trellis2/dinov3
hf download ZhengPeng7/BiRefNet --local-dir weights/trellis2/rembg
```

上面的 DINOv3 来源是社区副本。请遵循各组件模型许可；BiRefNet 的 Python 文件需要与权重放在一起，Transformers 加载器会使用这些模型代码。

权重根目录包含 `pipeline.json`、`ckpts/`、`base/ckpts/`、`dinov3/`、`rembg/`。每个 checkpoint 前缀都需要 JSON 和 safetensors 文件。`pipeline.json` 定义模型组件路径、默认采样参数及 latent 归一化参数；checkpoint JSON 文件描述各组件的模型结构。

若组件分开存储，可在命令行或服务启动时传入 `--base_model_path`、`--dino_model_path`、`--rembg_model_path`。这些模型资源路径不属于请求参数。

## 启动推理

```bash
export MODEL_PATH="$PWD/weights/trellis2"
export INPUT_PATH="/path/to/object.png"
export SAVE_RESULT_PATH="$PWD/save_results/trellis2/result.glb"
CUDA_VISIBLE_DEVICES=0 bash scripts/trellis2/run_trellis2.sh --pipeline_type 512
```

用相同参数选择 `1024`、`1024_cascade`、`1536_cascade`。省略时读取 `pipeline.json` 中的默认模式，通常为 `1024_cascade`。级联流程先生成 512 形状，再预测细分坐标并重新采样高分辨率形状和纹理。`1536_cascade` 通过 `--max_num_tokens` 设置稀疏坐标数量目标，以 128 为步长降低最终分辨率，直到坐标数低于目标或分辨率降至 1024；降至 1024 后坐标数仍可能超过目标。实际分辨率写入 NPZ。

| 平台 | 启动脚本 | 设备可见性变量 |
| --- | --- | --- |
| NVIDIA | `scripts/trellis2/run_trellis2.sh` | `CUDA_VISIBLE_DEVICES` |
| MLU | `scripts/platforms/mlu/run_trellis2.sh` | `MLU_VISIBLE_DEVICES` |
| MetaX | `scripts/platforms/metax/run_trellis2.sh` | `MACA_VISIBLE_DEVICES` |
| Ascend | `scripts/platforms/ascend_npu/run_trellis2.sh` | `ASCEND_RT_VISIBLE_DEVICES` |

NVIDIA 默认保存带纹理的 GLB，其他平台默认保存 NPZ。用环境变量 `SEED` 设置随机种子，默认 42。设备需要支持 BF16；解码器按发布权重使用相应精度。

可用的其他请求参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--max_num_tokens` | `49152` | 用于降低 `1536_cascade` 分辨率的稀疏坐标数量目标；分辨率最低降至 1024 |
| `--preprocess_image` / `--no-preprocess_image` | 开启 | 背景移除和前景裁剪 |
| `--sparse_structure_sampler_params` | `{}` | 稀疏结构采样参数覆盖值 |
| `--shape_slat_sampler_params` | `{}` | 形状采样参数覆盖值；级联两轮均生效 |
| `--tex_slat_sampler_params` | `{}` | 纹理采样参数覆盖值 |
| `--decimation_target` | `1000000` | GLB 简化目标面数 |
| `--texture_size` | `2048` | GLB 纹理图尺寸 |
| `--remesh` / `--no-remesh` | 关闭 | 纹理烘焙前重新构建网格拓扑 |

采样覆盖值使用 JSON，例如 `--shape_slat_sampler_params '{"steps":12,"guidance_strength":7.5}'`；省略的字段仍使用 `pipeline.json`。关闭预处理时应提供已适当裁剪的输入。图像特征编码器将输入转为 RGB，不使用 alpha 通道。`decimation_target`、`texture_size`、`remesh` 仅影响 GLB 导出。

## 512 模式推理加速

Ascend、MLU 和沐曦在 `pipeline_type="512"` 下默认启用请求内加速。满足条件的 BF16 SDPA 采样器在各自的采样阶段分别缓存正负条件的 K/V，形状和纹理解码器在坐标一致时复用稀疏邻域。在命令行推理或启动 HTTP 服务时传入 `--no-trellis2_optimize` 可关闭这两项优化。

Ascend 无需额外编译。MLU590 和沐曦 C500 可从仓库根目录运行对应平台的命令，编译可选内核。缺少对应动态库时使用 PyTorch 实现。MLU 网格补洞仍需安装上文所列扩展。

- MLU590 邻域查找需要将 Neuware 的 `cncc` 加入 PATH，运行 `bash lightx2v_kernel/cambricon_mlu/trellis2/build.sh`。
- 沐曦 C500 注意力预处理使用 `MACA_PATH`（默认 `/opt/maca`），运行 `bash lightx2v_kernel/metax_cuda/trellis2/build.sh`。

## 输出结果

- `.glb`：使用 O-Voxel 完成网格清理、简化、UV 展开和 PBR 纹理烘焙，需要 NVIDIA 导出扩展。
- `.npz`：保留完整、未筛选的几何与 PBR 属性体素，以及坐标元数据。
- `.ply`：保存网格几何，不烘焙纹理。

即使生成种子相同，网格简化和纹理烘焙仍可能产生不同的 GLB 网格或文件。需要保留简化和烘焙前的完整几何与材质体素时，使用 NPZ。

NPZ 字段与内存返回的 CPU 张量：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `vertices` | `[V,3]` | 完成补洞后的网格顶点 |
| `faces` | `[F,3]` | 三角面索引 |
| `texture_coords` | `[N,4]` | 稀疏体素坐标，首列为 batch 编号 |
| `texture_attrs` | `[N,6]` | 依次为 RGB、metallic、roughness、alpha |
| `resolution` | 标量 | 实际生成分辨率 |
| `voxel_size` | 标量 | 世界坐标下的体素边长 |
| `origin` | `[3]` | 体素原点，`[-0.5,-0.5,-0.5]` |
| `voxel_shape` | `[5]` | batch、属性通道及三个空间维度 |
| `pbr_layout` | `[4,2]` | RGB、metallic、roughness、alpha 的左闭右开通道区间 |

## HTTP 服务

启动 HTTP 服务：

```bash
MODEL_PATH="$PWD/weights/trellis2" CUDA_VISIBLE_DEVICES=0 \
  bash scripts/trellis2/server/start_server.sh
```

在另一终端提交服务器可访问的图片：

```bash
python scripts/trellis2/server/post_reconstruction.py \
  --url http://localhost:8000 --image_path /path/on/server/object.png \
  --pipeline_type 1024_cascade --save_result_path trellis2/result.glb --seed 42
```

`POST /v1/tasks/` 提交任务，`GET /v1/tasks/{task_id}/status` 查询状态，`GET /v1/tasks/{task_id}/result` 下载 NPZ、PLY 或 GLB。相对输出路径由服务管理。启动脚本可用 `HOST`、`PORT` 设置监听地址；其他设备按上表设置 `PLATFORM` 和可见性变量。
