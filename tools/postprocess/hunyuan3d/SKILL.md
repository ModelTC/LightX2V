---
name: hunyuan3d-paint
description: Run Hunyuan3D-2.1 Paint on an existing mesh and reference image, select the platform source and local weights, and verify GLB or OBJ materials.
---

# Texture a mesh with Hunyuan3D-2.1

## Choose a platform

Build `custom_rasterizer` and `mesh_inpaint_processor` from the matching source tree in the Paint environment. For image-to-mesh generation, the launchers run LightX2V Shape first and pass its mesh and the same image to [Paint](paint.py).

| Platform | Source and setup | Shape and Paint |
| --- | --- | --- |
| CUDA | [Tencent](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1#install-requirements) | [Launcher](../../../scripts/hunyuan3d/run_hunyuan3d.sh) |
| Ascend | [ascend](https://github.com/ModelTC/Hunyuan3D-2.1-platform/tree/ascend) | [Launcher](../../../scripts/platforms/ascend_npu/run_hunyuan3d_e2e.sh) |
| MetaX | [metax](https://github.com/ModelTC/Hunyuan3D-2.1-platform/tree/metax) | [Launcher](../../../scripts/platforms/metax/run_hunyuan3d_e2e.sh) |
| MLU | [mlu](https://github.com/ModelTC/Hunyuan3D-2.1-platform/tree/mlu) | [Launcher](../../../scripts/platforms/mlu/run_hunyuan3d_mlu.sh) |

Use the launcher's device settings and a separate `HF_MODULES_CACHE` per platform. On CUDA, select the GPU with `CUDA_VISIBLE_DEVICES` because some kernels use logical device 0. Diffusers executes Python from the source and the [weight snapshot](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/main/hunyuan3d-paintpbr-v2-1). Use trusted copies of both.

## Paint an existing mesh

Run from the LightX2V root. The source tree contains `hy3dpaint/` and the local model directory contains `hunyuan3d-paintpbr-v2-1/`. Place `RealESRGAN_x4plus.pth` in `hy3dpaint/ckpt/` or pass its path with `--realesrgan_ckpt_path`. For offline use, point `--dino_ckpt_path` at a local copy of `facebook/dinov2-giant`.

```bash
python tools/postprocess/hunyuan3d/paint.py \
  --hy_repo /path/to/Hunyuan3D-2.1 --model_path /path/to/models/Hunyuan3D-2.1 \
  --mesh_path inputs/shape.glb --image_path inputs/reference.png \
  --output out/textured.glb
```

Use a fresh output name, including on launcher reruns. Paint keeps the OBJ, MTL and texture maps together. Request `.obj` to skip GLB conversion, which requires `bpy` on the official CUDA path. Use `--no_remesh` to skip simplification.

Reopen the result and check the faces, UV coordinates and material textures. For OBJ, resolve the MTL and its image paths relative to the exported files.

## Batch and quality adjustments

- Load the pipeline once with `load_pipeline` and call `paint_mesh` for each mesh and image pair.
- For higher resolution or more views, adjust `Hunyuan3DPaintConfig` in a task-specific script. The view count is a cap. Selection stops when extra views add too little coverage.
- Check exported texture dimensions. The official renderer halves each dimension on save, so a 4096 texture produces 2048 × 2048 maps.
