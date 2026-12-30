# Train Z-Image-Turbo with D-OPSD

D-OPSD trains a text-only student LoRA on one GPU. The EMA teacher also sees the reference image. Each optimizer update accumulates four images, with four denoising steps per image.

## Prepare the model and data

From the outer `lightx2v_train` directory, edit [the training config](../configs/train/d_opsd/z_image_turbo.yaml).

- Set `model.pretrained_model_name_or_path` to a local Z-Image-Turbo Diffusers directory and `model.vlm_path` to Qwen3-VL-4B-Instruct. The environment needs Diffusers with `ZImagePipeline`, Transformers with Qwen3-VL support, and PEFT.
- For custom data, set `data.train.data_root` to the image root and `data.train.metadata_path` to the training JSONL. Paths in `local_path_list` are relative to the image root. The loader reads the first image and samples one of the eight required captions per epoch.
- Choose a fresh `training.output_dir`. Keep `batch_size: 1` and `num_workers: 0` for single-image batches and exact resume.

For the Millennium example, download [LightX2V_train_data_examples](https://github.com/ModelTC/LightX2V_train_data_examples) and set `data.train.data_root` to the local `dataset_d_opsd/` directory. The preset finds `train.jsonl` and `val.jsonl` there automatically. Each of the four images has four English and four Chinese captions.

Example training record with shortened captions and the original height and width in pixels

```json
{"local_path_list":["images/02.png"],"h*w":"832*1264","short_en":"A puppy in [V] style.","short_zh":"[V] 风格的幼犬。","medium_en":"A husky puppy lying on a red rug in [V] style.","medium_zh":"一只趴在红色地毯上的哈士奇幼犬，呈现 [V] 风格。","detailed_en":"A husky puppy lying on a red rug beside a purple ball of yarn, with wooden cabinets behind it, in [V] style.","detailed_zh":"一只哈士奇幼犬趴在红色地毯上，身旁有紫色毛线球，背景是木柜，呈现 [V] 风格。","user_prompt_en":"Draw a puppy lying on a rug in [V] style.","user_prompt_zh":"用 [V] 风格画一只趴在地毯上的幼犬。"}
```

## Train and resume

Select one available GPU and run the launcher. Optionally pass a custom YAML path as the first argument.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_z_image_turbo_d_opsd.sh
```

The preset runs 1,000 optimizer steps and saves `training_state.pt` every 100 steps. With `training.d_opsd.export_student: true`, each checkpoint also contains `student_lora/pytorch_lora_weights.safetensors`. Use this file directly for [Z-Image inference](../../scripts/z_image/README.md#lora) in either `merge` or `separate` mode.

To continue in the same output directory, set `resume.auto_resume: true` and rerun the command. To start from a specific checkpoint, set `resume.path` to its directory, leave auto-resume off and use a fresh output directory. Keep the weights and dataset unchanged. The step limit includes completed updates.

## Optional image validation

Validation is off by default. Set `inference.infer_every_iters: 100` to enable it. The Millennium example reuses the four training images as style references for four matched and four out-of-domain prompts. Use these comparisons to inspect style and prompt adherence.

For custom validation, set `data.val.data_path` to a list of JSONL files. Each row needs a prompt, a reference image relative to the JSONL file, and positive dimensions divisible by 16.

```json
{"prompt":"A puppy lying on a rug, presented in [V] style","target_image":"images/02.png","target_width":1248,"target_height":832}
```

Validation uses the same initial noise for base, student and teacher. See `validation/reference/{gt,base}` for the reference crops and base images, and `validation/iter-XXXXXXXXX/{student,teacher}` for each comparison starting at step 0.
