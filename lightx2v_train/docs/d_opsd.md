# Train Z-Image-Turbo with D-OPSD

D-OPSD trains a text-only student LoRA on one GPU. The EMA teacher also sees the reference image. Each optimizer update accumulates four images, with four denoising steps per image.

## Prepare the model and data

From the outer `lightx2v_train` directory, edit [the training config](../configs/train/d_opsd/z_image_turbo.yaml).

- Set `model.pretrained_model_name_or_path` to a local Z-Image-Turbo Diffusers directory and `model.vlm_path` to Qwen3-VL-4B-Instruct. The environment needs Diffusers with `ZImagePipeline`, Transformers with Qwen3-VL support, and PEFT.
- Set `data.train.data_root` to the image root and `data.train.metadata_path` to the training JSONL. Paths in `local_path_list` are relative to the image root. The loader reads the first image and samples one of the eight required captions per epoch.
- Choose a fresh `training.output_dir`. Keep `batch_size: 1` and `num_workers: 0` for single-image batches and exact resume.

Example training record with the original image height and width in pixels

```json
{"local_path_list":["images/01.png"],"h*w":"832*1264","short_en":"A dog in [V] style.","detailed_en":"A brown dog sitting on grass under a tree in [V] style.","short_zh":"[V] 风格的小狗。","detailed_zh":"一只棕色小狗坐在树下的草地上，呈现 [V] 风格。","medium_zh":"一只坐在草地上的棕色小狗，呈现 [V] 风格。","medium_en":"A brown dog on grass in [V] style.","user_prompt_en":"Draw a dog in [V] style.","user_prompt_zh":"用 [V] 风格画一只小狗。"}
```

## Train and resume

Select one available GPU and run the launcher. Optionally pass a custom YAML path as the first argument.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_z_image_turbo_d_opsd.sh
```

The default run takes 1,000 optimizer steps and saves every 100 steps. Each `checkpoint-XXXXXXXXX/` contains the training state and an exported PEFT adapter in `student_lora/`. Load the adapter with `PeftModel.from_pretrained(base_transformer, adapter_dir)`.

To continue in the same output directory, set `resume.auto_resume: true` and rerun the command. To start from a specific checkpoint, set `resume.path` to its directory, leave auto-resume off and use a fresh output directory. Keep the weights and dataset unchanged. The step limit includes completed updates.

## Optional image validation

Validation is off by default. Set `inference.infer_every_iters: 100` and point `data.val.data_path` to a list of validation JSONL files. Each row needs a prompt, a reference image relative to the JSONL file, and positive dimensions divisible by 16.

```json
{"prompt":"A dog by the sea in [V] style.","target_image":"images/01.png","target_width":1248,"target_height":832}
```

Validation uses the same initial noise for base, student and teacher. See `validation/reference/{gt,base}` for the reference crops and base images, and `validation/iter-XXXXXXXXX/{student,teacher}` for each comparison starting at step 0.
