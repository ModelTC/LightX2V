# SekoTalk

Choose the entry point that matches the checkpoint. Set `lightx2v_path` in the script and launch it from the repository root.

| Task | Single GPU | Multi-GPU | RTX 4090D config |
| --- | --- | --- | --- |
| S2V | [Default](run_seko_talk_01_base.sh) | [SP8](run_seko_talk_03_dist.sh) | [8 GPUs](../../configs/seko_talk/4090/seko_talk_4090d.json) |
| V2.7 RS2V | [Default](shot/run_rs2v.sh) | [SP2](shot/run_rs2v_dist.sh) | [4 GPUs](../../configs/seko_talk/4090/seko_talk_v2_7_4090d.json) |

Set `model_path` in the S2V script or in the [RS2V clip config](../../configs/seko_talk/shot/rs2v/rs2v.json). For S2V on eight RTX 4090D GPUs, set `--config_json` in the SP8 script to `configs/seko_talk/4090/seko_talk_4090d.json`.

For V2.7 RS2V on four RTX 4090D GPUs, set `model_path` in the [FP8 clip config](../../configs/seko_talk/4090/rs2v_4090d.json). In the [distributed script](shot/run_rs2v_dist.sh), set `--config_json` to the main file `configs/seko_talk/4090/seko_talk_v2_7_4090d.json`. Set `CUDA_VISIBLE_DEVICES=0,1,2,3` and `--nproc-per-node 4`. Pass `--video_duration 300` to limit the output to 300 seconds.
