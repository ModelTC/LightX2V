# SekoTalk

Choose the entry point that matches the checkpoint. Set `lightx2v_path` in the script and launch it from the repository root.

| Task | Single GPU | Multi-GPU | Online |
| --- | --- | --- | --- |
| S2V | [Default](run_seko_talk_01_base.sh) | [SP8](run_seko_talk_03_dist.sh) | [8 × 4090D](../../configs/seko_talk/online/seko_talk_4090d.json) |
| V2.7 RS2V | [Default](shot/run_rs2v.sh) | [SP2](shot/run_rs2v_dist.sh) | [4 × 4090D](../../configs/seko_talk/online/seko_talk_v2_7_4090d.json) |

Set `model_path` in the S2V script or in the [RS2V clip config](../../configs/seko_talk/shot/rs2v/rs2v.json). For the online S2V preset, select the online JSON in the SP8 script.

For online V2.7, set `model_path` in the [FP8 clip config](../../configs/seko_talk/online/rs2v_4090d.json). Point the RS2V script's `--config_json` at the online **main** JSON. Set `CUDA_VISIBLE_DEVICES=0,1,2,3` and `--nproc-per-node 4`. The CLI accepts `--video_duration 300` for the deployment duration limit.
