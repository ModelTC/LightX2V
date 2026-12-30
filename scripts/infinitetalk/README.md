# InfiniteTalk

Set the repository and model paths in the script and the DiT, adapter and audio encoder paths in its JSON. Run the script from the repository root.

| Mode | GPUs | Config | Script |
| --- | --- | --- | --- |
| Single speaker | 1 | [H100](../../configs/infinitetalk/h100/infinitetalk_single_distilled.json) | [Image input](run_infinitetalk_single.sh) or [video input](run_infinitetalk_single_video.sh) |
| Multiple speakers | 1 | [H100](../../configs/infinitetalk/h100/infinitetalk_multi_distilled.json) | [Multi-speaker input](run_infinitetalk_multi.sh) |
| Single speaker | 8 | [H100 SP8](../../configs/infinitetalk/h100/infinitetalk_single_distilled_sp8.json) | [Distributed inference](run_infinitetalk_single_dist.sh) |
| SekoTalk V3 | 8 | [RTX 4090D](../../configs/infinitetalk/4090/infinitetalk_single_4090d.json) | Set `--config_json` in the [SP8 script](run_infinitetalk_single_dist.sh) to this file. |

The RTX 4090D config requires a runtime with `fp8-sgl` support. Set separate single-speaker and multi-speaker adapter paths and a writable reuse cache directory.

For the single-GPU multi-speaker service, start [the server](server/start_server.sh), then run [the client](server/post_s2v.py) with input paths visible to the server.
