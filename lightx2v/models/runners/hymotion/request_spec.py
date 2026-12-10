from lightx2v.models.runners.request_args import COMMON
from lightx2v.utils.request_spec import Argument, RequestSpec

SPECS = {
    "hymotion": RequestSpec(
        {
            "t2m": dict(
                COMMON,
                prompt=Argument(type=str | list[str], input_info_default="", help="Motion description, or one description per explicit seed."),
                num_frames=Argument(type=int, input_info_default=120, ge=1, lt=5000, help="Requested frames; native output is clamped to 20..360."),
                duration=Argument(type=float, gt=0, help="Duration in seconds; overrides num_frames."),
                seeds=Argument(type=list[int], help="Explicit seeds, one output per seed."),
                num_seeds=Argument(type=int, ge=1, help="Random seeds per text; defaults to one for a prompt, four for batch files."),
                output_dir=Argument(server=False, help="Directory for native NPZ, metadata and optional FBX outputs."),
                output_filename=Argument(server=False, help="Output basename; samples receive _000, _001, ... suffixes."),
                output_format=Argument(input_info_default="fbx", choices=["fbx", "dict"], help="Native export format; dict retains NPZ, metadata and returned HTML."),
                input_text_dir=Argument(help="A user TXT/JSON file or a directory of those files."),
                disable_rewrite=Argument(type=bool, help="Disable optional prompt rewriting; defaults to true for direct prompts, false for input files."),
                disable_duration_est=Argument(type=bool, help="Disable duration estimation; defaults to true for direct prompts, false for input files."),
                prompt_engineering_host=Argument(server=False, help="Optional OpenAI-compatible prompt rewriter base URL."),
                prompt_engineering_model_path=Argument(server=False, help="Optional local Text2MotionPrompter weights."),
                use_special_game_feat=Argument(type=bool, input_info_default=False, help="Use the original checkpoint's special-game conditioning."),
            )
        }
    )
}
