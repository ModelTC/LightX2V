from lightx2v.models.runners.request_args import COMMON, Argument, RequestSpec

STARTUP_ARGUMENTS = {
    "base_model_path": Argument(help="Local TRELLIS-image-large weights, default MODEL_PATH/base."),
    "dino_model_path": Argument(help="Local DINOv3 weights, default MODEL_PATH/dinov3."),
    "rembg_model_path": Argument(help="Local BiRefNet weights, default MODEL_PATH/rembg."),
    "trellis2_optimize": Argument(type=bool, help="Enable 512-mode sampler and decoder optimizations on supported platforms (default: enabled)."),
}

SPECS = {
    "trellis2": RequestSpec(
        {
            "i23d": dict(
                COMMON,
                image_path=Argument(input_info_default="", help="Server-local RGB or RGBA image."),
                pipeline_type=Argument(choices=["512", "1024", "1024_cascade", "1536_cascade"], help="Generation mode; defaults to the local pipeline.json."),
                max_num_tokens=Argument(type=int, input_info_default=49152, gt=0, help="Cascade token budget; resolution falls back in 128-pixel increments, down to 1024."),
                preprocess_image=Argument(type=bool, input_info_default=True, help="Remove background and crop the foreground before encoding."),
                sparse_structure_sampler_params=Argument(type=dict, input_info_default={}, help="Overrides for the sparse-structure sampler parameters from pipeline.json."),
                shape_slat_sampler_params=Argument(type=dict, input_info_default={}, help="Overrides for both shape sampling passes, including cascades."),
                tex_slat_sampler_params=Argument(type=dict, input_info_default={}, help="Overrides for the texture sampler parameters from pipeline.json."),
                decimation_target=Argument(type=int, input_info_default=1000000, gt=0, help="Target triangle count for textured GLB export."),
                texture_size=Argument(type=int, input_info_default=2048, gt=0, help="Texture atlas size for GLB export."),
                remesh=Argument(type=bool, input_info_default=False, help="Remesh before texture baking, following upstream O-Voxel."),
            )
        }
    )
}
