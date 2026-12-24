from lightx2v.models.runners.request_args import COMMON
from lightx2v.utils.request_spec import Argument, RequestSpec

OUTPUT_EXTENSIONS = {"pil": ".png", "np": ".npy", "pt": ".pt", "latent": ".pt"}
TEXT = {name: Argument(type=str | list[str], help="One prompt or a JSON array of prompts.") for name in ("prompt", "prompt_2", "negative_prompt", "negative_prompt_2")}
CONDITIONING = {
    name: Argument(type=list[int], help="Height and width, or top and left crop coordinates.")
    for name in ("original_size", "target_size", "crops_coords_top_left", "negative_original_size", "negative_target_size", "negative_crops_coords_top_left")
}
PYTHON_INPUTS = {
    name: Argument(type=object, cli=False, server=False, repr=False)
    for name in ("generator", "latents", "prompt_embeds", "pooled_prompt_embeds", "negative_prompt_embeds", "negative_pooled_prompt_embeds")
}

SPECS = {
    "sdxl": RequestSpec(
        {
            "t2i": dict(
                COMMON | TEXT | CONDITIONING | PYTHON_INPUTS,
                size=Argument(type=list[int], help="Output HEIGHT WIDTH, both positive multiples of 8."),
                num_images_per_prompt=Argument(type=int, ge=1, input_info_default=1),
                clip_skip=Argument(type=int, ge=0, input_info_default=0),
                num_inference_steps=Argument(type=int, ge=1),
                timesteps=Argument(type=list[int], help="Custom Euler timesteps in descending order."),
                sigmas=Argument(type=list[float], help="Custom Euler noise levels including the final sigma."),
                denoising_end=Argument(type=float, gt=0, le=1),
                guidance_scale=Argument(type=float),
                guidance_rescale=Argument(type=float, input_info_default=0.0),
                output_type=Argument(input_info_default="pil", choices=list(OUTPUT_EXTENSIONS)),
            )
        }
    )
}
