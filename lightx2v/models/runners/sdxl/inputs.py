"""Validate merged Python, CLI and service requests before loading text features."""

from lightx2v.models.runners.request_args import create_request_model

from .request_spec import CONDITIONING, SPECS

Options = create_request_model("SDXLOptions", {name: arg for name, arg in SPECS["sdxl"].tasks["t2i"].items() if arg.constraints or "choices" in arg.options})


def validate_inputs(request):
    Options.model_validate(request, from_attributes=True, strict=True)
    if len(request.size) != 2 or any(d <= 0 or d % 8 for d in request.size):
        raise ValueError("SDXL height and width must be positive multiples of 8")
    for name in CONDITIONING:
        value = getattr(request, name)
        if value is not None and len(value) != 2:
            raise ValueError(f"{name} requires two values")
    if request.prompt is None and request.prompt_embeds is None:
        raise ValueError("Provide prompt or prompt_embeds")
    for prefix in ("", "negative_"):
        embeddings = getattr(request, prefix + "prompt_embeds")
        pooled = getattr(request, prefix + "pooled_prompt_embeds")
        if (embeddings is None) != (pooled is None):
            raise ValueError(f"Provide {prefix}prompt_embeds with {prefix}pooled_prompt_embeds")
        if embeddings is not None and (getattr(request, prefix + "prompt") is not None or getattr(request, prefix + "prompt_2") is not None):
            raise ValueError(f"Choose text or embeddings for {prefix}prompt")
