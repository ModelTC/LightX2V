"""Export only the inference-time student to a standalone PEFT directory."""

from copy import deepcopy
from pathlib import Path

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import save_file


@torch.no_grad()
def export_student(model, directory):
    """Write into an empty staging directory without switching the active LoRA."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing adapter files in {directory}")

    denoiser = model.denoiser_module()
    # Explicitly select the adapter: PEFT otherwise defaults to 'default'.
    state = get_peft_model_state_dict(denoiser, adapter_name="student", save_embedding_layers=False)
    expected = {name.replace(".student.", ".") for name, _ in denoiser.named_parameters() if ".student." in name}
    if not expected or state.keys() != expected:
        raise RuntimeError("PEFT export does not contain exactly the student LoRA tensors.")
    weights = {name: weight.detach().cpu().contiguous() for name, weight in state.items()}
    save_file(weights, str(directory / "adapter_model.safetensors"), metadata={"format": "pt"})

    # PEFT's training config may be shared by both roles. Do not mutate it.
    config = deepcopy(denoiser.peft_config["student"])
    config.inference_mode = True
    config.save_pretrained(str(directory))
    return directory
