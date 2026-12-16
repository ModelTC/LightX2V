import inspect
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers.models.modeling_utils import SAFETENSORS_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME
from diffusers.utils import convert_state_dict_to_diffusers
from diffusers.utils.peft_utils import get_adapter_name
from huggingface_hub import split_torch_state_dict_into_shards
from loguru import logger
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict
from torch.utils.checkpoint import checkpoint

from lightx2v_train.model_capabilities import (
    CapabilityProvider,
    CheckpointCapability,
    ParallelCapability,
    TrainableModelCapability,
)
from lightx2v_train.model_zoo.capability_adapters.common import (
    CommonCheckpointCapability,
    CommonParallelCapability,
    CommonTrainableCapability,
)
from lightx2v_train.runtime.backend import get_backend, get_device
from lightx2v_train.runtime.config import checkpoint_block_indices, configured_training_fusions
from lightx2v_train.runtime.config import validate_block_indices as validate_block_indices
from lightx2v_train.runtime.distributed import is_main_process
from lightx2v_train.runtime.fsdp import build_block_shard_plan, is_fsdp2_module
from lightx2v_train.runtime.sharded_loader import (
    load_fsdp2_safetensors,
    local_layout_from_template,
    make_dtensor_from_template,
)
from lightx2v_train.utils.utils import get_running_dtype


class BaseModel(CapabilityProvider):
    default_unconditional_prompt = " "
    shared_condition_keys = ()

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.running_dtype = get_running_dtype(config["model"]["running_dtype"])
        model_config = config["model"]
        default_param_dtype = "fp32" if "training" in config else model_config["running_dtype"]
        self.transformer_param_dtype = get_running_dtype(model_config.get("transformer_param_dtype", default_param_dtype))
        self.latent_dtype = get_running_dtype(model_config.get("latent_dtype", "fp32"))
        self.text_encoder_dtype = get_running_dtype(model_config.get("text_encoder_dtype", model_config["running_dtype"]))
        self.vae_dtype = get_running_dtype(model_config.get("vae_dtype", model_config["running_dtype"]))
        self.device = get_device()
        self.vae = None
        self.vae_config = None
        self.text_pipeline = None
        self.image_processor = None

    def transformer_forward_context(self):
        # Autocast changes forward computation, not the optimizer's FP32 parameters.
        backend = get_backend()
        return backend.autocast(dtype=self.running_dtype)

    def register_capabilities(self):
        self.capabilities.register(
            TrainableModelCapability,
            CommonTrainableCapability(self),
        )
        self.capabilities.register(
            ParallelCapability,
            CommonParallelCapability(self),
        )
        self.capabilities.register(
            CheckpointCapability,
            CommonCheckpointCapability(self),
        )

    def load_components(
        self,
        *,
        load_transformer,
        load_vae,
        load_condition_encoder,
    ):
        """Load the requested model weights; lightweight config metadata may still be read."""
        raise NotImplementedError

    def reuse_frozen_components_from(self, source):
        """Reuse the frozen VAE and condition components owned by another model."""
        self.vae = source.vae
        self.vae_config = source.vae_config
        self.text_pipeline = source.text_pipeline
        self.image_processor = source.image_processor

    def denoiser_module(self):
        raise NotImplementedError(f"{self.__class__.__name__} must define denoiser_module().")

    def _configured_training_fusions(self, option, *, full_sft_default=False):
        return configured_training_fusions(self.config, option, full_sft_default=full_sft_default)

    def load_deferred_transformer_weights(self):
        """Finish loading weights staged by meta initialization after FSDP2 wraps the model."""
        return None

    @staticmethod
    def resolve_sharded_checkpoint_key(checkpoint_key, state_templates):
        if checkpoint_key in state_templates:
            return checkpoint_key
        suffix = checkpoint_key.rsplit(".", 1)[-1]
        if suffix in {"weight", "bias"}:
            prefix = checkpoint_key.rsplit(".", 1)[0]
            candidate = f"{prefix}.base_layer.{suffix}"
            if candidate in state_templates:
                return candidate
        return None

    def initialize_missing_sharded_parameter(self, name, template):
        if "lora_A" not in name and "lora_B" not in name:
            return None
        local_shape, _ = local_layout_from_template(template)
        local_tensor = torch.empty(
            local_shape,
            device=self.device,
            dtype=template.dtype,
        )
        if "lora_A" in name:
            local_tensor.normal_(mean=0.0, std=0.02)
        else:
            local_tensor.zero_()
        return make_dtensor_from_template(template, local_tensor)

    def load_sharded_transformer_weights(self, checkpoint, *, preserve_parameter_dtypes=False):
        """Load FSDP2 shards from an indexed or single-file safetensors checkpoint."""
        load_options = {
            "key_resolver": self.resolve_sharded_checkpoint_key,
            "initialize_missing": self.initialize_missing_sharded_parameter,
            "device": self.device,
            "dtype": None if preserve_parameter_dtypes else self.transformer_param_dtype,
        }
        checkpoint = Path(checkpoint)
        if any(checkpoint.glob("*.index.json")):
            load_fsdp2_safetensors(self.denoiser_module(), checkpoint, **load_options)
            return

        weight_file = next(checkpoint.glob("*.safetensors")).resolve()
        with safe_open(str(weight_file), framework="pt", device="cpu") as shard:
            weight_map = {name: weight_file.name for name in shard.keys()}
        with TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            os.symlink(weight_file, temp_dir / weight_file.name)
            index = temp_dir / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
            load_fsdp2_safetensors(self.denoiser_module(), temp_dir, **load_options)

    def add_lora(self, rank, alpha, target_modules, *, rank_pattern=None, alpha_pattern=None):
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=target_modules,
            rank_pattern=rank_pattern or {},
            alpha_pattern=alpha_pattern or {},
        )
        self.denoiser_module().add_adapter(lora_config)

    def set_lora_param_dtype(self, dtype):
        dtype = get_running_dtype(dtype)
        for name, parameter in self.denoiser_module().named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                parameter.data = parameter.data.to(dtype)

    def set_lora_trainable(self):
        denoiser = self.denoiser_module()
        denoiser.requires_grad_(False)
        denoiser.train()
        for name, param in denoiser.named_parameters():
            param.requires_grad = "lora" in name

    def set_full_trainable(self):
        denoiser = self.denoiser_module()
        denoiser.requires_grad_(True)
        denoiser.train()

    def trainable_parameters(self):
        return (p for p in self.denoiser_module().parameters() if p.requires_grad)

    def enable_gradient_checkpointing(self):
        denoiser = self.denoiser_module()
        if hasattr(denoiser, "enable_gradient_checkpointing"):
            denoiser.enable_gradient_checkpointing()

    def _enable_selective_gradient_checkpointing(self):
        """Enable a Diffusers checkpoint callback without bypassing FSDP hooks."""
        denoiser = self.denoiser_module()
        indices = self.config.get("training", {}).get("gradient_checkpointing_blocks")
        blocks = self._transformer_blocks()
        selected_indices = tuple(sorted(checkpoint_block_indices(indices, len(blocks))))
        if indices is None:
            denoiser.enable_gradient_checkpointing()
        elif selected_indices:
            selected = {blocks[index] for index in selected_indices}

            def checkpoint_selected(block, *args, **kwargs):
                if block in selected:
                    return checkpoint(block, *args, use_reentrant=False, **kwargs)
                return block(*args, **kwargs)

            denoiser.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint_selected)
        else:
            denoiser.disable_gradient_checkpointing()
        logger.info("[train] gradient_checkpointing blocks={} count={} use_reentrant=false", selected_indices, len(selected_indices))
        return selected_indices

    def set_denoiser_eval(self):
        self.denoiser_module().eval()

    def is_fsdp2_wrapped(self):
        return is_fsdp2_module(self.denoiser_module())

    def fsdp2_state_module(self):
        return self.denoiser_module()

    def set_fsdp2_gradient_sync(self, enabled):
        denoiser = self.denoiser_module()
        if hasattr(denoiser, "set_requires_gradient_sync"):
            denoiser.set_requires_gradient_sync(enabled)
        if hasattr(denoiser, "set_is_last_backward"):
            denoiser.set_is_last_backward(enabled)

    def _transformer_blocks(self):
        """Return an indexable sequence of blocks in forward execution order."""
        raise NotImplementedError(f"{self.__class__.__name__} must define _transformer_blocks() or provide a custom fsdp2_shard_plan().")

    def fsdp2_shard_plan(self, fsdp_config):
        return build_block_shard_plan(self.denoiser_module(), self._transformer_blocks(), fsdp_config)

    def log_model_structure(self):
        logger.info("[model] class={}", self.__class__.__name__)
        text_encoder = getattr(getattr(self, "text_pipeline", None), "text_encoder", None)
        if text_encoder is not None:
            logger.info("[model] text_encoder structure:\n{}", text_encoder)
        if self.vae is not None:
            logger.info("[model] vae structure:\n{}", self.vae)
        logger.info("[model] denoiser structure:\n{}", self.denoiser_module())

    @contextmanager
    def _active_vae(self):
        """Run VAE encoding on the model device without changing its residency."""
        vae = self.vae
        original_device = vae.device
        if original_device == self.device:
            yield vae
            return

        backend = get_backend()
        backend.synchronize()
        backend.empty_cache()
        try:
            vae.to(self.device)
            yield vae
        finally:
            vae.to(original_device)
            backend.empty_cache()

    def encode_to_latent(self, sample):
        raise NotImplementedError

    def encode_condition(self, sample):
        raise NotImplementedError

    @property
    def unconditional_prompt(self):
        return self.config["model"].get("unconditional_prompt", self.default_unconditional_prompt)

    def encode_condition_roles(self, sample, prompts, *, contextual_roles=()):
        """Encode named prompts, retaining sample context only for requested roles."""
        contextual_roles = set(contextual_roles)
        contextual_names = [name for name in prompts if name in contextual_roles]
        conditions = {name: self.encode_prompt_condition(prompt) for name, prompt in prompts.items() if name not in contextual_roles}
        if contextual_names:
            contextual_prompts = [prompts[name] for name in contextual_names]
            contextual_conditions = self.encode_conditions_with_context(sample, contextual_prompts)
            conditions.update(zip(contextual_names, contextual_conditions, strict=True))
        return {name: conditions[name] for name in prompts}

    def encode_conditions_with_context(self, sample, prompts):
        conditions = []
        for prompt in prompts:
            contextual_sample = dict(sample)
            contextual_sample["conditioning"] = {
                **sample["conditioning"],
                "prompt": prompt,
            }
            conditions.append(self.encode_condition(contextual_sample))
        return conditions

    def encode_to_cache_latent(self, sample):
        """Encode a deterministic target latent for reuse across training epochs."""
        return self.encode_to_latent(sample)

    def encode_inference_condition(self, sample, *, is_negative=False):
        del is_negative
        return self.encode_condition(sample)

    def prepare_denoiser_input(self, noisy_latent, condition=None):
        raise NotImplementedError

    def denoise(self, denoiser_input, timesteps, condition):
        raise NotImplementedError

    def postprocess_denoiser_output(self, prediction, denoiser_input):
        raise NotImplementedError

    def apply_cfg(self, positive, negative, guidance_scale):
        positive, negative = positive.float(), negative.float()
        return negative + guidance_scale * (positive - negative)

    def denoiser_prediction_type(self):
        """Return the quantity predicted by the denoiser.

        LightX2V's current diffusion backbones are trained as rectified-flow
        velocity predictors.  Keeping this declaration on the model avoids
        baking that assumption into training objectives and leaves room
        for models that predict x0, noise, or another parameterization.
        """
        return "velocity"

    def predict_denoiser_output(self, noisy_latent, timestep_or_sigma, condition, **denoiser_kwargs):
        """Run the model-specific denoiser path and return latent-shaped output.

        Consistency objectives operate on latent tensors, while individual
        models may pack those tensors before the transformer forward.  This
        method is the common boundary between the two layers.  Extra keyword
        arguments are intentionally forwarded for algorithms such as
        MeanFlow, whose denoisers can require an additional endpoint time.
        """
        denoiser_input = self.prepare_denoiser_input(noisy_latent, condition=condition)
        prediction = self.denoise(
            denoiser_input,
            timestep_or_sigma,
            condition,
            **denoiser_kwargs,
        )
        return self.postprocess_denoiser_output(prediction, denoiser_input).float()

    def prepare_infer_latents(self, height, width, generator=None):
        raise NotImplementedError

    def decode_latent(self, latent):
        raise NotImplementedError

    def load_lora_for_infer(self, lora_path, adapter_name=None):
        denoiser = self.denoiser_module()
        if adapter_name is None:
            adapter_name = get_adapter_name(denoiser)
        weight_path = os.fspath(lora_path)
        if os.path.isdir(weight_path):
            weight_path = os.path.join(weight_path, "pytorch_lora_weights.safetensors")
        raw = load_file(weight_path, device="cpu")
        if not raw:
            raise RuntimeError("Cannot load an empty LoRA checkpoint.")

        prefixed = any(key.startswith("transformer.") for key in raw)
        expected_state = {}
        for key, value in raw.items():
            if prefixed and not key.startswith("transformer."):
                continue
            if not torch.isfinite(value).all().item():
                raise RuntimeError(f"LoRA checkpoint contains a non-finite tensor: {key}")
            key = key.removeprefix("transformer.")
            key = key.replace(".lora.down.weight", ".lora_A.weight").replace(".lora.up.weight", ".lora_B.weight")
            if key in expected_state:
                raise RuntimeError(f"Duplicate normalized LoRA key: {key}")
            expected_state[key] = value
        for key in expected_state:
            paired_key = key.replace(".lora_A.weight", ".lora_B.weight") if key.endswith(".lora_A.weight") else key.replace(".lora_B.weight", ".lora_A.weight")
            if paired_key not in expected_state:
                raise RuntimeError(f"LoRA checkpoint is missing a paired tensor: {paired_key}")

        with safe_open(weight_path, framework="pt", device="cpu") as weights:
            raw_metadata = (weights.metadata() or {}).get("lora_adapter_metadata")
        metadata = json.loads(raw_metadata) if raw_metadata else None
        if prefixed and metadata is not None:
            metadata = {key.removeprefix("transformer."): value for key, value in metadata.items() if key.startswith("transformer.")}
        # Normalize mixed PEFT and Diffusers keys before Diffusers detects the format.
        denoiser.load_lora_adapter(expected_state, adapter_name=adapter_name, prefix=None, metadata=metadata)
        loaded_state = get_peft_model_state_dict(denoiser, adapter_name=adapter_name)
        missing = expected_state.keys() - loaded_state.keys()
        unexpected = loaded_state.keys() - expected_state.keys()
        if missing or unexpected:
            raise RuntimeError(f"Incomplete LoRA load: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for key, value in loaded_state.items():
            actual = value.detach().cpu()
            expected = expected_state[key].to(dtype=actual.dtype)
            if not torch.equal(actual, expected):
                raise RuntimeError(f"LoRA tensor was not loaded correctly: {key}")
        self._infer_lora_adapter_name = adapter_name
        logger.info("Loaded inference LoRA from {} adapter={} tensors={}", weight_path, adapter_name, len(loaded_state))

    def unload_lora_for_infer(self):
        adapter_name = getattr(self, "_infer_lora_adapter_name", None)
        if adapter_name is not None:
            self.denoiser_module().delete_adapters(adapter_name)
            self._infer_lora_adapter_name = None

    def save_lora_weights(
        self,
        save_dir,
        adapter_name=None,
        weights_subdir=None,
        *,
        auxiliary_parameter_names=(),
        auxiliary_weights_name=None,
    ):
        peft_state_dict, auxiliary_state_dict = self._get_lora_and_auxiliary_state_dict_for_save(
            adapter_name=adapter_name,
            auxiliary_parameter_names=auxiliary_parameter_names,
        )
        if not is_main_process():
            return

        output_dir = os.path.join(save_dir, weights_subdir) if weights_subdir else save_dir
        os.makedirs(output_dir, exist_ok=True)
        lora_state_dict = convert_state_dict_to_diffusers(peft_state_dict)
        if hasattr(self.pipeline_cls, "save_lora_weights"):
            save_kwargs = {}
            if "transformer_lora_adapter_metadata" in inspect.signature(self.pipeline_cls.save_lora_weights).parameters:
                # Preserve alpha/rank scaling when loading the adapter.
                save_kwargs["transformer_lora_adapter_metadata"] = self.denoiser_module().peft_config[adapter_name or "default"].to_dict()
            self.pipeline_cls.save_lora_weights(output_dir, lora_state_dict, safe_serialization=True, **save_kwargs)
        else:
            save_file(lora_state_dict, os.path.join(output_dir, "pytorch_lora_weights.safetensors"))
            config = self.denoiser_module().peft_config[adapter_name or "default"]
            config.save_pretrained(output_dir)
        if auxiliary_state_dict:
            if not auxiliary_weights_name:
                raise ValueError("auxiliary_weights_name is required when auxiliary parameters are saved.")
            save_file(
                auxiliary_state_dict,
                os.path.join(output_dir, auxiliary_weights_name),
            )

    def _get_lora_state_dict_for_save(self, adapter_name=None):
        return self._get_lora_and_auxiliary_state_dict_for_save(adapter_name=adapter_name)[0]

    def _get_lora_and_auxiliary_state_dict_for_save(
        self,
        adapter_name=None,
        auxiliary_parameter_names=(),
    ):
        denoiser = self.denoiser_module()
        peft_kwargs = {} if adapter_name is None else {"adapter_name": adapter_name}
        if not is_fsdp2_module(denoiser):
            state_dict = denoiser.state_dict()
        else:
            options = StateDictOptions(
                full_state_dict=True,
                cpu_offload=True,
                ignore_frozen_params=True,
                strict=False,
            )
            state_dict, _ = get_state_dict(denoiser, (), options=options)
            if not is_main_process():
                return {}, {}

        peft_state_dict = get_peft_model_state_dict(denoiser, state_dict=state_dict, **peft_kwargs)
        if not peft_state_dict:
            raise RuntimeError("LoRA state dict is empty; refusing to write an unusable checkpoint.")
        auxiliary_names = set(auxiliary_parameter_names)
        missing = auxiliary_names - state_dict.keys()
        if missing:
            raise RuntimeError(f"Auxiliary parameters are missing from the model state: {sorted(missing)}")
        auxiliary_state_dict = {name: state_dict[name].detach().cpu().contiguous() for name in auxiliary_names}
        return peft_state_dict, auxiliary_state_dict

    def load_lora_weights_for_resume(self, lora_path, adapter_name=None, weights_subdir=None):
        weights_dir = os.path.join(lora_path, weights_subdir) if weights_subdir else lora_path
        raw = load_file(os.path.join(weights_dir, "pytorch_lora_weights.safetensors"))
        peft_state_dict = {}
        for key, value in raw.items():
            new_key = key.removeprefix("transformer.")
            new_key = new_key.replace(".lora.down.weight", ".lora_A.weight")
            new_key = new_key.replace(".lora.up.weight", ".lora_B.weight")
            peft_state_dict[new_key] = value

        load_kwargs = {} if adapter_name is None else {"adapter_name": adapter_name}
        incompatible = set_peft_model_state_dict(self.denoiser_module(), peft_state_dict, **load_kwargs)
        if incompatible and incompatible.unexpected_keys:
            logger.warning("Unexpected keys when resuming LoRA: {}", incompatible.unexpected_keys)

    def load_auxiliary_weights(
        self,
        checkpoint_dir,
        parameter_names,
        *,
        weights_name,
    ):
        names = set(parameter_names)
        if not names:
            return
        path = os.path.join(checkpoint_dir, weights_name)
        if not os.path.exists(path):
            raise RuntimeError(f"Auxiliary weights were not found at {path}.")
        incompatible = self.denoiser_module().load_state_dict(load_file(path), strict=False)
        missing = [name for name in incompatible.missing_keys if name in names]
        unexpected = [name for name in incompatible.unexpected_keys if name in names]
        if missing:
            raise RuntimeError(f"Missing auxiliary keys in {path}: {missing}")
        if unexpected:
            logger.warning("Unexpected auxiliary keys in {}: {}", path, unexpected)

    def prepare_consolidated_state_dict(self, state_dict):
        return state_dict

    def consolidated_safetensors_metadata(self):
        return {"format": "pt"}

    def save_consolidated_weights(self, output_path):
        denoiser = self.denoiser_module()
        if is_fsdp2_module(denoiser):
            options = StateDictOptions(
                full_state_dict=True,
                cpu_offload=True,
                ignore_frozen_params=False,
                strict=False,
            )
            logger.info("[checkpoint] gathering consolidated model state dict")
            state_dict, _ = get_state_dict(denoiser, (), options=options)
        elif is_main_process():
            state_dict = denoiser.state_dict()
        else:
            state_dict = {}

        if not is_main_process():
            return

        state_dict = self.prepare_consolidated_state_dict(state_dict)
        state_dict = {key: value.detach().cpu().contiguous() for key, value in state_dict.items()}
        output_dir = os.path.dirname(output_path) or "."
        os.makedirs(output_dir, exist_ok=True)
        tmp_path = f"{output_path}.tmp"
        logger.info("[checkpoint] saving consolidated model weights to {}", output_path)
        save_file(state_dict, tmp_path, metadata=self.consolidated_safetensors_metadata())
        os.replace(tmp_path, output_path)
        logger.info("[checkpoint] saved consolidated model weights to {}", output_path)

    def save_full_model(self, save_dir):
        denoiser = self.denoiser_module()
        transformer_dir = os.path.join(save_dir, "transformer")
        if not is_fsdp2_module(denoiser):
            if is_main_process():
                denoiser.save_pretrained(transformer_dir, safe_serialization=True)
            return

        options = StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
            ignore_frozen_params=False,
            strict=False,
        )
        logger.info("[checkpoint] gathering consolidated full model state dict")
        state_dict, _ = get_state_dict(denoiser, (), options=options)
        if is_main_process():
            self._save_full_state_dict(transformer_dir, denoiser, state_dict)

    def _save_full_state_dict(self, save_dir, denoiser, state_dict):
        logger.info("[checkpoint] saving consolidated transformer weights to {}", save_dir)
        os.makedirs(save_dir, exist_ok=True)
        denoiser.save_config(save_dir)

        weights_name_pattern = SAFETENSORS_WEIGHTS_NAME.replace(".safetensors", "{suffix}.safetensors")
        state_dict_split = split_torch_state_dict_into_shards(
            state_dict,
            max_shard_size="10GB",
            filename_pattern=weights_name_pattern,
        )

        for filename, tensors in state_dict_split.filename_to_tensors.items():
            shard = {tensor: state_dict[tensor].contiguous() for tensor in tensors}
            save_file(shard, os.path.join(save_dir, filename), metadata={"format": "pt"})

        if state_dict_split.is_sharded:
            index = {
                "metadata": state_dict_split.metadata,
                "weight_map": state_dict_split.tensor_to_filename,
            }
            index_path = os.path.join(save_dir, SAFE_WEIGHTS_INDEX_NAME)
            with open(index_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(index, indent=2, sort_keys=True) + "\n")

        logger.info("[checkpoint] saved consolidated transformer weights to {}", save_dir)
