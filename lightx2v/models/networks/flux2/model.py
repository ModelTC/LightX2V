import torch
import torch.distributed as dist
from torch.nn import functional as F

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.flux2.infer.feature_caching.transformer_infer import Flux2TransformerInferAdaCaching
from lightx2v.models.networks.flux2.infer.offload.transformer_infer import Flux2OffloadTransformerInfer
from lightx2v.models.networks.flux2.infer.post_infer import Flux2PostInfer
from lightx2v.models.networks.flux2.infer.pre_infer import Flux2DevPreInfer, Flux2PreInfer
from lightx2v.models.networks.flux2.infer.transformer_infer import Flux2TransformerInfer
from lightx2v.models.networks.flux2.weights.post_weights import Flux2PostWeights
from lightx2v.models.networks.flux2.weights.pre_weights import Flux2DevPreWeights, Flux2PreWeights
from lightx2v.models.networks.flux2.weights.transformer_weights import (
    Flux2TransformerWeights,
    preserve_weight_module_cpu_tensors,
    release_weight_module_device_tensors,
)
from lightx2v_platform.base import global_var


class _Flux2TransformerModelBase(BaseTransformerModel):
    """Shared base for both Klein and Dev transformer models."""

    transformer_weight_class = Flux2TransformerWeights
    post_weight_class = Flux2PostWeights

    def __init__(self, config, model_path, device):
        super().__init__(model_path, config, device)
        if self.use_tp and config["num_attention_heads"] % self.tp_size:
            raise ValueError(f"Flux2 num_attention_heads ({config['num_attention_heads']}) must be divisible by TP size ({self.tp_size}).")

        # Block-slab packing is platform-agnostic. Enable it only on backends that support
        # event offload, with block-level CPU offload, BF16 Default weights, and no LoRA,
        # lazy loading, or tensor parallelism.
        self.use_block_slab_offload = self.config.get("offload_use_block_slab", False)
        self._offload_weights_active = False
        self.in_channels = self.config.get("transformer_in_channels", self.config.get("in_channels", 64))
        self.attention_kwargs = {}
        self._combined_img_ids_cache = None
        self._init_infer_class()
        self._init_weights()
        # In PipeFusion mode, weights were loaded to CPU to avoid OOM;
        # move only this stage's subset to GPU.
        if self.config.get("pipefusion_parallel", False):
            self.to_cuda()
        self._init_infer()

    def _sync_device(self):
        ai_device = global_var.AI_DEVICE
        device_module = getattr(torch, ai_device, None) if ai_device else None
        if device_module is not None and hasattr(device_module, "synchronize"):
            device_module.synchronize()

    @staticmethod
    def _get_split_type(key):
        module, _, attribute = key.rpartition(".")
        if attribute not in ("weight", "bias", "weight_scale"):
            return None
        if module.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.add_q_proj", ".attn.add_k_proj", ".attn.add_v_proj")):
            return "col"
        if module.endswith((".ff.linear_in", ".ff_context.linear_in")):
            return "ff_fused_col"
        if "single_transformer_blocks." in module and module.endswith(".attn.to_qkv_mlp_proj"):
            return "single_fused_col"
        # Row-parallel layers keep all output channels, including their biases and scales.
        if attribute == "weight":
            if module.endswith((".attn.to_out.0", ".attn.to_add_out", ".ff.linear_out", ".ff_context.linear_out")):
                return "row"
            if "single_transformer_blocks." in module and module.endswith(".attn.to_out"):
                return "single_fused_row"
        return None

    def _split_weight_for_tp(self, key, tensor):
        split_type = self._get_split_type(key)
        if split_type is None:
            return None

        expected_ndim = 1 if key.endswith(".bias") else 2
        if key.endswith(".weight_scale"):
            if tensor.numel() == 1 or tensor.numel() != tensor.shape[0]:
                return None
        elif tensor.ndim != expected_ndim:
            raise ValueError(f"Expected a {expected_ndim}D tensor for {key}, got shape {tuple(tensor.shape)}")
        dim = 1 if split_type in ("row", "single_fused_row") else 0
        width = tensor.shape[dim]
        sizes = (width,)
        if split_type in ("ff_fused_col", "single_fused_col"):
            # SwiGLU packs gate and up after the optional Q/K/V projections.
            qkv = ()
            if split_type == "single_fused_col":
                inner_dim = self.config["num_attention_heads"] * self.config["attention_head_dim"]
                qkv = (inner_dim, inner_dim, inner_dim)
            mlp_width = width - sum(qkv)
            if mlp_width % 2:
                raise ValueError(f"Invalid fused SwiGLU dimension for {key}: {mlp_width}")
            ffn_dim = mlp_width // 2
            sizes = (*qkv, ffn_dim, ffn_dim)
        elif split_type == "single_fused_row":
            inner_dim = self.config["num_attention_heads"] * self.config["attention_head_dim"]
            sizes = (inner_dim, width - inner_dim)

        if any(size <= 0 or size % self.tp_size for size in sizes):
            raise ValueError(f"Cannot split {key} sections {sizes} across TP size {self.tp_size} on dimension {dim}")
        if len(sizes) == 1:
            return tensor.chunk(self.tp_size, dim=dim)

        chunks = [part.chunk(self.tp_size, dim=dim) for part in tensor.split(sizes, dim=dim)]
        return [torch.cat(shard, dim=dim) for shard in zip(*chunks)]

    def _init_infer(self):
        self.transformer_infer = self.transformer_infer_class(self.config)
        self.pre_infer = self.pre_infer_class(self.config)
        self.post_infer = self.post_infer_class(self.config)
        blocks = self.transformer_weights.double_blocks or self.transformer_weights.single_blocks
        self.pre_infer.set_rope(blocks[0].rope)
        if hasattr(self.transformer_infer, "offload_manager_double") and hasattr(self.transformer_infer, "offload_manager_single"):
            self._init_offload_manager()

    def _init_offload_manager(self):
        if hasattr(self.transformer_weights, "offload_double_block_cuda_buffers"):
            self.transformer_infer.offload_manager_double.init_cuda_buffer(blocks_cuda_buffer=self.transformer_weights.offload_double_block_cuda_buffers)
        if hasattr(self.transformer_weights, "offload_single_block_cuda_buffers"):
            self.transformer_infer.offload_manager_single.init_cuda_buffer(blocks_cuda_buffer=self.transformer_weights.offload_single_block_cuda_buffers)
        if self.use_block_slab_offload:
            double_slabs, single_slabs = self.transformer_weights.prepare_offload_block_slabs()
            if double_slabs:
                self.transformer_infer.offload_manager_double.init_block_slabs(double_slabs)
            if single_slabs:
                self.transformer_infer.offload_manager_single.init_block_slabs(single_slabs)

    def prepare_offload_weights(self):
        """Load weights kept resident for one runner invocation."""
        if not self.cpu_offload:
            return
        if self._offload_weights_active:
            raise RuntimeError("Flux2 offload weights are already active")

        # Mark the model active before moving weights so runner cleanup also
        # handles a partially completed preparation.
        self._offload_weights_active = True
        if self.offload_granularity == "model":
            self.to_cuda()
        else:
            # These weights are used on every diffusion step, so keep them
            # resident for the complete denoising loop.
            preserve_weight_module_cpu_tensors(self.pre_weight)
            preserve_weight_module_cpu_tensors(self.post_weight)
            self.pre_weight.to_cuda()
            self.post_weight.to_cuda()
            self.transformer_weights.non_block_weights_to_cuda()
            self.transformer_weights.resident_blocks_to_cuda()

    def force_cleanup_offload_weights(self):
        """Release loaded offload weights and reset event-slot state.

        This method is intentionally idempotent and may be called from a
        runner ``finally`` block after a short run, cancellation, or error.
        """
        if not self.cpu_offload or not self._offload_weights_active:
            return

        # Device execution and non-blocking H2D copies are asynchronous.
        self._sync_device()
        if getattr(self.transformer_infer, "use_event_offload", False):
            self.transformer_infer.offload_manager_double.reset_slots()
            self.transformer_infer.offload_manager_single.reset_slots()

        if self.offload_granularity == "model":
            self.to_cpu()
        else:
            release_weight_module_device_tensors(self.pre_weight)
            release_weight_module_device_tensors(self.post_weight)
            self.transformer_weights.release_non_block_weights()
            self.transformer_weights.release_resident_blocks()

        self._offload_weights_active = False

    def _get_combined_img_ids(self, img_ids, input_image_ids):
        cached = self._combined_img_ids_cache
        if cached is not None:
            cached_sources, combined = cached
            if cached_sources[0] is img_ids and cached_sources[1] is input_image_ids:
                return combined

        combined = torch.cat([img_ids, input_image_ids], dim=1)
        self._combined_img_ids_cache = ((img_ids, input_image_ids), combined)
        return combined

    @torch.no_grad()
    def _infer_cond_uncond(self, latents_input, prompt_embeds, infer_condition=True, txt_ids=None, img_ids=None):
        self.scheduler.infer_condition = infer_condition

        input_image_latents = getattr(self.scheduler, "input_image_latents", None)
        input_image_ids = getattr(self.scheduler, "input_image_ids", None)

        orig_seq_len = latents_input.shape[1]

        if input_image_latents is not None:
            latents_input = torch.cat([latents_input, input_image_latents], dim=1)
            if img_ids is not None and input_image_ids is not None:
                img_ids = self._get_combined_img_ids(img_ids, input_image_ids)

        pre_infer_out = self.pre_infer.infer(
            weights=self.pre_weight,
            hidden_states=latents_input,
            encoder_hidden_states=prompt_embeds,
            txt_ids=txt_ids,
            img_ids=img_ids,
        )

        if self.config.get("seq_parallel", False):
            pre_infer_out = self._seq_parallel_pre_process(pre_infer_out)

        hidden_states = self.transformer_infer.infer(
            block_weights=self.transformer_weights,
            pre_infer_out=pre_infer_out,
        )

        noise_pred = self.post_infer.infer(self.post_weight, hidden_states, pre_infer_out.timestep)

        if self.config.get("seq_parallel", False):
            noise_pred = self._seq_parallel_post_process(noise_pred)

        noise_pred = noise_pred[:, :orig_seq_len, :]

        return noise_pred

    @torch.no_grad()
    def _seq_parallel_pre_process(self, pre_infer_out):
        world_size = dist.get_world_size(self.seq_p_group)
        cur_rank = dist.get_rank(self.seq_p_group)
        seqlen = pre_infer_out.hidden_states.shape[0]
        padding_size = (world_size - (seqlen % world_size)) % world_size
        if padding_size > 0:
            pre_infer_out.valid_image_seq_len = seqlen
            pre_infer_out.hidden_states = F.pad(pre_infer_out.hidden_states, (0, 0, 0, padding_size))
        pre_infer_out.hidden_states = torch.chunk(pre_infer_out.hidden_states, world_size, dim=0)[cur_rank]
        return pre_infer_out

    @torch.no_grad()
    def _seq_parallel_post_process(self, noise_pred):
        world_size = dist.get_world_size(self.seq_p_group)
        gathered_noise_pred = [torch.empty_like(noise_pred) for _ in range(world_size)]
        dist.all_gather(gathered_noise_pred, noise_pred, group=self.seq_p_group)
        noise_pred = torch.cat(gathered_noise_pred, dim=1)
        return noise_pred


class Flux2KleinTransformerModel(_Flux2TransformerModelBase):
    """Flux2 Klein transformer: supports CFG (sequential and parallel)."""

    pre_weight_class = Flux2PreWeights

    def _init_infer_class(self):
        feature_caching = self.config.get("feature_caching", "NoCaching")
        if self.config.get("pipefusion_parallel", False):
            from lightx2v.models.networks.flux2.infer.pipefusion.transformer_infer import (
                Flux2PipeFusionTransformerInfer,
            )

            self.transformer_infer_class = Flux2PipeFusionTransformerInfer
        elif feature_caching in ("NoCaching", "None"):
            if self.cpu_offload and self.offload_granularity == "block":
                self.transformer_infer_class = Flux2OffloadTransformerInfer
            else:
                self.transformer_infer_class = Flux2TransformerInfer
        elif feature_caching == "Ada":
            if self.cpu_offload and self.offload_granularity == "block":
                raise NotImplementedError("Flux2 AdaCache does not support block-level cpu_offload yet")
            self.transformer_infer_class = Flux2TransformerInferAdaCaching
        else:
            raise NotImplementedError(f"Unsupported feature_caching type: {feature_caching}")
        self.pre_infer_class = Flux2PreInfer
        self.post_infer_class = Flux2PostInfer

    @torch.no_grad()
    def infer(self, inputs):
        latents = self.scheduler.latents
        do_cfg = self.config.get("enable_cfg", False)

        if do_cfg:
            assert self.scheduler.sample_guide_scale is not None and self.scheduler.sample_guide_scale > 1.0, f"CFG requires sample_guide_scale > 1, got {self.scheduler.sample_guide_scale!r}"
            use_cfg_parallel = self.config.get("cfg_parallel", False)
            if use_cfg_parallel and hasattr(self.scheduler, "input_image_latents") and self.scheduler.input_image_latents is not None:
                if hasattr(self.scheduler, "image_rotary_emb") and hasattr(self.scheduler, "negative_image_rotary_emb"):
                    pos_len = self.scheduler.image_rotary_emb[0].shape[0]
                    neg_len = self.scheduler.negative_image_rotary_emb[0].shape[0]
                    if pos_len != neg_len:
                        from lightx2v.utils.utils import logger

                        if dist.get_rank() == 0:
                            logger.warning(f"CFG parallel disabled for I2I task due to sequence length mismatch (positive: {pos_len}, negative: {neg_len}). Falling back to sequential CFG.")
                        use_cfg_parallel = False

            if use_cfg_parallel:
                cfg_p_group = self.config["device_mesh"].get_group(mesh_dim="cfg_p")
                assert dist.get_world_size(cfg_p_group) == 2, "cfg_p_world_size must be equal to 2"
                cfg_p_rank = dist.get_rank(cfg_p_group)

                text_ids = inputs["text_encoder_output"].get("text_ids", None)
                img_ids = getattr(self.scheduler, "latent_image_ids", None)

                if cfg_p_rank == 0:
                    noise_pred = self._infer_cond_uncond(
                        latents,
                        inputs["text_encoder_output"]["prompt_embeds"],
                        infer_condition=True,
                        txt_ids=text_ids,
                        img_ids=img_ids,
                    )
                else:
                    noise_pred = self._infer_cond_uncond(
                        latents,
                        inputs["text_encoder_output"]["negative_prompt_embeds"],
                        infer_condition=False,
                        txt_ids=inputs["text_encoder_output"].get("negative_text_ids", text_ids),
                        img_ids=img_ids,
                    )

                noise_pred_list = [torch.zeros_like(noise_pred) for _ in range(2)]
                dist.all_gather(noise_pred_list, noise_pred, group=cfg_p_group)
                noise_pred_cond = noise_pred_list[0]
                noise_pred_uncond = noise_pred_list[1]

                guidance_scale = self.scheduler.sample_guide_scale
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                self.scheduler.noise_pred = noise_pred
            else:
                text_ids = inputs["text_encoder_output"].get("text_ids", None)
                img_ids = getattr(self.scheduler, "latent_image_ids", None)

                noise_pred_cond = self._infer_cond_uncond(
                    latents,
                    inputs["text_encoder_output"]["prompt_embeds"],
                    infer_condition=True,
                    txt_ids=text_ids,
                    img_ids=img_ids,
                )
                noise_pred_uncond = self._infer_cond_uncond(
                    latents,
                    inputs["text_encoder_output"]["negative_prompt_embeds"],
                    infer_condition=False,
                    txt_ids=inputs["text_encoder_output"].get("negative_text_ids", text_ids),
                    img_ids=img_ids,
                )

                guidance_scale = self.scheduler.sample_guide_scale
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                self.scheduler.noise_pred = noise_pred
        else:
            text_ids = inputs["text_encoder_output"].get("text_ids", None)
            img_ids = getattr(self.scheduler, "latent_image_ids", None)
            noise_pred = self._infer_cond_uncond(
                latents,
                inputs["text_encoder_output"]["prompt_embeds"],
                infer_condition=True,
                txt_ids=text_ids,
                img_ids=img_ids,
            )
            self.scheduler.noise_pred = noise_pred


class Flux2DevTransformerModel(_Flux2TransformerModelBase):
    """Flux2 Dev transformer: single forward pass with embedded guidance (no CFG)."""

    pre_weight_class = Flux2DevPreWeights

    def _init_infer_class(self):
        feature_caching = self.config.get("feature_caching", "NoCaching")
        if feature_caching in ("NoCaching", "None"):
            if self.cpu_offload and self.offload_granularity == "block":
                self.transformer_infer_class = Flux2OffloadTransformerInfer
            else:
                self.transformer_infer_class = Flux2TransformerInfer
        elif feature_caching == "Ada":
            if self.cpu_offload and self.offload_granularity == "block":
                raise NotImplementedError("Flux2 AdaCache does not support block-level cpu_offload yet")
            self.transformer_infer_class = Flux2TransformerInferAdaCaching
        else:
            raise NotImplementedError(f"Unsupported feature_caching type: {feature_caching}")
        self.pre_infer_class = Flux2DevPreInfer
        self.post_infer_class = Flux2PostInfer

    @torch.no_grad()
    def infer(self, inputs):
        latents = self.scheduler.latents
        txt_ids = inputs["text_encoder_output"].get("text_ids", None)
        img_ids = getattr(self.scheduler, "latent_image_ids", None)

        noise_pred = self._infer_cond_uncond(
            latents,
            inputs["text_encoder_output"]["prompt_embeds"],
            infer_condition=True,
            txt_ids=txt_ids,
            img_ids=img_ids,
        )
        self.scheduler.noise_pred = noise_pred
