from functools import partial

import torch
import torch.distributed as dist
from torch.nn import functional as F

from lightx2v.common.offload.shared_weight_coordinator import coordinate_rank_local_error
from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.qwen_image.infer.offload.transformer_infer import QwenImageOffloadTransformerInfer, validate_qwen_residency_config
from lightx2v.models.networks.qwen_image.infer.post_infer import QwenImagePostInfer
from lightx2v.models.networks.qwen_image.infer.pre_infer import QwenImagePreInfer
from lightx2v.models.networks.qwen_image.infer.transformer_infer import QwenImageTransformerInfer
from lightx2v.models.networks.qwen_image.shared_block_weights import QwenBf16SharedBlockAdapter, validate_qwen_shared_block_views
from lightx2v.models.networks.qwen_image.weights.post_weights import QwenImagePostWeights
from lightx2v.models.networks.qwen_image.weights.pre_weights import QwenImagePreWeights
from lightx2v.models.networks.qwen_image.weights.quant_utils import normalize_qwen_checkpoint_weights
from lightx2v.models.networks.qwen_image.weights.transformer_weights import QwenImageTransformerWeights
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE


class QwenImageTransformerModel(BaseTransformerModel):
    pre_weight_class = QwenImagePreWeights
    transformer_weight_class = QwenImageTransformerWeights
    post_weight_class = QwenImagePostWeights

    def __init__(self, model_path, config, device, lora_path=None, lora_strength=1.0):
        validate_qwen_residency_config(config)
        super().__init__(model_path, config, device, None, lora_path, lora_strength)
        self.in_channels = self.config["in_channels"]
        self.attention_kwargs = {}
        if self.lazy_load:
            self.remove_keys.extend(["blocks."])
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _bind_weight_classes(self, weight_dict):
        self.pre_weight_class = partial(QwenImagePreWeights, weight_dict=weight_dict)
        self.transformer_weight_class = partial(QwenImageTransformerWeights, weight_dict=weight_dict)
        self.post_weight_class = partial(QwenImagePostWeights, weight_dict=weight_dict)

    def _unbind_weight_classes(self):
        self.__dict__.pop("pre_weight_class", None)
        self.__dict__.pop("transformer_weight_class", None)
        self.__dict__.pop("post_weight_class", None)

    def _normalize_weight_dict(self, weight_dict, unified_dtype, sensitive_layer, *, quantized, refresh_metadata=True):
        infer_dtype = GET_DTYPE()
        sensitive_dtype = infer_dtype if unified_dtype else GET_SENSITIVE_DTYPE()
        normalize_qwen_checkpoint_weights(
            weight_dict,
            self.config,
            quantized=quantized,
            infer_dtype=infer_dtype,
            sensitive_dtype=sensitive_dtype,
            sensitive_layer=sensitive_layer,
        )
        if self._checkpoint_metadata is not None:
            self._checkpoint_metadata.clear()
            if refresh_metadata:
                self._record_checkpoint_metadata(weight_dict)
        return weight_dict

    def _load_ckpt(self, unified_dtype, sensitive_layer):
        weight_dict = super()._load_ckpt(unified_dtype, sensitive_layer)
        return self._normalize_weight_dict(weight_dict, unified_dtype, sensitive_layer, quantized=False)

    def _load_quant_ckpt(self, unified_dtype, sensitive_layer):
        weight_dict = super()._load_quant_ckpt(unified_dtype, sensitive_layer)
        return self._normalize_weight_dict(weight_dict, unified_dtype, sensitive_layer, quantized=True)

    def _load_checkpoint_weights(self, unified_dtype, sensitive_layer, *, load_from_rank0):
        weight_dict = super()._load_checkpoint_weights(unified_dtype, sensitive_layer, load_from_rank0=load_from_rank0)
        self._bind_weight_classes(weight_dict)
        return weight_dict

    def _init_weights_impl(self, weight_dict=None):
        try:
            if isinstance(weight_dict, dict):
                unified_dtype = GET_DTYPE() == GET_SENSITIVE_DTYPE()
                weight_dict = self._normalize_weight_dict(
                    weight_dict,
                    unified_dtype,
                    self.sensitive_layer,
                    quantized=self.dit_quantized,
                    refresh_metadata=False,
                )
                self._bind_weight_classes(weight_dict)
            super()._init_weights_impl(weight_dict)
        finally:
            self._unbind_weight_classes()

    def _load_shared_cpu_weights(self, unified_dtype, sensitive_layer):
        local_error = None
        try:
            adapter = QwenBf16SharedBlockAdapter(self.model_path, self.config, lora_path=self.lora_path)
            private_weights = adapter.load_private_weights()
        except Exception as error:
            local_error = error
        coordinate_rank_local_error("Qwen checkpoint preflight", local_error)

        allocation = adapter.materialize()
        try:
            weight_map = adapter.build_weight_map(private_weights)
        except BaseException:
            allocation.close()
            raise
        return weight_map

    def _validate_shared_cpu_weights(self, weight_map):
        validate_qwen_shared_block_views(weight_map, self.transformer_weights.blocks)

    def _init_infer_class(self):
        if self.config.get("feature_caching", "NoCaching") == "NoCaching":
            self.transformer_infer_class = QwenImageTransformerInfer if not self.cpu_offload else QwenImageOffloadTransformerInfer
        else:
            assert NotImplementedError
        self.pre_infer_class = QwenImagePreInfer
        self.post_infer_class = QwenImagePostInfer

    def _init_infer(self):
        self.transformer_infer = self.transformer_infer_class(self.config)
        self.pre_infer = self.pre_infer_class(self.config)
        self.post_infer = self.post_infer_class(self.config)
        first_block = self.transformer_weights.blocks[0]
        self.pre_infer.set_rope(
            img_rope=first_block.compute_phases[0].rope,
            txt_rope=first_block.compute_phases[1].rope,
        )
        if hasattr(self.transformer_infer, "offload_manager"):
            self._init_offload_manager()

    @torch.no_grad()
    def _infer_cond_uncond(self, latents_input, prompt_embeds, infer_condition=True):
        self.scheduler.infer_condition = infer_condition

        pre_infer_out = self.pre_infer.infer(
            weights=self.pre_weight,
            hidden_states=latents_input,
            encoder_hidden_states=prompt_embeds,
        )

        if self.config.get("seq_parallel", False):
            pre_infer_out = self._seq_parallel_pre_process(pre_infer_out)

        hidden_states = self.transformer_infer.infer(
            block_weights=self.transformer_weights,
            pre_infer_out=pre_infer_out,
        )
        noise_pred = self.post_infer.infer(self.post_weight, hidden_states, pre_infer_out.temb_txt_silu)

        if self.config.get("seq_parallel", False):
            noise_pred = self._seq_parallel_post_process(noise_pred)
        return noise_pred

    @torch.no_grad()
    def _seq_parallel_pre_process(self, pre_infer_out):
        world_size = dist.get_world_size(self.seq_p_group)
        cur_rank = dist.get_rank(self.seq_p_group)
        seqlen = pre_infer_out.hidden_states.shape[0]
        padding_size = (world_size - (seqlen % world_size)) % world_size
        if padding_size > 0:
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

    @torch.no_grad()
    def infer(self, inputs):
        if self.cpu_offload:
            if self.offload_granularity == "model" and self.scheduler.step_index == 0:
                self.to_cuda()
            elif self.offload_granularity != "model":
                self.pre_weight.to_cuda()
                self.post_weight.to_cuda()

        latents = self.scheduler.latents
        if self.config["task"] == "i2i":
            image_latents = torch.cat([item["image_latents"] for item in inputs["image_encoder_output"]], dim=1)
            latents_input = torch.cat([latents, image_latents], dim=1)
        else:
            latents_input = latents

        if self.config.get("enable_cfg", False):
            assert self.scheduler.sample_guide_scale is not None and self.scheduler.sample_guide_scale > 1.0, f"CFG requires sample_guide_scale > 1, got {self.scheduler.sample_guide_scale!r}"
            if self.config.get("cfg_parallel", False):
                # ==================== CFG Parallel Processing ====================
                cfg_p_group = self.config["device_mesh"].get_group(mesh_dim="cfg_p")
                assert dist.get_world_size(cfg_p_group) == 2, "cfg_p_world_size must be equal to 2"
                cfg_p_rank = dist.get_rank(cfg_p_group)

                if cfg_p_rank == 0:
                    noise_pred = self._infer_cond_uncond(latents_input, inputs["text_encoder_output"]["prompt_embeds"], infer_condition=True)
                    if self.config["task"] == "i2i":
                        noise_pred = noise_pred[:, : latents.size(1)]
                else:
                    noise_pred = self._infer_cond_uncond(latents_input, inputs["text_encoder_output"]["negative_prompt_embeds"], infer_condition=False)
                    if self.config["task"] == "i2i":
                        noise_pred = noise_pred[:, : latents.size(1)]
                noise_pred_list = [torch.zeros_like(noise_pred) for _ in range(2)]
                dist.all_gather(noise_pred_list, noise_pred, group=cfg_p_group)
                noise_pred_cond = noise_pred_list[0]  # cfg_p_rank == 0
                noise_pred_uncond = noise_pred_list[1]  # cfg_p_rank == 1
            else:
                # ==================== CFG Processing ====================
                noise_pred_cond = self._infer_cond_uncond(latents_input, inputs["text_encoder_output"]["prompt_embeds"], infer_condition=True)
                if self.config["task"] == "i2i":
                    noise_pred_cond = noise_pred_cond[:, : latents.size(1)]

                noise_pred_uncond = self._infer_cond_uncond(latents_input, inputs["text_encoder_output"]["negative_prompt_embeds"], infer_condition=False)
                if self.config["task"] == "i2i":
                    noise_pred_uncond = noise_pred_uncond[:, : latents.size(1)]

            comb_pred = noise_pred_uncond + self.scheduler.sample_guide_scale * (noise_pred_cond - noise_pred_uncond)
            noise_pred_cond_norm = torch.norm(noise_pred_cond, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
            self.scheduler.noise_pred = comb_pred * (noise_pred_cond_norm / noise_norm)
        else:
            # ==================== No CFG Processing ====================
            noise_pred = self._infer_cond_uncond(latents_input, inputs["text_encoder_output"]["prompt_embeds"], infer_condition=True)
            if self.config["task"] == "i2i":
                noise_pred = noise_pred[:, : latents.size(1)]
            self.scheduler.noise_pred = noise_pred

        if self.cpu_offload:
            if self.offload_granularity == "model" and self.scheduler.step_index == self.scheduler.infer_steps - 1:
                self.to_cpu()
            elif self.offload_granularity != "model":
                self.pre_weight.to_cpu()
                self.post_weight.to_cpu()
