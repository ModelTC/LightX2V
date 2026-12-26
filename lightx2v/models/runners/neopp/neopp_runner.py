import base64
import io

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from loguru import logger

from lightx2v.models.networks.lora_adapter import LoraAdapter
from lightx2v.models.networks.neopp.infer.gen_loop import generation_layers
from lightx2v.models.networks.neopp.model import NeoppModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.neopp.scheduler import NeoppMoeScheduler
from lightx2v.utils.image_io import save_image
from lightx2v.utils.profiler import ProfilingContext4DebugL1, no_sync_profiling
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import is_main_process
from lightx2v_platform.base.global_var import AI_DEVICE


def build_neopp_model_with_lora(neopp_module, config, model_kwargs, lora_configs):
    use_lora_branch = config.get("lora_mode", "merge") == "separate"

    if use_lora_branch:
        lora_path = lora_configs[0]["path"]
        lora_strength = lora_configs[0]["strength"]
        model_kwargs["lora_path"] = lora_path
        model_kwargs["lora_strength"] = lora_strength
        model = neopp_module(**model_kwargs)
    else:
        assert not config.get("dit_quantized", False), "Online LoRA only for quantized models; merging LoRA is unsupported."
        assert not config.get("lazy_load", False), "Lazy load mode does not support LoRA merging."
        model = neopp_module(**model_kwargs)
        lora_adapter = LoraAdapter(model)
        lora_adapter.apply_lora(lora_configs)
    return model


@RUNNER_REGISTER("neopp")
class NeoppRunner(DefaultRunner):
    supported_lora_modes = ("merge", "separate")

    def resolve_request_seed(self, request_data):
        # Preserve LightLLM's session RNG unless a seed is supplied.
        return request_data.get("seed", self.config.get("request_defaults", {}).get("seed"))

    def prepare_request(self, request_data):
        if "target_shape" in request_data:
            # LightLLM's existing adapter still sends target_shape.
            request_data = dict(request_data)
            legacy_size = request_data.pop("target_shape")
            if request_data.get("size") is None:
                request_data["size"] = legacy_size
        # LightLLM omits task; t2i and i2i share the same generation path.
        if request_data.get("task") is None:
            request_data = dict(request_data, task="t2i")
        return super().prepare_request(request_data)

    def __init__(self, config):
        super().__init__(config)
        self.patch_size = self.config.get("patch_size", 16)
        self.merge_size = 1 if self.config.get("gen_image_arch") == "patch2d16" else 2
        self.noise_scale_mode = self.config.get("noise_scale_mode", "resolution")
        self.noise_scale = self.config.get("noise_scale", 1.0)
        self.noise_scale_base_image_seq_len = self.config.get("noise_scale_base_image_seq_len", 64)
        self.noise_scale_max_value = self.config.get("noise_scale_max_value", 8.0)
        llm_config = config["llm_config"]
        head_dim = llm_config["head_dim"]
        self.inv_freq_t = self._build_inv_freq(head_dim // 2, llm_config["rope_theta"])
        self.inv_freq_hw = self._build_inv_freq(head_dim // 4, llm_config["rope_theta_hw"])
        self.enable_cfg = self.config.get("enable_cfg", False)
        self.full_uncond_kv = None
        self.image_guidance_scale = None
        self.past_key_values_cond = None
        self.past_key_values_uncond = None
        if self.config.get("seq_parallel", False):
            self.seq_p_group = self.config.get("device_mesh").get_group(mesh_dim="seq_p")
        else:
            self.seq_p_group = None

    def init_scheduler(self):
        self.scheduler = NeoppMoeScheduler(self.config)

    def init_modules(self):
        logger.info("Initializing runner modules...")
        self.load_model()
        self.model.set_scheduler(self.scheduler)

    def load_transformer(self):
        """
        MoT: Mixture-of-Transformer-Experts (MoT) architecture
        https://arxiv.org/abs/2505.14683
        """
        neopp_model_kwargs = {
            "model_path": self.config["model_path"],
            "config": self.config,
            "device": self.init_device,
        }
        lora_configs = self.config.get("lora_configs")
        if not lora_configs:
            model = NeoppModel(**neopp_model_kwargs)
        else:
            model = build_neopp_model_with_lora(NeoppModel, self.config, neopp_model_kwargs, lora_configs)
        return model

    def _build_inv_freq(self, half_head_dim, theta):
        full_dim = half_head_dim * 2
        inv_freq_full = 1.0 / (theta ** (torch.arange(0, full_dim, 2, dtype=torch.float32) / full_dim))
        return inv_freq_full[::2]

    def _compute_rope(self, position_ids, inv_freq):
        inv_freq = inv_freq.to(device=position_ids.device)
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=torch.bfloat16), emb.sin().to(dtype=torch.bfloat16)

    def _build_t2i_image_indexes(self, token_h, token_w, text_len, device):
        t_image = torch.full((token_h * token_w,), text_len, dtype=torch.long, device=device)
        idx = torch.arange(token_h * token_w, device=device, dtype=torch.long)
        h_image = idx // token_w
        w_image = idx % token_w
        return torch.stack([t_image, h_image, w_image], dim=0)

    def run_input_encoder(self):
        with ProfilingContext4DebugL1("run_input_encoder"):
            token_h = self.input_info.size[0] // (self.patch_size * self.merge_size)
            token_w = self.input_info.size[1] // (self.patch_size * self.merge_size)
            self.input_info.latent_shape = self.get_latent_shape_with_target_hw()

            indexes_cond = self._build_t2i_image_indexes(token_h, token_w, self.index_offset_cond, device=self.init_device)
            cos_t_cond, sin_t_cond = self._compute_rope(indexes_cond[0].unsqueeze(0), self.inv_freq_t)
            cos_h_cond, sin_h_cond = self._compute_rope(indexes_cond[1].unsqueeze(0), self.inv_freq_hw)
            cos_w_cond, sin_w_cond = self._compute_rope(indexes_cond[2].unsqueeze(0), self.inv_freq_hw)

            if self.enable_cfg:
                indexes_uncond = self._build_t2i_image_indexes(token_h, token_w, self.index_offset_uncond, device=self.init_device)
                cos_t_uncond, sin_t_uncond = self._compute_rope(indexes_uncond[0].unsqueeze(0), self.inv_freq_t)
                cos_h_uncond, sin_h_uncond = self._compute_rope(indexes_uncond[1].unsqueeze(0), self.inv_freq_hw)
                cos_w_uncond, sin_w_uncond = self._compute_rope(indexes_uncond[2].unsqueeze(0), self.inv_freq_hw)
            else:
                cos_t_uncond = sin_t_uncond = cos_h_uncond = sin_h_uncond = cos_w_uncond = sin_w_uncond = None

            if self.full_uncond_kv is not None:
                # All passes have identical spatial coordinates. Only the
                # temporal position differs with the conditioning prefix.
                t_full = torch.full_like(indexes_cond[0], self.full_uncond_offset)
                cos_t_full, sin_t_full = self._compute_rope(t_full.unsqueeze(0), self.inv_freq_t)

            if self.seq_p_group is not None:
                world_size = dist.get_world_size(self.seq_p_group)
                cur_rank = dist.get_rank(self.seq_p_group)
                seq_len = cos_t_cond.shape[1]
                padding_size = (world_size - (seq_len % world_size)) % world_size

                def _pad_and_chunk(t):
                    if padding_size > 0:
                        t = F.pad(t, (0, 0, 0, padding_size))
                    return torch.chunk(t, world_size, dim=1)[cur_rank]

                cos_t_cond = _pad_and_chunk(cos_t_cond)
                sin_t_cond = _pad_and_chunk(sin_t_cond)
                cos_h_cond = _pad_and_chunk(cos_h_cond)
                sin_h_cond = _pad_and_chunk(sin_h_cond)
                cos_w_cond = _pad_and_chunk(cos_w_cond)
                sin_w_cond = _pad_and_chunk(sin_w_cond)
                if self.enable_cfg:
                    cos_t_uncond = _pad_and_chunk(cos_t_uncond)
                    sin_t_uncond = _pad_and_chunk(sin_t_uncond)
                    cos_h_uncond = _pad_and_chunk(cos_h_uncond)
                    sin_h_uncond = _pad_and_chunk(sin_h_uncond)
                    cos_w_uncond = _pad_and_chunk(cos_w_uncond)
                    sin_w_uncond = _pad_and_chunk(sin_w_uncond)

                if self.full_uncond_kv is not None:
                    cos_t_full = _pad_and_chunk(cos_t_full)
                    sin_t_full = _pad_and_chunk(sin_t_full)

            llm_config = self.config["llm_config"]
            num_loops = self.input_info.num_loops
            layers = generation_layers(llm_config, num_loops)
            effective_loops = llm_config.get("num_loops", 1) if num_loops is None else num_loops
            logger.info(f"Neo generation request: num_loops={effective_loops}, layer_calls={len(layers)}")
            return {
                "generation_layers": layers,
                "image_guidance_scale": self.image_guidance_scale,
                "fully_unconditioned": (
                    {
                        "past_key_values_uncond": self.full_uncond_kv,
                        "generation_layers": layers,
                        "cos_sin_uncond": (cos_t_full, sin_t_full, cos_h_cond, sin_h_cond, cos_w_cond, sin_w_cond),
                    }
                    if self.full_uncond_kv is not None
                    else None
                ),
                "past_key_values_cond": self.past_key_values_cond,
                "past_key_values_uncond": self.past_key_values_uncond,
                "cos_sin_cond": (cos_t_cond, sin_t_cond, cos_h_cond, sin_h_cond, cos_w_cond, sin_w_cond),
                "cos_sin_uncond": (cos_t_uncond, sin_t_uncond, cos_h_uncond, sin_h_uncond, cos_w_uncond, sin_w_uncond) if self.enable_cfg else None,
            }

    def get_latent_shape_with_target_hw(self):
        target_height = self.input_info.size[0] if self.input_info.size and len(self.input_info.size) == 2 else get_input_value(self.config, "size")[0]
        target_width = self.input_info.size[1] if self.input_info.size and len(self.input_info.size) == 2 else get_input_value(self.config, "size")[1]
        latent_shape = [1, 3, target_height, target_width]
        return latent_shape

    def run_pipeline(self, input_info):
        self.input_info = input_info
        try:
            self.inputs = self.run_input_encoder()
            return self.run_main()
        finally:
            self.clear_kvcache()

    def load_kvcache(self, to_x2v_cond_kv_path, to_x2v_uncond_kv_path=None):
        cfg_p_rank = self._get_cfg_p_rank()
        if cfg_p_rank != 1:  # rank 0 只做 cond，无需加载 uncond
            self.past_key_values_cond = torch.load(to_x2v_cond_kv_path, map_location="cpu").transpose(2, 3).to(AI_DEVICE)
            logger.info(f"KV cache cond shape: {self.past_key_values_cond.shape}")
        if self.enable_cfg and cfg_p_rank != 0:  # rank 1 只做 uncond，无需加载 cond
            self.past_key_values_uncond = torch.load(to_x2v_uncond_kv_path, map_location="cpu").transpose(2, 3).to(AI_DEVICE)
            logger.info(f"KV cache uncond shape: {self.past_key_values_uncond.shape}")

    def set_inference_params(self, index_offset_cond, index_offset_uncond=None, cfg_interval=(-1, 2), cfg_scale=4.0, cfg_norm="global", timestep_shift=3.0, output_format="jpeg"):
        self.index_offset_cond = index_offset_cond
        self.index_offset_uncond = index_offset_uncond if self.enable_cfg else None
        self.output_format = output_format
        self.scheduler.timestep_shift = timestep_shift
        self.model.cfg_interval = cfg_interval
        self.model.cfg_scale = cfg_scale
        self.model.cfg_norm = cfg_norm

    def set_kvcache(
        self,
        to_x2v_cond_kv: torch.Tensor,
        to_x2v_uncond_kv: torch.Tensor = None,
        *,
        image_guidance_scale=None,
        full_uncond_kv=None,
        full_uncond_offset=None,
    ):
        if full_uncond_kv is not None and (not self.enable_cfg or self.config.get("cfg_parallel", False)):
            raise ValueError("Three-branch editing requires CFG enabled and a single CFG rank")
        self.image_guidance_scale = image_guidance_scale
        self.full_uncond_kv = full_uncond_kv.to(AI_DEVICE) if full_uncond_kv is not None else None
        self.full_uncond_offset = full_uncond_offset
        cfg_p_rank = self._get_cfg_p_rank()
        if cfg_p_rank != 1:
            self.past_key_values_cond = to_x2v_cond_kv.to(AI_DEVICE)
            logger.info(f"KV cache cond shape: {self.past_key_values_cond.shape}")
        if self.enable_cfg and cfg_p_rank != 0:
            self.past_key_values_uncond = to_x2v_uncond_kv.to(AI_DEVICE)
            logger.info(f"KV cache uncond shape: {self.past_key_values_uncond.shape}")

    def _get_cfg_p_rank(self):
        """返回当前进程在 cfg_p 组内的 rank；未开启 cfg_parallel 时返回 None（两份 kvcache 都需要加载）。"""
        if self.config.get("cfg_parallel", False):
            cfg_p_group = self.config["device_mesh"].get_group(mesh_dim="cfg_p")
            return dist.get_rank(cfg_p_group)
        return None

    def clear_kvcache(self):
        self.full_uncond_kv = None
        self.image_guidance_scale = None
        self.past_key_values_cond = None
        self.past_key_values_uncond = None
        self.inputs = {}
        self.model.transformer_infer.kv_cache.clear()

    def init_run(self):
        self.model.scheduler.prepare(seed=self.input_info.seed, latent_shape=self.input_info.latent_shape)

    def _run_infer_step(self, step_index: int, infer_steps: int) -> None:
        logger.info(f"==> step_index: {step_index + 1} / {infer_steps}")

        with ProfilingContext4DebugL1("step_pre"):
            self.scheduler.step_pre(step_index)

        with ProfilingContext4DebugL1("🚀 infer_main"):
            self.model.infer(self.inputs)

        with ProfilingContext4DebugL1("step_post"):
            self.scheduler.step_post()

    def run_main(self):
        self.init_run()
        infer_steps = self.model.scheduler.infer_steps
        infer = self.model.transformer_infer
        at = infer.fi_moe_autotune
        start_step = 0

        if at.cache_rebuild_needed():
            logger.info("Flashinfer MoE autotune: cache rebuild required; profiling on step 1 only, then cache-only for remaining steps")
            with at.session(tune_mode=True):
                self._run_infer_step(0, infer_steps)
            start_step = 1

        with at.session(tune_mode=False):
            for step_index in range(start_step, infer_steps):
                self._run_infer_step(step_index, infer_steps)

        if self.config.get("save_result_for_debug", True):
            gen_result = self.process_images_after_vae_decoder_for_debug()
        else:
            gen_result = self.process_images_after_vae_decoder()
        return gen_result

    def process_images_after_vae_decoder(self):
        image = self._denorm(self.scheduler.image_prediction.float())
        image = (image.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu()
        # CHW -> HWC
        image = image[0].permute(1, 2, 0).numpy()
        pil_image = Image.fromarray(image)

        buffer = io.BytesIO()

        output_format = self.output_format.lower() or "jpeg"
        if output_format in ("jpg", "jpeg"):
            pil_image.save(buffer, format="JPEG")
        elif output_format == "png":
            pil_image.save(buffer, format="PNG")
        elif output_format == "webp":
            pil_image.save(buffer, format="WEBP")
        else:
            raise ValueError(f"Unsupported output format: {output_format}")

        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def process_images_after_vae_decoder_for_debug(self):
        if is_main_process() and self.input_info.save_result_path:
            method = self.config.get("save_image_method", "opencv")
            path = self.input_info.save_result_path
            with no_sync_profiling(), ProfilingContext4DebugL1(f"Save Image ({method}): {path}", time_unit="ms"):
                image = self._denorm(self.scheduler.image_prediction.float())
                pixels = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                grid_image = Image.fromarray(pixels)
                image = grid_image if method == "pil" else cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                save_image(image, path, method)
            logger.info(f"✅ Image saved successfully to: {self.input_info.save_result_path} ✅")
            return grid_image
        image = self._denorm(self.scheduler.image_prediction.float())
        image = (image.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        grid_image = Image.fromarray(image[0])
        return grid_image

    def _denorm(self, x: torch.Tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]):
        """
        x: [B,3,H,W] normalized ((img-mean)/std). returns [0,1] clamped.
        """
        mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return (x * std + mean).clamp(0, 1)

    def get_outputs(self, input_info, result):
        return super().get_outputs(input_info, {"image": result})
