"""Native YingMusic DiT using LightX2V operators, TP and compiled block dispatch."""

import torch
import torch.nn.functional as F

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.seedvc.transformer_infer import SeedVCTransformerInfer, adaptive_norm
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE

from .checkpoint import load_checkpoint, merge_adapter
from .length_regulator import LengthRegulator
from .weights import RMS, YingMusicBlock, YingMusicOffload, linear


class YingMusicModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, torch.device("cpu"))
        self.device = device
        self.compute_dtype = GET_DTYPE()
        if self.compute_dtype not in (torch.float16, torch.float32):
            raise ValueError("YingMusic supports DTYPE=FP16 or FP32; use FP16 and SENSITIVE_LAYER_DTYPE=FP32 for upstream parity")
        self.params = config["architecture"]["model_params"]
        self.dit = self.params["DiT"]
        checkpoint = config["dit_original_ckpt"]
        states = load_checkpoint(checkpoint)
        self.lora = None
        if config.get("lora_configs", []):
            adapter = config["lora_configs"][0]
            self.lora = merge_adapter(states, checkpoint, adapter["path"], adapter["strength"])
        state = {k.removeprefix("estimator."): v for k, v in states["cfm"].items()}
        self.regulator = LengthRegulator(states["length_regulator"], self.params["length_regulator"], device)

        def make(index, destination):
            return YingMusicBlock(index, state, self.dit, destination, self.tp_size, self.tp_rank, self.tp_group)

        self.blocks = [make(i, torch.device("cpu") if self.cpu_offload else device) for i in range(self.dit["depth"])]
        self.offload = YingMusicOffload(self.blocks, make, device) if self.cpu_offload else None
        self._init_infer()
        names = ["cond_projection", "cond_x_merge_linear", "t_embedder.mlp.0", "t_embedder.mlp.2", "transformer.norm.project_layer", "final_mlp.0", "final_mlp.2"]
        self.projections = {k: linear(k, state, device) for k in names}
        self.final_norm = RMS(state["transformer.norm.norm.weight"].to(device))
        self.time_freq = state["t_embedder.freqs"].to(device)
        freq = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
        angles = torch.outer(torch.arange(16384), freq)
        values = torch.polar(torch.ones_like(angles), angles)
        self.rope = torch.stack((values.real, values.imag), -1).to(device)
        self.weight_tensors = {k: len(v) for k, v in states.items()}

    def _init_infer_class(self):
        return SeedVCTransformerInfer

    def _init_infer(self):
        self.transformer_infer = SeedVCTransformerInfer(self.config)

    def _seq_parallel_pre_process(self, x):
        return x

    def _seq_parallel_post_process(self, x):
        return x

    def _infer_cond_uncond(self, inputs, infer_condition=True):
        return self.infer(**inputs)

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler
        self.transformer_infer.set_scheduler(scheduler)

    def proj(self, name, x):
        return self.projections[name].apply(x)

    def infer(self, x, prompt, lengths, t, style, condition, style_residual):
        with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype, enabled=self.compute_dtype == torch.float16):
            angles = 1000 * t[:, None].float() * self.time_freq[None]
            embedding = self.proj("t_embedder.mlp.2", F.silu(self.proj("t_embedder.mlp.0", torch.cat((angles.cos(), angles.sin()), -1))))
            timbre = style[:, None, :].repeat(1, x.shape[-1], 1) + style_residual
            h = self.proj("cond_x_merge_linear", torch.cat((x.transpose(1, 2), prompt.transpose(1, 2), self.proj("cond_projection", condition), timbre), -1))
            mask = (torch.arange(h.shape[1], device=self.device)[None] < lengths[:, None])[:, None, None, :]
            skips = []
            for i, block in self.offload.iterate() if self.offload else enumerate(self.blocks):
                skip = skips.pop() if i > 8 else None
                h = self.transformer_infer.infer(i, block, h, embedding[:, None], self.rope[: h.shape[1]], mask, skip)
                if i < 8:
                    skips.append(h)
            h = adaptive_norm(h, embedding[:, None], self.final_norm, self.projections["transformer.norm.project_layer"])
            return self.proj("final_mlp.2", F.silu(self.proj("final_mlp.0", h))).transpose(1, 2)

    def runtime_stats(self):
        stats = {
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "local_heads": 12 // self.tp_size,
            "blocks_executed": self.transformer_infer.blocks_executed,
            "offload_transfers": self.offload.transfer_count if self.offload else 0,
            "offload_bytes": self.offload.transfer_bytes if self.offload else 0,
            "dtype": str(self.compute_dtype),
            "sensitive_dtype": str(GET_SENSITIVE_DTYPE()),
            "attention": "torch_sdpa",
            "strict_weight_tensors": self.weight_tensors,
        }
        if self.lora is not None:
            stats["lora"] = self.lora
        return stats

    def close(self):
        if self.offload is not None:
            self.offload.close()
        self.blocks.clear()
        self.projections.clear()
        self.regulator = self.rope = self.final_norm = None
        self.transformer_infer.compiled_blocks.clear()
