from dataclasses import dataclass

import torch

from lightx2v.models.networks.wan.infer.pre_infer import WanPreInfer
from lightx2v.models.networks.wan.infer.self_forcing.pre_infer import WanSFPreInfer
from lightx2v.models.networks.wan.infer.self_forcing.pre_infer import sinusoidal_embedding_1d as sf_sinusoidal_embedding_1d
from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE

from ..module_io import GridOutput, WanPreInferModuleOutput
from ..utils import sinusoidal_embedding_1d


class WanAudioPreInfer(WanPreInfer):
    def __init__(self, config):
        super().__init__(config)
        if self.task in ["rs2v"]:
            self.freqs = torch.cat(
                [
                    self.neg_temporal_rope_params(1024, self.head_size - 4 * (self.head_size // 6)),
                    self.neg_temporal_rope_params(1024, 2 * (self.head_size // 6)),
                    self.neg_temporal_rope_params(1024, 2 * (self.head_size // 6)),
                ],
                dim=1,
            ).to(torch.device(AI_DEVICE))

    def neg_temporal_rope_params(self, max_seq_len, dim, theta=10000):
        assert dim % 2 == 0
        freqs = torch.outer(
            torch.arange(-1, max_seq_len),
            1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float32).div(dim)),
        )
        freqs = torch.polar(torch.ones_like(freqs), freqs)
        return freqs

    def init_rope_param(self, grid_sizes, valid_latent_num=None, ref_latent_num=None, prev_latent_num=None):
        freqs = self.freqs.clone()  # self.freqs init param can not be changed
        if self.task in ["rs2v"]:
            # using neg temporal rope
            # set ref_latent index temporal to zero
            s = valid_latent_num + 1  ## neg temporal start from -1
            e = s + ref_latent_num
            freqs[s:e, : self.rope_t_dim] = 0
            # move neg temporal to prve_latent index
            if prev_latent_num != 0:
                s = e
                e = s + prev_latent_num
                freqs[s:e, : self.rope_t_dim] = freqs[0:1, : self.rope_t_dim]
            # Cut out neg temporal
            freqs = freqs[1:, :]
            # init rope
            cos_sin = self.prepare_cos_sin(grid_sizes, freqs)
        else:
            freqs[valid_latent_num:, : self.rope_t_dim] = 0  # set ref_latent index temporal to zero
            cos_sin = self.prepare_cos_sin(grid_sizes, freqs)

        return cos_sin

    @torch.no_grad()
    def infer(self, weights, inputs):
        infer_condition, latents, timestep_input = self.scheduler.infer_condition, self.scheduler.latents, self.scheduler.timestep_input
        prev_latents = inputs["previmg_encoder_output"]["prev_latents"]
        hidden_states = latents
        if self.task != "rs2v":
            prev_mask = inputs["previmg_encoder_output"]["prev_mask"]
            hidden_states = torch.cat([hidden_states, prev_mask, prev_latents], dim=0)

        x = hidden_states
        t = timestep_input

        if infer_condition:
            context = inputs["text_encoder_output"]["context"]
        else:
            context = inputs["text_encoder_output"]["context_null"]

        clip_fea = inputs["image_encoder_output"]["clip_encoder_out"]
        ref_image_encoder = inputs["image_encoder_output"]["vae_encoder_out"].to(latents.dtype)

        num_channels, _, height, width = x.shape
        ref_num_channels, ref_num_frames, _, _ = ref_image_encoder.shape

        if ref_num_channels != num_channels:
            zero_padding = torch.zeros(
                (num_channels - ref_num_channels, ref_num_frames, height, width),
                dtype=latents.dtype,
                device=latents.device,
            )
            ref_image_encoder = torch.concat([ref_image_encoder, zero_padding], dim=0)

        if self.task in ["rs2v"]:
            if prev_latents is not None:
                nchannels, nframes, _, _ = prev_latents.shape
                prev_latents = prev_latents.to(latents.dtype)
                if nchannels != num_channels:
                    zero_padding = torch.zeros(
                        (num_channels - nchannels, nframes, height, width),
                        dtype=latents.dtype,
                        device=latents.device,
                    )
                    prev_latents = torch.concat([prev_latents, zero_padding], dim=0)

            if prev_latents is not None:
                x = weights.cont_patch_embedding.apply(x.unsqueeze(0))
            else:
                x = weights.patch_embedding.apply(x.unsqueeze(0))
            valid_latent_num, grid_sizes_h, grid_sizes_w = x.shape[2:]
            x = x.flatten(2).transpose(1, 2).contiguous()
            valid_token_len = x.size(1)

            ref_image_encoder = weights.ref_patch_embedding.apply(ref_image_encoder.unsqueeze(0))
            ref_latent_num = ref_image_encoder.shape[0]
            ref_image_encoder = ref_image_encoder.flatten(2).transpose(1, 2).contiguous()

            # reference state embedding
            state_ids = torch.zeros(ref_image_encoder.shape[1], dtype=torch.long, device=ref_image_encoder.device)
            state_ids.fill_(inputs["ref_state"])
            state_emb = weights.state_embedding.apply(state_ids).contiguous()
            ref_image_encoder = ref_image_encoder + state_emb
            x = torch.cat([x, ref_image_encoder], dim=1)

            if prev_latents is not None:
                prev_latents = weights.prev_patch_embedding.apply(prev_latents.unsqueeze(0))
                prev_latent_num = prev_latents.shape[0]
                prev_latents = prev_latents.flatten(2).transpose(1, 2).contiguous()
                x = torch.cat([x, prev_latents], dim=1)
            else:
                prev_latent_num = 0
        else:
            y = ref_image_encoder
            # embeddings
            x = weights.patch_embedding.apply(x.unsqueeze(0))
            valid_latent_num, grid_sizes_h, grid_sizes_w = x.shape[2:]
            x = x.flatten(2).transpose(1, 2).contiguous()
            valid_token_len = x.size(1)

            y = weights.patch_embedding.apply(y.unsqueeze(0))
            y = y.flatten(2).transpose(1, 2).contiguous()
            if not self.config.get("f2v_process", False):
                x = torch.cat([x, y], dim=1)

        grid_sizes_t = x.shape[1] // (grid_sizes_h * grid_sizes_w)

        person_mask_latens = inputs["person_mask_latens"]
        if person_mask_latens is not None:
            person_mask_latens = person_mask_latens.expand(-1, grid_sizes_t, -1, -1)
            person_mask_latens = person_mask_latens.reshape(person_mask_latens.shape[0], -1)

        embed = sinusoidal_embedding_1d(self.freq_dim, t.flatten())
        if self.sensitive_layer_dtype != self.infer_dtype:
            embed = weights.time_embedding_0.apply(embed.to(self.sensitive_layer_dtype))
        else:
            embed = weights.time_embedding_0.apply(embed)
        embed = torch.nn.functional.silu(embed)

        embed = weights.time_embedding_2.apply(embed)
        embed0 = torch.nn.functional.silu(embed)
        embed0 = weights.time_projection_1.apply(embed0).unflatten(1, (6, self.dim))

        # text embeddings
        if self.sensitive_layer_dtype != self.infer_dtype:
            out = weights.text_embedding_0.apply(context.squeeze(0).to(self.sensitive_layer_dtype))
        else:
            out = weights.text_embedding_0.apply(context.squeeze(0))
        out = torch.nn.functional.gelu(out, approximate="tanh")
        context = weights.text_embedding_2.apply(out)
        if self.clean_cuda_cache:
            del out
            torch.cuda.empty_cache()

        if self.task in ["i2v", "s2v", "rs2v"] and self.config.get("use_image_encoder", True):
            context_clip = weights.proj_0.apply(clip_fea)
            if self.clean_cuda_cache:
                del clip_fea
                torch.cuda.empty_cache()
            context_clip = weights.proj_1.apply(context_clip)
            context_clip = torch.nn.functional.gelu(context_clip, approximate="none")
            context_clip = weights.proj_3.apply(context_clip)
            context_clip = weights.proj_4.apply(context_clip)
            if self.clean_cuda_cache:
                torch.cuda.empty_cache()
            context = torch.concat([context_clip, context], dim=0)

        if self.clean_cuda_cache:
            if self.config.get("use_image_encoder", True):
                del context_clip
            torch.cuda.empty_cache()

        grid_sizes = GridOutput(tensor=torch.tensor([[grid_sizes_t, grid_sizes_h, grid_sizes_w]], dtype=torch.int32, device=x.device), tuple=(grid_sizes_t, grid_sizes_h, grid_sizes_w))

        if self.cos_sin is None or self.grid_sizes != grid_sizes.tuple:
            self.grid_sizes = grid_sizes.tuple
            if self.task in ["rs2v"]:
                cos_sin = self.init_rope_param(grid_sizes.tuple, valid_latent_num, ref_latent_num, prev_latent_num)
            else:
                cos_sin = self.init_rope_param(grid_sizes.tuple, valid_latent_num)
            self.cos_sin = self.prepare_rope_cache(cos_sin)

        return WanPreInferModuleOutput(
            embed=embed,
            grid_sizes=grid_sizes,
            x=x.squeeze(0),
            embed0=embed0.squeeze(0),
            context=context,
            cos_sin=self.cos_sin,
            valid_token_len=valid_token_len,
            valid_latent_num=valid_latent_num,
            adapter_args={"audio_encoder_output": inputs["audio_encoder_output"], "person_mask_latens": person_mask_latens},
        )


@dataclass
class WanAudioARPreInferModuleOutput(WanPreInferModuleOutput):
    seq_lens: torch.Tensor | None = None
    freqs: torch.Tensor | None = None


class WanAudioARPreInfer(WanSFPreInfer):
    @torch.no_grad()
    def infer(self, weights, inputs, kv_start=0, kv_end=0):
        t = self.scheduler.timestep_input
        is_ref_prefill = bool(inputs.get("_ar_ref_prefill", False))

        if self.scheduler.infer_condition:
            context = inputs["text_encoder_output"]["context"]
        else:
            context = inputs["text_encoder_output"]["context_null"]

        if is_ref_prefill:
            ref_image_encoder = inputs["image_encoder_output"]["vae_encoder_out"].to(self.infer_dtype)
            if hasattr(weights, "ref_patch_embedding"):
                x = weights.ref_patch_embedding.apply(ref_image_encoder.unsqueeze(0))
            else:
                x = weights.patch_embedding.apply(ref_image_encoder.unsqueeze(0))
            grid_sizes_t, grid_sizes_h, grid_sizes_w = x.shape[2:]
            valid_latent_num = grid_sizes_t
            x = x.flatten(2).transpose(1, 2).contiguous()
            if hasattr(weights, "state_embedding"):
                state_ids = torch.zeros(x.shape[1], dtype=torch.long, device=x.device)
                state_ids.fill_(inputs.get("ref_state", self.config.get("ref_state", 0)))
                x = x + weights.state_embedding.apply(state_ids).contiguous()
        else:
            x = self.scheduler.latents
            x = weights.patch_embedding.apply(x.unsqueeze(0).to(GET_DTYPE()))
            grid_sizes_t, grid_sizes_h, grid_sizes_w = x.shape[2:]
            valid_latent_num = grid_sizes_t
            x = x.flatten(2).transpose(1, 2).contiguous()

        seq_lens = torch.tensor(x.size(1), dtype=torch.int32).unsqueeze(0)
        valid_token_len = x.size(1)

        embed_tmp = sf_sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x)
        embed = self.time_embedding(weights, embed_tmp)
        embed0 = self.time_projection(weights, embed)

        if self.sensitive_layer_dtype != self.infer_dtype:
            out = weights.text_embedding_0.apply(context.squeeze(0).to(self.sensitive_layer_dtype))
        else:
            out = weights.text_embedding_0.apply(context.squeeze(0))
        out = torch.nn.functional.gelu(out, approximate="tanh")
        context = weights.text_embedding_2.apply(out)
        if self.clean_cuda_cache:
            del out
            torch.cuda.empty_cache()

        if self.task in ["i2v", "s2v", "rs2v"] and self.config.get("use_image_encoder", True):
            clip_fea = inputs["image_encoder_output"]["clip_encoder_out"]
            context_clip = weights.proj_0.apply(clip_fea)
            if self.clean_cuda_cache:
                del clip_fea
                torch.cuda.empty_cache()
            context_clip = weights.proj_1.apply(context_clip)
            context_clip = torch.nn.functional.gelu(context_clip, approximate="none")
            context_clip = weights.proj_3.apply(context_clip)
            context_clip = weights.proj_4.apply(context_clip)
            context = torch.concat([context_clip, context], dim=0)
            if self.clean_cuda_cache:
                del context_clip
                torch.cuda.empty_cache()

        grid_sizes = GridOutput(
            tensor=torch.tensor([[grid_sizes_t, grid_sizes_h, grid_sizes_w]], dtype=torch.int32, device=x.device),
            tuple=(grid_sizes_t, grid_sizes_h, grid_sizes_w),
        )
        if self.cos_sin is None or self.grid_sizes != grid_sizes.tuple:
            freqs = self.freqs.clone()
            self.grid_sizes = grid_sizes.tuple
            self.cos_sin = self.prepare_rope_cache(self.prepare_cos_sin(grid_sizes.tuple, freqs))

        audio_encoder_output = inputs.get("audio_encoder_output")
        if audio_encoder_output is not None and not is_ref_prefill:
            if inputs.get("audio_encoder_output_is_chunk", False):
                if audio_encoder_output.shape[1] < grid_sizes_t:
                    raise ValueError(f"stream audio feature is too short: got {audio_encoder_output.shape[1]}, need {grid_sizes_t}")
                audio_encoder_output = audio_encoder_output[:, :grid_sizes_t]
            else:
                segment_idx = self.scheduler.seg_index
                chunk_size = self.scheduler.chunk_size
                audio_encoder_output = audio_encoder_output[:, segment_idx * chunk_size : segment_idx * chunk_size + grid_sizes_t]
        elif is_ref_prefill:
            audio_encoder_output = None

        person_mask_latens = inputs.get("person_mask_latens")
        if person_mask_latens is not None and not is_ref_prefill:
            person_mask_latens = person_mask_latens.expand(-1, grid_sizes_t, -1, -1)
            person_mask_latens = person_mask_latens.reshape(person_mask_latens.shape[0], -1)
        else:
            person_mask_latens = None

        return WanAudioARPreInferModuleOutput(
            seq_lens=seq_lens,
            freqs=self.freqs,
            embed=embed,
            grid_sizes=grid_sizes,
            x=x.squeeze(0),
            embed0=embed0.squeeze(0),
            context=context,
            cos_sin=self.cos_sin,
            valid_token_len=valid_token_len,
            valid_latent_num=valid_latent_num,
            adapter_args={
                "audio_encoder_output": audio_encoder_output,
                "person_mask_latens": person_mask_latens,
                "is_ref_prefill": is_ref_prefill,
            },
        )
