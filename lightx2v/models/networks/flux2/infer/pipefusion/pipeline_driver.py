"""Sync/Async pipeline driver for Flux2 PipeFusion.

Orchestrates the denoising loop across pipeline stages:
- **Sync pipeline** (warmup): each timestep, all stages process the full latent
  sequentially (stage 0 -> stage 1 -> ... -> last stage).
- **Async pipeline** (main loop): each timestep, the latent is split into
  patches; stages process different patches concurrently, overlapping compute
  and P2P communication.
"""

import torch

from lightx2v.utils.envs import GET_DTYPE

from .pipeline_comm import PipelineComm
from .pipeline_state import get_pipeline_runtime_state, get_pp_group, is_pipeline_first_stage, is_pipeline_last_stage


class Flux2PipelineDriver:
    """Drives the PipeFusion denoising loop for Flux2."""

    def __init__(self, model):
        self.model = model
        self.inner_dim = model.transformer_infer.inner_dim
        self.state = get_pipeline_runtime_state()
        self.pp_comm = PipelineComm(get_pp_group())
        self._is_first = is_pipeline_first_stage()
        self._is_last = is_pipeline_last_stage()
        self._dtype = GET_DTYPE()

    # ==================================================================
    # Public entry point
    # ==================================================================

    def run_pipeline(self, latents, prompt_embeds, text_ids, latent_image_ids, timesteps, scheduler):
        """Run the full denoising loop with PipeFusion.

        Returns final latents on the last stage, ``None`` on other stages.
        """
        self.state.set_patch_layout(latents.shape[1])
        warmup_steps = self.state.warmup_steps

        latents = self._sync_pipeline(latents, prompt_embeds, text_ids, latent_image_ids, timesteps[:warmup_steps], scheduler)
        if len(timesteps) > warmup_steps:
            return self._async_pipeline(latents, prompt_embeds, text_ids, latent_image_ids, timesteps[warmup_steps:], scheduler)
        return latents if self._is_last else None

    # ==================================================================
    # Sync pipeline (warmup)
    # ==================================================================

    def _sync_pipeline(self, latents, prompt_embeds, text_ids, latent_image_ids, timesteps, scheduler):
        self.state.set_patched_mode(patch_mode=False)

        for step_idx in range(len(timesteps)):
            scheduler.step_index = step_idx
            scheduler.step_pre(step_idx)

            noise_pred = self._sync_pass(latents, prompt_embeds, text_ids, latent_image_ids)
            if self._is_last:
                scheduler.noise_pred = noise_pred
                scheduler.latents = latents
                scheduler.step_post()
                latents = scheduler.latents
                # Only the first stage needs the updated latents for the next step.
                self.pp_comm.pipeline_send(latents)
            elif self._is_first:
                latents = self.pp_comm.pipeline_recv(latents.shape, latents.dtype)

        return latents

    def _sync_pass(self, latents, prompt_embeds, text_ids, latent_image_ids):
        if self._is_first:
            hidden_states, enc_hidden = latents, prompt_embeds
        else:
            hidden_states = self.pp_comm.pipeline_recv((latent_image_ids.shape[-2], self.inner_dim), self._dtype)
            enc_hidden = self.pp_comm.pipeline_recv((prompt_embeds.shape[-2], self.inner_dim), self._dtype)

        result = self._run_backbone(hidden_states, enc_hidden, text_ids, latent_image_ids)
        if self._is_last:
            return result
        hidden_states, enc_hidden = result
        self.pp_comm.pipeline_send(hidden_states)
        self.pp_comm.pipeline_send(enc_hidden)

    # ==================================================================
    # Async pipeline (main loop)
    # ==================================================================

    def _async_pipeline(self, latents, prompt_embeds, text_ids, latent_image_ids, timesteps, scheduler):
        self.state.set_patched_mode(patch_mode=True)
        num_patch = self.state.num_pipeline_patch
        patch_token_nums = self.state.pp_patches_token_num
        # Raw latent channels (before x_embedder): rank=0 recv from last stage
        # gets raw latents [1, L, C_in]; other stages recv embedded [L, D]
        raw_channels = latents.shape[-1]

        # Split latents into patches (dim=1 for [B, L, C])
        if self._is_first or self._is_last:
            patch_latents = list(latents.split(patch_token_nums, dim=1))
        else:
            patch_latents = [None] * num_patch

        patch_latent_image_ids = [latent_image_ids[..., start:end, :] for start, end in self.state.pp_patches_token_start_end_idx_global]

        # Pre-allocate recv buffers and pre-post all receives
        # First stage: receives raw latents [1, L, C_in] from last stage (circular)
        # Non-first stages: receives embedded encoder + latent [L, D] from previous stage
        recv_timesteps = len(timesteps) - 1 if self._is_first else len(timesteps)
        for _ in range(recv_timesteps):
            if not self._is_first:
                self.pp_comm.add_pipeline_recv_task(
                    0,
                    "encoder_hidden_state",
                    shape=(prompt_embeds.shape[-2], self.inner_dim),
                    dtype=self._dtype,
                )
            for patch_idx in range(num_patch):
                # First stage (rank=0) receives raw latents [1, L, C_in] from
                # last stage; other stages receive embedded [L, D]
                if self._is_first:
                    latent_shape = (1, patch_token_nums[patch_idx], raw_channels)
                else:
                    latent_shape = (patch_token_nums[patch_idx], self.inner_dim)
                self.pp_comm.add_pipeline_recv_task(
                    patch_idx,
                    "latent",
                    shape=latent_shape,
                    dtype=self._dtype,
                )

        last_patch_latents = [None] * num_patch if self._is_last else None
        first_async_recv = True
        total_steps = len(timesteps)

        # Track pending isend requests to prevent tensor GC before send completes
        pending_isends = []

        for i, t in enumerate(timesteps):
            scheduler.step_index = i + self.state.warmup_steps
            scheduler.step_pre(scheduler.step_index)

            receive = not (self._is_first and i == 0)
            for patch_idx in range(num_patch):
                if self._is_last:
                    last_patch_latents[patch_idx] = patch_latents[patch_idx]

                # ---- 1. Receive current patch's data ----
                if receive:
                    if first_async_recv:
                        if not self._is_first and patch_idx == 0:
                            self.pp_comm.recv_next()
                        self.pp_comm.recv_next()
                        first_async_recv = False
                    if not self._is_first and patch_idx == 0:
                        last_encoder_hidden_states = self.pp_comm.get_pipeline_recv_data(0, "encoder_hidden_state")
                    patch_latents[patch_idx] = self.pp_comm.get_pipeline_recv_data(patch_idx, "latent")

                # ---- 2. Compute (default stream) ----
                # NOTE: encoder hidden states are only transferred once per
                # timestep (patch 0) and reused for every subsequent patch.
                # Flux double blocks update the text stream from the current
                # image patch, so patch k>0 text states are a stale-text
                # approximation — an intentional quality/memory trade-off.
                cur_enc = prompt_embeds if self._is_first else last_encoder_hidden_states
                result = self._run_backbone(patch_latents[patch_idx], cur_enc, text_ids, patch_latent_image_ids[patch_idx])

                # ---- 3. Send result (default stream, after compute) ----
                # Store isend request AND the actual contiguous send buffer to
                # prevent tensor GC before the send completes.
                if self._is_last:
                    noise_pred = result
                    scheduler.set_step_index(i + self.state.warmup_steps)
                    patch_latents[patch_idx] = scheduler.step_post_patch(noise_pred, last_patch_latents[patch_idx], t)
                    if i != total_steps - 1:
                        pending_isends.append(self.pp_comm.pipeline_isend(patch_latents[patch_idx]))
                else:
                    hidden_states, next_enc = result
                    if patch_idx == 0:
                        pending_isends.append(self.pp_comm.pipeline_isend(next_enc))
                    pending_isends.append(self.pp_comm.pipeline_isend(hidden_states))

                # ---- 4. Post next irecv (default stream — NCCL internal
                # stream handles the actual async transfer; no cross-stream
                # sync needed.) ----
                if receive:
                    is_last_patch = patch_idx == num_patch - 1
                    if not (i == total_steps - 1 and is_last_patch):
                        if not self._is_first and is_last_patch:
                            self.pp_comm.recv_next()
                        self.pp_comm.recv_next()

                # ---- 5. Wait for old isends (limit pending to prevent GC issues) ----
                while len(pending_isends) > num_patch * 2:
                    old_req, _ = pending_isends.pop(0)
                    old_req.wait()

                self.state.next_patch()

        # Wait for all remaining isends before returning
        for req, _ in pending_isends:
            req.wait()
        pending_isends.clear()

        if self._is_last:
            return torch.cat(patch_latents, dim=1)
        return None

    def _run_backbone(self, hidden_states, encoder_hidden_states, text_ids, image_ids):
        """Run one full sequence or patch, keeping image and text separate between stages."""
        pre_infer = self.model.pre_infer.infer if self._is_first else self.model.pre_infer.infer_partial
        inputs = pre_infer(
            weights=self.model.pre_weight,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            txt_ids=text_ids,
            img_ids=image_ids,
        )
        hidden_states, enc_hidden = self.model.transformer_infer.infer(self.model.transformer_weights, inputs)
        if self._is_last:
            return self.model.post_infer.infer(self.model.post_weight, hidden_states, inputs.timestep)
        return hidden_states, enc_hidden
