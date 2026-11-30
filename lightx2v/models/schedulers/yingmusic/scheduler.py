"""Upstream forward Euler and complete conditional/null style-residual branches."""

import torch
import torch.distributed as dist


class YingMusicScheduler:
    def sample(self, model, condition, prompt, style, style_residual, steps, cfg, generator, check_stop, initial_noise=None):
        shape = (condition.shape[0], prompt.shape[1], condition.shape[1])
        x = torch.randn(shape, device=condition.device, generator=generator) if initial_noise is None else initial_noise.clone()
        if x.shape != shape:
            raise ValueError("Initial noise shape does not match the condition")
        if model.tp_size > 1:
            dist.broadcast(x, src=0, group=model.tp_group)
        prefix = prompt.shape[-1]
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prefix] = prompt
        x[..., :prefix] = 0
        times = torch.linspace(0, 1, steps + 1, device=x.device)
        t = times[0]
        lengths = torch.tensor([condition.shape[1]], device=x.device)
        if cfg > 0:
            prompts, styles, conditions, residuals = [torch.cat((v, torch.zeros_like(v))) for v in (prompt_x, style, condition, style_residual)]
        for i in range(steps):
            check_stop()
            if cfg > 0:
                positive, negative = model.infer(torch.cat((x, x)), prompts, lengths, t.expand(2), styles, conditions, residuals).chunk(2)
                velocity = (1 + cfg) * positive - cfg * negative
            else:
                velocity = model.infer(x, prompt_x, lengths, t[None], style, condition, style_residual)
            dt = times[i + 1] - times[i]
            x = x + dt * velocity
            t = t + dt
            x[..., :prefix] = 0
        return x[..., prefix:]

    def clear(self):
        """DefaultRunner cancellation hook; all sampling state is request-local."""
