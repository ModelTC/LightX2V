import torch.nn.functional as F

from lightx2v.models.networks.kandinsky_s2v.infer.utils import layer_norm


class KandinskyS2VPostInfer:
    def __init__(self, config):
        self.patch_size = tuple(config["patch_size"])

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def infer(self, weights, visual, pre_infer_out):
        """Noisy tokens ``[T*h*w, model_dim]`` -> velocity or pi-Flow grid ``[T, H, W, out_visual_dim]``."""
        shift, scale = weights.modulation.apply(F.silu(pre_infer_out.time_embed)).chunk(2, dim=-1)
        x = (layer_norm(visual) * (scale + 1.0) + shift).type_as(visual)
        x = weights.out_layer.apply(x)
        duration, height, width = pre_infer_out.visual_shape
        return x.view(duration, height, width, -1, *self.patch_size).permute(0, 4, 1, 5, 2, 6, 3).flatten(0, 1).flatten(1, 2).flatten(2, 3)
