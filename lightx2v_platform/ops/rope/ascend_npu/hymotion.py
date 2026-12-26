from lightx2v_platform.ops.rope.rope_template import RopeTemplate
from lightx2v_platform.registry_factory import PLATFORM_ROPE_REGISTER


@PLATFORM_ROPE_REGISTER("hymotion_npu_rope")
class HYMotionNpuRope(RopeTemplate):
    """Keep the batch axis for HY-Motion's interleaved [B, S, H, D] rotation."""

    def apply(self, xq, xk, freqs):
        from torch_npu import npu_rotary_mul

        cos, sin = freqs
        return tuple(npu_rotary_mul(x.float(), cos[None, :, None, :], sin[None, :, None, :], rotary_mode="interleave").to(x.dtype) for x in (xq, xk))
