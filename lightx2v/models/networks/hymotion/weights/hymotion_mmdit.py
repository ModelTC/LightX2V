# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.

from torch import nn

from lightx2v.models.networks.worldmirror.models.layers.mlp import Mlp

from .bricks import ACTIVATIONS, QK_NORMS
from .encoders import FinalLayer, MLPEncoder, ModulateDiT, TimestepEmbeddingEncoder
from .positional_encoding import RotaryEmbedding
from .token_refiner import SingleTokenRefiner


class MMBaseBlock(nn.Module):
    def __init__(self, feat_dim: int, num_heads: int, mlp_ratio: float, rotary_emb: RotaryEmbedding):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = self.feat_dim // num_heads
        self.mlp_hidden_dim = int(self.feat_dim * mlp_ratio)
        self.rotary_emb = rotary_emb


class MMDoubleStreamBlock(MMBaseBlock):
    def __init__(
        self,
        feat_dim: int,
        num_heads: int,
        mlp_ratio: float,
        rotary_emb: RotaryEmbedding,
        mlp_act_type: str,
        qk_norm_type: str | None = None,
        qkv_bias: bool = False,
    ):
        super().__init__(feat_dim, num_heads, mlp_ratio, rotary_emb)
        self.motion_mod = ModulateDiT(self.feat_dim, factor=6, act_type="silu")
        self.motion_norm1 = nn.LayerNorm(self.feat_dim, elementwise_affine=False, eps=1e-06)
        motion_qkv_out_dim = self.feat_dim * 3
        self.motion_qkv = nn.Linear(self.feat_dim, motion_qkv_out_dim, bias=qkv_bias)
        self.motion_q_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.motion_k_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.motion_out_proj = nn.Linear(self.feat_dim, self.feat_dim, bias=qkv_bias)
        self.motion_norm2 = nn.LayerNorm(self.feat_dim, elementwise_affine=False, eps=1e-06)
        self.motion_mlp = Mlp(self.feat_dim, self.mlp_hidden_dim, act_layer=ACTIVATIONS[mlp_act_type], bias=True)
        self.text_mod = ModulateDiT(self.feat_dim, factor=6, act_type="silu")
        self.text_norm1 = nn.LayerNorm(self.feat_dim, elementwise_affine=False, eps=1e-06)
        text_qkv_out_dim = self.feat_dim * 3
        self.text_qkv = nn.Linear(self.feat_dim, text_qkv_out_dim, bias=qkv_bias)
        self.text_q_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.text_k_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.text_out_proj = nn.Linear(self.feat_dim, self.feat_dim, bias=qkv_bias)
        self.text_norm2 = nn.LayerNorm(self.feat_dim, elementwise_affine=False, eps=1e-06)
        self.text_mlp = Mlp(self.feat_dim, self.mlp_hidden_dim, act_layer=ACTIVATIONS[mlp_act_type], bias=True)


class MMSingleStreamBlock(MMBaseBlock):
    def __init__(
        self,
        feat_dim: int,
        num_heads: int,
        mlp_ratio: float,
        rotary_emb: RotaryEmbedding,
        mlp_act_type: str,
        qk_norm_type: str | None = None,
        qkv_bias: bool = False,
    ):
        super().__init__(feat_dim, num_heads, mlp_ratio, rotary_emb)
        self.modulation = ModulateDiT(self.feat_dim, factor=3, act_type="silu")
        self.norm = nn.LayerNorm(self.feat_dim, elementwise_affine=False, eps=1e-06)
        qkv_factor = 3
        self.linear1 = nn.Linear(self.feat_dim, self.feat_dim * qkv_factor + self.mlp_hidden_dim, bias=qkv_bias)
        self.linear2 = nn.Linear(self.feat_dim + self.mlp_hidden_dim, self.feat_dim, bias=qkv_bias)
        self.q_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.k_norm = QK_NORMS[qk_norm_type](self.head_dim, elementwise_affine=True, eps=1e-06)
        self.mlp_act = ACTIVATIONS[mlp_act_type]()


class HunyuanMotionMMDiT(nn.Module):
    def __init__(
        self,
        input_dim: int,
        feat_dim: int,
        output_dim: int | None = None,
        ctxt_input_dim: int = 4096,
        vtxt_input_dim: int = 256,
        text_refiner_cfg: dict | None = None,
        num_layers: int = 12,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        mlp_act_type: str = "gelu_tanh",
        qk_norm_type: str = "rms",
        qkv_bias: bool = True,
        dropout: float = 0.0,
        final_layer_cfg: dict | None = None,
        mask_mode: str | None = None,
        apply_rope_to_single_branch: bool = True,
        insert_start_token: bool = False,
        with_long_skip_connection: bool = False,
        time_factor: float = 1.0,
        narrowband_length: float = 2.0,
    ):
        super().__init__()
        if insert_start_token or with_long_skip_connection:
            raise ValueError("HY-Motion-1.0 has no start token or long skip connection")
        if num_layers % 3:
            raise ValueError("HY-Motion requires one double-stream block per two single-stream blocks")
        self.motion_input_dim = input_dim
        self.apply_rope_to_single_branch = apply_rope_to_single_branch
        self.mask_mode = mask_mode
        self.narrowband_length = narrowband_length * 30.0
        self.input_encoder = nn.Linear(in_features=input_dim, out_features=feat_dim)
        self.ctxt_encoder = nn.Linear(in_features=ctxt_input_dim, out_features=feat_dim)
        self.vtxt_encoder = MLPEncoder(in_dim=vtxt_input_dim, feat_dim=feat_dim, num_layers=2, act_type="silu")
        self.timestep_encoder = TimestepEmbeddingEncoder(embedding_dim=feat_dim, feat_dim=feat_dim, time_factor=time_factor)
        refiner = {"num_layers": 2, **(text_refiner_cfg or {})}
        self.text_refiner = SingleTokenRefiner(input_dim=feat_dim, feat_dim=feat_dim, num_heads=num_heads, **refiner)
        self.mm_double_blocks_layers = num_layers // 3
        block_args = dict(
            feat_dim=feat_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            rotary_emb=RotaryEmbedding(feat_dim // num_heads),
            mlp_act_type=mlp_act_type,
            qk_norm_type=qk_norm_type,
            qkv_bias=qkv_bias,
        )
        self.double_blocks = nn.ModuleList(MMDoubleStreamBlock(**block_args) for _ in range(self.mm_double_blocks_layers))
        self.single_blocks = nn.ModuleList(MMSingleStreamBlock(**block_args) for _ in range(num_layers - self.mm_double_blocks_layers))
        final = {"act_type": "silu", **(final_layer_cfg or {})}
        self.final_layer = FinalLayer(feat_dim=feat_dim, out_dim=output_dim or input_dim, **final)
