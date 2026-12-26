"""Native MiniMax-H3 network implementation."""

EDIT_MODELS = ("minimax_h3_animate", "minimax_h3_replace", "minimax_h3_subject_replace", "minimax_h3_remake")

H3_PROJECTION_SUFFIXES = (
    ".attn.to_q",
    ".attn.to_k",
    ".attn.to_v",
    # The runtime-only fused projection uses the same accumulation contract.
    ".attn.to_qkv",
    ".attn.to_out.0",
    ".ff.net.0.proj",
    ".ff.net.2",
)
