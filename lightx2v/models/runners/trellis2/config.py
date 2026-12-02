import os

from lightx2v.utils.set_config import merge_config


def platform_defaults():
    settings = dict(attn_type="flash_attn2", neighbor_map="sorted", sparse_conv_backend="flex_gemm", deform_conv_backend="original")
    overrides = {
        "cambricon_mlu": dict(attn_type="torch_sdpa", sparse_conv_backend="torch"),
        "metax_cuda": dict(attn_type="torch_sdpa", sparse_conv_backend="torch_cached", deform_conv_backend="torch_deform_fp32"),
        "ascend_npu": dict(attn_type="torch_sdpa", sparse_conv_backend="torch", deform_conv_backend="torch_deform_fp32"),
    }
    settings.update(overrides.get(os.getenv("PLATFORM", "cuda"), {}))
    return settings


def load_config(deployment_config):
    return merge_config(platform_defaults(), deployment_config | {"task": deployment_config.get("task") or "i23d"})
