import os

from .npu_flash_attn import *
from .npu_rainfusion_attn import *

if os.getenv("LIGHTX2V_SDXL_ASCEND_BSH_ATTN") == "1":
    from .sdxl import SDXLBSHAttention  # noqa: F401
