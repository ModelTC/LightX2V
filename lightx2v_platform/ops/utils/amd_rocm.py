import sys

import torch
import torch.nn.functional as F

from lightx2v_platform.base.global_var import PLATFORM


def is_windows_gfx1151(device):
    if PLATFORM != "amd_rocm" or sys.platform != "win32" or device.type != "cuda":
        return False
    return torch.cuda.get_device_properties(device).gcnArchName.partition(":")[0] == "gfx1151"


def prefer_head_major_sdpa(hidden_states):
    # On 8060S the extra cost of strided concatenation outweighs the gain on short sequences.
    return is_windows_gfx1151(hidden_states.device) and hidden_states.dtype == torch.bfloat16 and hidden_states.size(0) >= 3072 and torch.backends.cuda.flash_sdp_enabled()


def project_patches(pixels, weight, bias):
    # Groups of up to 128 patches matched SlowDilated3d on gfx1151. Larger BF16 GEMMs rounded differently.
    matrix = weight.flatten(1)
    rows = [F.linear(batch, matrix, bias) for batch in pixels.flatten(1).split(128)]
    return torch.cat(rows).view(pixels.size(0), weight.size(0), 1, 1, 1)
