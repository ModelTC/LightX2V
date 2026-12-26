import torch
from jaxtyping import Num
from torch import Tensor

ValidScale = tuple[float, float] | Num[Tensor, "2 D"]


def scale_tensor(dat: Num[Tensor, "... D"], inp_scale: ValidScale, tgt_scale: ValidScale):
    dat = (dat - inp_scale[0]) / (inp_scale[1] - inp_scale[0])
    dat = dat * (tgt_scale[1] - tgt_scale[0]) + tgt_scale[0]
    return dat


def convert_data(data):
    return data.detach().float().cpu().numpy() if data.dtype in (torch.float16, torch.bfloat16) else data.detach().cpu().numpy()
