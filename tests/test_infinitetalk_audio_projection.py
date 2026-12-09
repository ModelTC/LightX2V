import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def audio_method():
    source=Path(__file__).resolve().parents[1]/'lightx2v/models/networks/wan/infer/infinitetalk/transformer_infer.py'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WanInfiniteTalkTransformerInfer')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='infer_audio_cross_attn')
    scope={'torch':torch,'F':F,'GET_DTYPE':lambda:torch.float32,'dist':SimpleNamespace(get_rank=lambda _:0)}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),scope)
    return scope['infer_audio_cross_attn']


@pytest.mark.parametrize('layout',['flat','frames','heads'])
@pytest.mark.parametrize('sharded',[False,True])
def test_audio_projection_receives_flat_tokens_without_reordering(layout,sharded):
    expected=torch.arange(24,dtype=torch.float32).reshape(6,4)
    shapes={'flat':(6,4),'frames':(2,3,4),'heads':(2,3,2,2)}
    seen=[]
    def project(value):
        assert value.ndim==2, 'FP8 GEMM requires a token-by-feature matrix'
        seen.append(value.clone())
        return value*2
    phase=SimpleNamespace(norm_x=SimpleNamespace(apply=lambda x:x),q_linear=SimpleNamespace(apply=lambda x:x),
        kv_linear=SimpleNamespace(apply=lambda x:torch.cat([x,x],dim=-1)),
        audio_attn=SimpleNamespace(apply=lambda **_:expected.reshape(shapes[layout])),proj=SimpleNamespace(apply=project))
    model=SimpleNamespace(config={'seq_parallel':sharded},audio_sp_mode='full',seq_p_group=None,num_heads=2,head_dim=2,
        audio_attn_cu_seqlens_q=None,audio_attn_cu_seqlens_kv=None)
    pre=SimpleNamespace(adapter_args={'audio_embedding':torch.ones(2,2,4),'human_num':1},grid_sizes=SimpleNamespace(tuple=(2,1,3)))
    output=audio_method()(model,phase,torch.ones(6,4),pre,None)
    torch.testing.assert_close(seen[0],expected)
    torch.testing.assert_close(output,expected*2)
