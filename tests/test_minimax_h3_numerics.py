"""Reject invalid model predictions before they become successful black MP4s."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def infer_method():
    source=Path(__file__).resolve().parents[1]/'lightx2v/models/networks/minimax_h3/model.py'
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MiniMaxH3Model')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='infer')
    scope={'torch':torch}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),scope)
    return scope['infer']


@pytest.mark.parametrize('kind',['video','audio'])
@pytest.mark.parametrize('bad',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_prediction_is_not_published(kind,bad):
    output=SimpleNamespace(video=torch.ones(3),audio=torch.ones(3))
    getattr(output,kind)[1]=bad
    scheduler=SimpleNamespace(step_index=0,infer_steps=29,video_noise_pred='old-video',audio_noise_pred='old-audio')
    model=SimpleNamespace(block_offload=False,prepost_resident=False,scheduler=scheduler,_infer_cond_uncond=lambda *a,**kw:output)
    with pytest.raises(FloatingPointError,match='non-finite '+kind):infer_method()(model,{})
    assert scheduler.video_noise_pred=='old-video' and scheduler.audio_noise_pred=='old-audio'


def test_finite_prediction_is_published_without_clamping():
    output=SimpleNamespace(video=torch.tensor([-2.,0.,3.]),audio=torch.tensor([5.,-7.,0.]))
    scheduler=SimpleNamespace(step_index=0,infer_steps=29)
    model=SimpleNamespace(block_offload=False,prepost_resident=False,scheduler=scheduler,_infer_cond_uncond=lambda *a,**kw:output)
    infer_method()(model,{})
    assert scheduler.video_noise_pred is output.video and scheduler.audio_noise_pred is output.audio
