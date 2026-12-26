"""Small deterministic CPU test for the native EP loader, Gloo Ulysses and streamed blocks.

Run from LightX2V with MAGI-2-main and LightX2V on PYTHONPATH.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from inference.common.magi2_config import Magi2Config, ModelConfig, MoEConfig
from inference.pipeline.data_proxy import References, Sequence
from safetensors.torch import save_file

from lightx2v.models.networks.magi2_dev.checkpoint import StreamedBlock, load_transformer
from lightx2v.models.networks.magi2_dev.transformer import install


def _run(cfg, model):
    gen = torch.Generator().manual_seed(59)
    seq = Sequence(
        cfg.evaluation_config.data_proxy_config,
        grid=(2, 3, 4),
        fps=25,
        stride=4,
        audio_len=6,
        text=torch.randn(5, 64, generator=gen).bfloat16(),
        refs=References(),
        device=torch.device("cpu"),
    )
    return seq.forward(model, torch.randn(48, 2, 3, 4, generator=gen), torch.tensor([0.9, 0.9]), torch.randn(6, 64, generator=gen), 0.75)


def _check(rank, world, cfg, reference):
    path = Path(cfg.evaluation_config.model_path)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=(path / "store").as_uri())
    try:
        model = load_transformer(cfg, torch.device("cpu"), 0)
        moe = model.block.layers[1].mlp.moe_mlp
        assert moe.W_down.shape[0] == 16 // world * 8
        model.block.layers[1] = StreamedBlock(model.block.layers[1], torch.device("cpu"))
        actual = _run(cfg, model)
        for out, ref in zip(actual, reference):
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        if rank == 0:
            print(f"world={world} max absolute errors:", [(x - y).abs().max().item() for x, y in zip(actual, reference)])
    finally:
        dist.destroy_process_group()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(59)
    native = install()
    cfg = Magi2Config(
        arch_config=ModelConfig(
            num_layers=3,
            hidden_size=128,
            intermediate_size=192,
            num_heads_q=16,
            num_heads_kv=8,
            head_dim=16,
            text_in_channels=64,
            mm_layers=[0, 2],
            moe_config=MoEConfig(
                num_experts=8,
                top_k=2,
                num_heads=16,
                moe_layers=[1],
                split_merge_intermediate_size=256,
                expert_intermediate_size=32,
                shared_expert_intermediate_size=32,
                modality_specific_expert_intermediate_size=32,
            ),
        )
    )
    with TemporaryDirectory() as directory:
        path = Path(directory)
        cfg.evaluation_config.model_path = directory
        model = native.Magi2Transformer(cfg.arch_config).eval().requires_grad_(False)
        for name, p in model.named_parameters():
            if "norm" in name:
                p.fill_(1)
            else:
                p.normal_(std=0.03)
        save_file(model.state_dict(), path / "model.safetensors")
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in model.state_dict()}}))
        ref = _run(cfg, model)
        for world in (2, 8):
            mp.start_processes(_check, args=(world, cfg, ref), nprocs=world, start_method="fork")


if __name__ == "__main__":
    main()
