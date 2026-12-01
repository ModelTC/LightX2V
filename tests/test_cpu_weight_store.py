import ctypes
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lightx2v.common.offload import cpu_weight_store
from lightx2v.common.offload.cpu_weight_store import _address, attach_checkpoint, open_cpu_shard, validate_cpu_weight_store
from lightx2v.common.offload.shared_pinned_arena import SysVSegment, SysVSharedMemoryError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux abstract sockets and SysV IPC")


def _wait_for_store(name, alive, timeout):
    deadline = time.monotonic() + timeout
    while alive() and time.monotonic() < deadline:
        with socket.socket(socket.AF_UNIX) as client:
            try:
                client.connect(_address(name))
                return
            except ConnectionRefusedError:
                time.sleep(0.05)
    pytest.fail(f"Test store {name} did not start")


@pytest.fixture
def store(tmp_path, request):
    dtype = getattr(request, "param", "bf16")
    name = uuid.uuid4().hex
    dit = tmp_path / "dit.safetensors"
    text = tmp_path / "text.pth"
    blob = tmp_path / "blob"
    save_file({"blocks.0.weight": torch.arange(6.0).reshape(2, 3), "bf16": torch.ones(1, dtype=torch.bfloat16)}, blob)
    dit.symlink_to(blob)
    torch.save({"embed.weight": torch.tensor([1.25])}, text)
    process = subprocess.Popen([sys.executable, "-m", "lightx2v.common.offload.cpu_weight_store", "--name", name, "--dtype", dtype, dit, text])
    try:
        _wait_for_store(name, lambda: process.poll() is None, 30)
        yield name, dit, text, process
    finally:
        process.kill()
        process.wait(timeout=10)


def _worker(name, path, result):
    attached = attach_checkpoint(name, path, torch.bfloat16, register_cuda=False)
    tensor = attached.tensors["blocks.0.weight"]
    result.send((os.getpid(), attached.arenas[0].shmid, tensor.dtype, tensor.tolist()))
    signal.pause()


def test_store_survives_worker_exit(store):
    name, dit, _, keeper = store
    context = multiprocessing.get_context("spawn")
    workers = []
    for _ in range(2):
        receive, send = context.Pipe(duplex=False)
        with receive, send:
            process = context.Process(target=_worker, args=(name, dit, send))
            process.start()
            try:
                assert receive.poll(30)
                workers.append(receive.recv())
            finally:
                process.kill()
                process.join(10)
                assert process.exitcode == -signal.SIGKILL
    first, second = workers
    assert first[0] != second[0]
    assert first[1:] == second[1:]
    assert first[2:] == (torch.bfloat16, [[0, 1, 2], [3, 4, 5]])
    keeper.kill()
    keeper.wait(timeout=10)
    with pytest.raises(SysVSharedMemoryError):
        SysVSegment.attach(first[1])


def _attach_before_preload(name, path, result):
    from loguru import logger

    logger.add(lambda message: result.send("waiting"), filter=lambda record: "Waiting for CPU weight store" in record["message"])
    checkpoint = attach_checkpoint(name, path, torch.bfloat16, register_cuda=False)
    result.send(checkpoint.tensors["weight"].tolist())


def test_worker_started_before_preload_resumes(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.tensor([7.0])}, path)
    name = uuid.uuid4().hex
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    with receive, send:
        worker = context.Process(target=_attach_before_preload, args=(name, path, send))
        worker.start()
        try:
            assert receive.poll(30) and receive.recv() == "waiting"
            # serve() binds before filling the arenas and calls listen() only when ready.
            with socket.socket(socket.AF_UNIX) as preloading:
                preloading.bind(_address(name))
                assert not receive.poll(2.1) and worker.is_alive()
            keeper = subprocess.Popen([sys.executable, "-m", "lightx2v.common.offload.cpu_weight_store", "--name", name, path])
            try:
                assert receive.poll(30) and receive.recv() == [7.0]
                worker.join(10)
                assert worker.exitcode == 0
            finally:
                keeper.kill()
                keeper.wait(timeout=10)
        finally:
            if worker.is_alive():
                worker.kill()
            worker.join(10)


def test_missing_store_times_out_after_twenty_minutes(monkeypatch):
    name = uuid.uuid4().hex
    elapsed = 0

    def advance(seconds):
        nonlocal elapsed
        assert 0 < seconds <= 1 and elapsed < 1200
        elapsed += seconds

    monkeypatch.setattr(cpu_weight_store, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    with pytest.raises(TimeoutError, match=f"1200 seconds.*{name}"):
        cpu_weight_store._read_catalog(name)
    assert elapsed == 1200


def test_attachment_never_opens_weight_files(store):
    name, dit, text, _ = store
    libc = ctypes.CDLL(None)
    in_open = 0x20
    with os.fdopen(libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC), "rb", buffering=0) as events:
        for path in (dit, text):
            assert libc.inotify_add_watch(events.fileno(), os.fsencode(path), in_open) >= 0
            attach_checkpoint(name, path, torch.bfloat16, register_cuda=False)
        assert events.read(4096) is None
        with dit.open("rb"):
            assert events.read(4096)


def test_snapshot_mismatch_does_not_fall_back(store, tmp_path):
    name, dit, text, _ = store
    assert attach_checkpoint(name, text, torch.bfloat16, register_cuda=False).tensors["embed.weight"].item() == 1.25
    with pytest.raises(ValueError, match="no matching snapshot"):
        attach_checkpoint(name, text, torch.float16, register_cuda=False)
    missing = tmp_path / "unpublished.pth"
    torch.save({"other": torch.ones(1)}, missing)
    with pytest.raises(ValueError, match="no matching snapshot"):
        attach_checkpoint(name, missing, torch.bfloat16, register_cuda=False)
    assert "blocks.0.weight" in attach_checkpoint(name, tmp_path, torch.bfloat16, register_cuda=False).tensors
    replacement = tmp_path / "new.safetensors"
    save_file({"blocks.0.weight": torch.zeros(2, 3)}, replacement)
    with pytest.raises(ValueError, match="shard set"):
        attach_checkpoint(name, tmp_path, torch.bfloat16, register_cuda=False)
    replacement.replace(dit)
    with pytest.raises(ValueError, match="no matching snapshot"):
        attach_checkpoint(name, dit, torch.bfloat16, register_cuda=False)


@pytest.mark.parametrize("change", [{"dit_quantized": True}, {"lazy_load": True}, {"task": "i2v"}, {"cpu_offload": False}])
def test_unsupported_offload_paths_do_not_silently_read_from_disk(change):
    config = {"model_cls": "wan2.1", "task": "t2v", "cpu_offload": True, "offload_granularity": "block", "cpu_weight_store": "wan21"}
    with pytest.raises(ValueError, match="cpu_weight_store"):
        validate_cpu_weight_store(config | change)


@pytest.mark.parametrize("store", ["original"], indirect=True)
def test_original_shard_returns_shared_views_at_checkpoint_precision(store):
    name, path, _, _ = store
    with open_cpu_shard(path, name) as resident, open_cpu_shard(path) as disk:
        assert set(resident.keys()) == set(disk.keys())
        for key in disk.keys():
            assert resident.get_slice(key).get_dtype() == disk.get_slice(key).get_dtype()
            assert tuple(resident.get_slice(key).get_shape()) == tuple(disk.get_slice(key).get_shape())
            loaded = resident.get_tensor(key)
            torch.testing.assert_close(loaded, disk.get_tensor(key))
            assert resident.get_tensor(key).data_ptr() == loaded.data_ptr()
            assert hasattr(loaded.untyped_storage(), "_lightx2v_weight_store_shmid")
    with pytest.raises(ValueError, match="no matching snapshot"):
        attach_checkpoint(name, path, torch.bfloat16, register_cuda=False)


def _serve_h3_fixture(config, adaln_path):
    from lightx2v.common.offload.cpu_weight_store import serve
    from scripts.offload.preload import preload_files

    files, dtype, layouts = preload_files(config)
    serve(config["cpu_weight_store"], [*files, adaln_path], dtype, layouts=layouts)


def _location(tensor):
    storage = tensor.untyped_storage()
    return storage._lightx2v_weight_store_shmid, tensor.data_ptr() - storage.data_ptr()


@pytest.fixture(scope="module")
def h3_store(tmp_path_factory, request):
    if not torch.cuda.is_available():
        # The fixture also supplies metadata-only tests on CPU hosts.
        env = pytest.MonkeyPatch()
        env.setenv("SKIP_PLATFORM_CHECK", "1")
        request.addfinalizer(env.undo)

    from lightx2v.models.audio_encoders.hf.minimax_h3.audio_vae import MiniMaxH3AudioVAE
    from lightx2v.models.input_encoders.hf.minimax_h3.qwen3vl_vision import MiniMaxH3Qwen3VLVisionTower
    from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoVAE

    root = tmp_path_factory.mktemp("tiny_h3")
    name = uuid.uuid4().hex
    for component in ("transformer", "text_encoder", "vae", "audio_vae"):
        (root / component).mkdir()

    # Split a fused projection across two actual safetensors shards.
    projections = {f"block.attn.to_{part}.weight": torch.full((4, 4), index, dtype=torch.bfloat16) for index, part in enumerate("qkv")}
    save_file({"block.attn.to_k.weight": projections.pop("block.attn.to_k.weight")}, root / "transformer/k.safetensors")
    save_file({**projections, "proj_out.weight": torch.ones(3, 4, dtype=torch.bfloat16)}, root / "transformer/qv.safetensors")

    video = dict(
        latent_channels=2,
        block_out_channels=[8],
        layers_per_block=1,
        norm_num_groups=2,
        spatial_downsample_factors=[1],
        temporal_downsample_factors=[1],
        decoder_num_layers=2,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_ffn_mult=2,
        decoder_num_register_tokens=1,
    )
    audio = dict(
        latent_dim=8,
        latent_channels=4,
        encoder_dim=4,
        decoder_dim=16,
        encoder_rates=[2],
        decoder_rates=[2],
        decoder_kernel_sizes=[4],
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1, 3, 5]],
        num_attention_heads=2,
    )
    for directory, cls, settings in (("vae", MiniMaxH3VideoVAE, video), ("audio_vae", MiniMaxH3AudioVAE, audio)):
        (root / directory / "config.json").write_text(json.dumps(settings))
        state = cls(settings, device="cpu").state_dict()
        state = {key.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v"): value for key, value in state.items()}
        save_file(state, root / directory / "model.safetensors")

    vision = dict(
        hidden_size=8,
        out_hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        depth=1,
        spatial_merge_size=1,
        patch_size=2,
        temporal_patch_size=1,
        in_channels=3,
        num_position_embeddings=4,
        deepstack_visual_indexes=[],
    )
    text = dict(hidden_size=8, num_attention_heads=2, num_key_value_heads=1, head_dim=4, intermediate_size=16, vocab_size=16, rms_norm_eps=1e-6, rope_theta=10000)
    from lightx2v.models.input_encoders.hf.minimax_h3.qwen3vl import MiniMaxH3Qwen3VLTextEncoder

    shapes = MiniMaxH3Qwen3VLTextEncoder._expected_weight_shapes(text)
    tensors = {name: torch.ones(shape, dtype=torch.bfloat16) for name, shape in shapes.items() if ".layers." not in name or ".layers.0." in name or ".layers.1." in name}
    tensors.update({"model.visual." + n: t for n, t in MiniMaxH3Qwen3VLVisionTower(vision).state_dict().items()})
    save_file(tensors, root / "text_encoder/model.safetensors")
    (root / "text_encoder/model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")}))
    adaln = root / "adaln_cache.safetensors"
    spec = {"entries": [{"name": "step", "timestep_bits": [0]}], "hidden_size": 2, "num_layers": 1}
    (root / "manifest.json").write_text(json.dumps(spec))
    save_file({"norm_out.step": torch.ones(1, 4, dtype=torch.bfloat16), "block_000.step": torch.ones(3, 12, dtype=torch.bfloat16)}, adaln)
    config = dict(model_path=root, model_cls="minimax_h3", dit_original_ckpt=root / "transformer", cpu_weight_store=name, use_fused_qkv=True, vae_encoder_conv_mode="torch_channels_last")
    process = multiprocessing.get_context("spawn").Process(target=_serve_h3_fixture, args=(config, adaln))
    process.start()
    try:
        _wait_for_store(name, process.is_alive, 60)
        yield name, root, text, vision
    finally:
        process.kill()
        process.join(10)


def test_h3_fused_qkv_across_files_and_layout_validation(h3_store):
    from lightx2v.models.networks.minimax_h3.shared_block_weights import dit_store_layout
    from lightx2v.models.networks.minimax_h3.weights.fused_qkv import FusedQKVStorage

    name, root, _, _ = h3_store
    path = root / "transformer"
    layout = dit_store_layout(True).name
    with pytest.raises(ValueError, match="layout mismatch"):
        attach_checkpoint(name, path, None, register_cuda=False)
    checkpoint = attach_checkpoint(name, path, None, register_cuda=False, layout=layout)
    projections = [checkpoint.tensors[f"block.attn.to_{part}.weight"].t() for part in "qkv"]
    joined = FusedQKVStorage._join(projections, 1)
    assert _location(joined) == _location(projections[0])
    torch.testing.assert_close(joined, torch.cat(projections, dim=1))
    assert checkpoint.tensors["proj_out.weight"].dtype == torch.float32
    with pytest.raises(ValueError, match="adjacent"):
        FusedQKVStorage._join(projections[::-1], 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA upload/offload")
def test_h3_native_module_sources_survive_gpu_roundtrip(h3_store):
    from lightx2v.models.audio_encoders.hf.minimax_h3.audio_vae import MiniMaxH3AudioVAE
    from lightx2v.models.input_encoders.hf.minimax_h3.qwen3vl_vision import MiniMaxH3Qwen3VLVisionTower
    from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoVAE

    name, root, _, vision = h3_store
    baseline = MiniMaxH3VideoVAE.from_pretrained(root, device="cpu", encoder_conv_mode="torch_channels_last")
    for granularity in ("block", "model"):
        video = MiniMaxH3VideoVAE.from_pretrained(root, device="cuda", cpu_offload=True, cpu_weight_store=name, encoder_conv_mode="torch_channels_last", offload_granularity=granularity)
        sources = {key: _location(t) for key, t in video.state_dict().items()}
        torch.testing.assert_close(video.state_dict(), baseline.state_dict(), check_stride=True)
        for operation in ("encode", "decode"):
            video._activate(operation)
            assert next((video.encoder if operation == "encode" else video.post_quant_conv).parameters()).is_cuda
            video.offload()
            assert sources == {key: _location(t) for key, t in video.state_dict().items()}

    audio = MiniMaxH3AudioVAE.from_pretrained(root, device="cuda", cpu_offload=True, cpu_weight_store=name)
    tower = MiniMaxH3Qwen3VLVisionTower.from_pretrained(root / "text_encoder", vision, cpu_weight_store=name)
    for module, restore in ((audio, audio.offload), (tower, tower._cpu_weight_sources.restore)):
        sources = {key: _location(t) for key, t in module.state_dict().items()}
        module.to("cuda")
        assert next(module.parameters()).is_cuda
        restore()
        assert sources == {key: _location(t) for key, t in module.state_dict().items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA upload/offload")
@pytest.mark.parametrize("host_pinned", [True, False])
def test_h3_text_store_and_immutable_offload(h3_store, monkeypatch, host_pinned):
    from lightx2v.models.input_encoders.hf.minimax_h3 import qwen3vl

    name, root, settings, _ = h3_store
    monkeypatch.setattr(qwen3vl, "MINIMAX_H3_TEXT_ENCODER_LAYER", 2)
    config = dict(cpu_weight_store=name, text_encoder_cpu_offload=True, text_encoder_host_pinned=host_pinned)
    text = qwen3vl._Qwen3VLTextBackboneWeights(config, settings, num_layers=2)
    qwen3vl.MiniMaxH3Qwen3VLTextEncoder._load_native_weights(text, root / "text_encoder", settings)
    sources = {key: _location(leaf.weight) for key, leaf in text.named_weight_modules()}
    assert all(leaf.weight.is_pinned() == host_pinned for _, leaf in text.named_weight_modules())
    text.to_cuda()
    text.embed_tokens.weight.fill_(37)
    text.embed_tokens.to_cpu()
    assert text.embed_tokens.weight[0, 0].item() == 1
    text.to_cpu()
    assert sources == {key: _location(leaf.weight) for key, leaf in text.named_weight_modules()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA upload/offload")
def test_h3_dit_offload_discards_device_writes(h3_store):
    from types import SimpleNamespace

    from lightx2v.models.networks.minimax_h3.model import MiniMaxH3Model
    from lightx2v.models.networks.minimax_h3.weights.fused_qkv import FusedQKVStorage
    from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

    name, root, _, _ = h3_store
    model = SimpleNamespace(config={"cpu_weight_store": name, "use_fused_qkv": True}, model_path=root / "transformer", remove_keys=[], _record_checkpoint_metadata=lambda _: None)
    weights = MiniMaxH3Model._load_ckpt(model, None, None)
    assert all(weights.is_shared(key) for key in weights)
    linears = [MM_WEIGHT_REGISTER["Default"](f"block.attn.to_{part}.weight") for part in "qkv"]
    for linear in linears:
        linear.load(weights)
    fused = FusedQKVStorage(linears, SimpleNamespace())
    fused.refresh()
    origin = _location(fused.target.pin_weight)
    fused.move("cuda")
    fused.target.weight.fill_(99)
    fused.move("cpu")
    assert _location(fused.target.weight) == origin
    assert [linear.weight[0, 0].item() for linear in linears] == [0, 1, 2]

    out = MM_WEIGHT_REGISTER["Default-ForceFp32"]("proj_out.weight")
    out.load(weights)
    origin = _location(out.pin_weight)
    out.to_cuda()
    out.weight.zero_()
    out.to_cpu()
    assert _location(out.weight) == origin
    assert out.weight.dtype == torch.float32 and out.weight[0, 0].item() == 1


def test_h3_adaln_tables_are_store_views(h3_store, monkeypatch):
    from lightx2v.models.networks.minimax_h3 import adaln_cache

    name, root, _, _ = h3_store
    spec = json.loads((root / "manifest.json").read_text())
    monkeypatch.setattr(adaln_cache, "resolve_adaln_cache", lambda _: (root, spec))
    cache, norm = adaln_cache.load_persistent_adaln_cache({"cpu_weight_store": name}, "cpu")
    resident = attach_checkpoint(name, root / "adaln_cache.safetensors", None, register_cuda=False)
    assert _location(cache[(0.0,)][0]) == _location(resident.tensors["block_000.step"])
    assert _location(norm[(0.0,)]) == _location(resident.tensors["norm_out.step"])
