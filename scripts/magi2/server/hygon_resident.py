# SPDX-License-Identifier: Apache-2.0
"""One persistent MAGI-2 runner per BW1000 rank. Only global rank zero accesses the queue."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.runners.config import validate_config_paths
from lightx2v.models.runners.runner_factory import build_runner
from lightx2v.utils.parallel import init_parallel
from lightx2v.utils.set_config import build_startup_config
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

SAMPLES = (
    ("shore", 42, "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound."),
    ("car", 43, "Side tracking shot of a little red toy racing car driving across a pale turquoise tabletop under a yellow wooden arch. Soft wheel sounds, no music."),
    ("train", 44, "A blue steam train rolls along a curved railway through a green valley in early morning light. Wide cinematic view, gentle rhythmic wheel sounds, no music."),
)


def bind_local_cpus():
    """First-touch the rank's host weights near its PCI device, respecting the current cpuset."""
    dev = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        pci = f"{dev.pci_domain_id:04x}:{dev.pci_bus_id:02x}:{dev.pci_device_id:02x}.0"
        local = (Path("/sys/bus/pci/devices") / pci / "local_cpulist").read_text()
        cpus = set()
        for item in local.strip().split(","):
            ends = item.split("-")
            cpus.update(range(int(ends[0]), int(ends[-1]) + 1))
        allowed = cpus & os.sched_getaffinity(0)
        if allowed:
            os.sched_setaffinity(0, allowed)
    except (OSError, AttributeError, ValueError) as exc:
        logger.warning(f"Using existing CPU affinity: {exc}")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def next_job(root):
    """Poll briefly so idle workers never wait in a collective for the entire service lifetime."""
    if (root / "STOP").exists():
        (root / "STOP").unlink()
        return "stop"
    for path in sorted((root / "pending").glob("*.json")):
        name = path.stem
        try:
            if not name.isidentifier() or (root / f"{name}.mp4").exists() or (root / f"{name}.json").exists():
                raise ValueError("Expected a unique identifier as the job name")
            job = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(job, dict) or set(job) - {"prompt", "seed"}:
                raise ValueError("Expected a prompt and optional seed")
            prompt, seed = job.get("prompt"), job.get("seed", 42)
            if not isinstance(prompt, str) or not prompt.strip() or type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Expected nonempty prompt and uint32 seed")
        except (ValueError, UnicodeError) as exc:
            logger.warning(f"Rejected {path.name}: {exc}")
            path.rename(path.with_suffix(".rejected"))
            continue
        path.rename(path.with_suffix(".running"))
        return name, seed, prompt
    time.sleep(1)
    return None


def save_clip(result, info, output, options):
    from lightx2v.models.runners.magi2.base_magi2_runner import save_av_mp4

    # Covering the requested duration may produce an extra tail frame and partial audio block.
    fps, sample_rate = result["fps"], result["sampling_rate"]
    frames, samples = round(info.seconds * fps), round(info.seconds * sample_rate)
    video, audio = result["video"], result["audio"]
    if len(video) < frames or audio.shape[-1] < samples:
        raise ValueError("MAGI-2 returned a shorter clip than requested")
    save_av_mp4(frames_thwc=video[:frames], fps=fps, audio_waveform=audio[..., :samples], audio_sample_rate=sample_rate, output_path=str(output), video_codec_options=options)


def generate(runner, root, job):
    name, seed, prompt = job
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    started_at = time.time()
    info = runner.prepare_request(dict(task="t2av", prompt=prompt, seed=seed, return_result_tensor=True))
    result = runner.run_request(info)
    save_start = time.perf_counter()
    runner.broadcast_rank0_object(lambda: save_clip(result, info, root / f"{name}.mp4", runner.config["video_codec_options"]), label="save clip")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = [None] * dist.get_world_size()
    dist.all_gather_object(stats, dict(dit_s=runner.last_dit_seconds, elapsed_s=elapsed, allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved()))
    if runner.is_main_process:
        record = dict(name=name, seed=seed, started_at=started_at, elapsed_s=max(r["elapsed_s"] for r in stats), dit_s=max(r["dit_s"] for r in stats), ranks=stats)
        stages = dict(runner.last_stage_seconds, save_and_sync=elapsed - (save_start - start))
        stages["request_overhead"] = elapsed - sum(stages.values())
        record["rank0_stage_s"] = stages
        write_json(root / f"{name}.json", record)
        logger.info(f"Finished {name} in {record['elapsed_s']:.3f}s, DiT {record['dit_s']:.3f}s")


def serve(runner, root, benchmark):
    if runner.is_main_process:
        (root / "pending").mkdir(parents=True, exist_ok=True)
    if benchmark:
        for job in SAMPLES:
            generate(runner, root, job)
        return
    if runner.is_main_process:
        write_json(root / "status.json", {"state": "ready"})
    while True:
        job = runner.broadcast_rank0_object(lambda: next_job(root), label="poll queue")
        if job == "stop":
            break
        if job is None:
            continue
        if runner.is_main_process:
            write_json(root / "status.json", {"state": "busy", "name": job[0]})
        generate(runner, root, job)
        if runner.is_main_process:
            (root / "pending" / f"{job[0]}.running").unlink()
            write_json(root / "status.json", {"state": "ready"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true", help="Run three fixed requests after warmup and exit")
    args = parser.parse_args()
    config = build_startup_config(dict(model_cls="magi2", task="t2av", model_path=args.model_path, config_json=args.config))
    runner = None
    try:
        PLATFORM_DEVICE_REGISTER["hygon_dcu"].init_parallel_env()
        bind_local_cpus()
        init_parallel(config)
        validate_config_paths(config)
        runner = build_runner(config)
        serve(runner, args.output, args.benchmark)
    finally:
        if dist.is_initialized() and dist.get_rank() == 0 and not args.benchmark and args.output.exists():
            write_json(args.output / "status.json", {"state": "stopped"})
        try:
            if runner is not None:
                runner.close()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
