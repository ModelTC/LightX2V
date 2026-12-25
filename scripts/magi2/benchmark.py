# SPDX-License-Identifier: Apache-2.0
"""Time complete MAGI-2 requests with the usual lightx2v.infer arguments under torchrun."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from lightx2v.models.runners.registry import get_model_spec
from lightx2v.utils.cli import parse_cli_inputs


def measure(runner, request, options):
    samples = []
    for iteration in range(options.warmups + options.repeats):
        torch.cuda.synchronize()
        if runner.world_size > 1:
            dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        runner.run_request(request)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30

        # Validate outside the timed region and report the slowest rank and largest peak.
        finite = torch.isfinite(runner.final_video).all().item()
        metrics = torch.tensor([elapsed, peak, int(not finite)], dtype=torch.float64, device=runner.device)
        if runner.world_size > 1:
            dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
        elapsed, peak, invalid = metrics.tolist()
        if invalid:
            raise FloatingPointError("Non-finite MAGI-2 video latents")
        samples.append({"seconds": elapsed, "peak_allocated_gib": peak})
        if runner.is_main_process and options.save_latents and iteration == options.warmups + options.repeats - 1:
            options.save_latents.parent.mkdir(parents=True, exist_ok=True)
            torch.save(runner.final_video.cpu(), options.save_latents)
        del runner.final_video

    runs = samples[options.warmups :]
    return {
        "gpu": torch.cuda.get_device_name(),
        "world_size": runner.world_size,
        "model_path": runner.config["model_path"],
        "request": {k: getattr(request, k) for k in ("task", "seconds", "aspect_ratio", "size", "seed", "infer_steps", "generate_audio", "video_decoder")},
        "warmups": samples[: options.warmups],
        "runs": runs,
        "median_seconds": statistics.median(s["seconds"] for s in runs),
        "peak_allocated_gib": max(s["peak_allocated_gib"] for s in runs),
        "video_latents_finite": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--warmups", type=int, default=1, help="Complete requests before timing, in addition to any configured model warmup.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--durations", nargs="+", type=float, help="Run several video lengths on the same model. Output paths get a duration suffix.")
    parser.add_argument("--json", type=Path, help="Also save the report to this file.")
    parser.add_argument("--save-latents", type=Path, help="Save the final video latent tensor for comparison.")
    options, remaining = parser.parse_known_args()
    if options.warmups < 0 or options.repeats < 1:
        parser.error("Use --warmups >= 0 and --repeats >= 1")
    args, config, data = parse_cli_inputs(remaining)
    if args.model_cls != "magi2":
        parser.error("This benchmark requires --model_cls magi2")

    import lightx2v.common.ops  # noqa: F401
    from lightx2v.models.runners.magi2 import Magi2Runner
    from lightx2v.utils.parallel import configure_nccl_graph, init_parallel
    from lightx2v.utils.utils import validate_config_paths
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    class BenchmarkRunner(Magi2Runner):
        def end_run(self):
            self.final_video = self.scheduler.video_latents
            super().end_run()

    configure_nccl_graph(config)
    if config.get("parallel"):
        PLATFORM_DEVICE_REGISTER["cuda"].init_parallel_env()
        init_parallel(config)
    validate_config_paths(config)
    torch.set_grad_enabled(False)
    runner = BenchmarkRunner(config)
    try:
        runner.init_modules()
        get_model_spec(args.model_cls).prepare_runner(runner, args)
        for duration in options.durations or [None]:
            request = data.copy()
            current = argparse.Namespace(**vars(options))
            if duration is not None:

                def tagged(path):
                    path = Path(path)
                    return path.with_stem(f"{path.stem}-{duration:g}s")

                request["seconds"] = duration
                request["save_result_path"] = str(tagged(request["save_result_path"]))
                if options.save_latents:
                    current.save_latents = tagged(options.save_latents)
                if options.json:
                    current.json = tagged(options.json)
            result = measure(runner, runner.prepare_request(request), current)
            if runner.is_main_process:
                result.update(
                    config_json=args.config_json,
                    overrides=request,
                    attention=runner.config["attn_type"],
                    wan_vae_dtype=str(runner.video_vae.vae.dtype),
                    parallel=runner.config["parallel"],
                    dit_scheme=runner.config.get("dit_quant_scheme"),
                    text_scheme=runner.config.get("text_encoder_quant_scheme"),
                )
                report = json.dumps(result, indent=2, ensure_ascii=False)
                print(report, flush=True)
                if current.json:
                    current.json.parent.mkdir(parents=True, exist_ok=True)
                    current.json.write_text(report + "\n", encoding="utf-8")
    finally:
        runner.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
