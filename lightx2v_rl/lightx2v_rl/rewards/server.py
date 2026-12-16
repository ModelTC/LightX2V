"""Persistent HPS, VideoAlign and PickScore inference in an isolated reward environment."""

import argparse
import json
import logging
import math
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

from lightx2v_rl.rewards.common import (
    HPSV3_PLUS_PLUS_METRIC,
    HPSV21_METRIC,
    HPS_MODELS,
    MAX_REQUEST_BYTES,
    PICKSCORE_METRIC,
    PROTOCOL_VERSION,
    VIDEOALIGN_METRICS,
    decode_request,
    positive_fps,
    validate_metrics,
    video_to_tchw,
)

LOGGER = logging.getLogger(__name__)
DIFFUSIONART_MODEL = "diffusionart_multireward"
DIFFUSIONART_PICKSCORE_MODEL = "diffusionart_pickscore"
MODEL_METRICS = {model: tuple(metric for metric, backend in HPS_MODELS.items() if backend == model) for model in dict.fromkeys(HPS_MODELS.values())}
MODEL_METRICS.update(videoalign=VIDEOALIGN_METRICS, pickscore=(PICKSCORE_METRIC,))


class ScoreEngine:
    def __init__(self, hpsv3=None, videoalign=None, pickscore=None, *, hpsv2_1=None, hpsv3_plus_plus=None):
        self.backends = {
            name: scorer
            for name, scorer in (
                ("hpsv3", hpsv3),
                ("videoalign", videoalign),
                ("pickscore", pickscore),
                (HPSV21_METRIC, hpsv2_1),
                (HPSV3_PLUS_PLUS_METRIC, hpsv3_plus_plus),
            )
            if scorer is not None
        }
        if not self.backends:
            raise ValueError("Enable at least one reward model")

    def load(self):
        for backend in self.backends.values():
            backend.load()

    def to(self, device):
        for name, backend in self.backends.items():
            model = backend._model if name in {"hpsv3", HPSV3_PLUS_PLUS_METRIC} else backend.model
            model.to(device)
            backend.device = device

    def health(self):
        return {
            "version": PROTOCOL_VERSION,
            "status": "ready",
            "metrics": [metric for name in self.backends for metric in MODEL_METRICS[name]],
        }

    def score(self, video, prompt, metrics, source_fps, hps_iteration=0.0, annotations=None, evaluation=False):
        video = video_to_tchw(video)
        metrics = validate_metrics(metrics)
        source_fps = positive_fps(source_fps)
        missing = set(metrics) - set(self.health()["metrics"])
        if missing:
            raise ValueError(f"Reward metrics unavailable in this server: {sorted(missing)}")
        scores = {}
        for name, backend in self.backends.items():
            requested = [metric for metric in metrics if metric in MODEL_METRICS[name]]
            if not requested:
                continue
            if name == "hpsv3":
                scores.update(backend.score(video, prompt, variants=requested))
            elif name == "videoalign":
                scores.update(backend.score(video, prompt, source_fps, dimensions=requested))
            elif name == HPSV3_PLUS_PLUS_METRIC:
                scores[name] = backend.score(video, prompt, iter_step=hps_iteration)
            else:
                scores[name] = backend.score(video, prompt)
        result = {name: float(scores[name]) for name in metrics}
        if any(not math.isfinite(value) for value in result.values()):
            raise RuntimeError("Reward model produced nonfinite scores")
        return result


def make_server(engine, host="127.0.0.1", port=8791):
    """Single inference request at a time bounds GPU/host memory usage.

    Use one upstream CPU reward worker initially. There is no video codec or
    pickle deserialization on this route; NPZ transports original uint8 pixels.
    """

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(120)

        def respond(self, status, result):
            payload = json.dumps(result, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, engine.health())
            else:
                self.respond(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path != "/score":
                self.respond(404, {"error": "Unknown endpoint"})
                return
            try:
                if self.headers.get_content_type() != "application/x-npz":
                    raise ValueError("Content-Type must be application/x-npz")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("Content-Length must be between 1 and 512 MiB")
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("Incomplete reward request body")
                request = decode_request(payload)
            except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile, EOFError) as exc:
                self.respond(400, {"error": str(exc)})
                return
            try:
                scores = engine.score(*request)
                self.respond(200, {"version": PROTOCOL_VERSION, "scores": scores})
            except Exception as exc:
                LOGGER.exception("Reward inference failed")
                self.respond(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, format, *args):
            LOGGER.info("%s: " + format, self.address_string(), *args)

    class RewardServer(HTTPServer):
        request_queue_size = 64
        allow_reuse_address = True

    return RewardServer((host, port), Handler)


def create_score_engine(
    models,
    *,
    assets_root=None,
    hps_device="cuda:0",
    videoalign_device="cuda:0",
    pickscore_device="cuda:0",
    hps_frame_chunk_size=16,
    videoalign_sample_fps=4.0,
    attention="sdpa",
    pickscore_model=None,
    pickscore_processor=None,
    pickscore_max_frames=8,
):
    from lightx2v_rl.rewards.assets import resolve_hpsv3_assets, resolve_reward_assets, reward_assets_root

    root = reward_assets_root(assets_root)
    if models in ([DIFFUSIONART_MODEL], [DIFFUSIONART_PICKSCORE_MODEL]):
        from lightx2v_rl.rewards.diffusionart_multireward import DiffusionARTRewardEngine

        return DiffusionARTRewardEngine(root, device=hps_device, pickscore_only=models == [DIFFUSIONART_PICKSCORE_MODEL])
    backends = {}
    if "hpsv3" in models:
        from lightx2v_rl.rewards.hpsv3 import HPSv3Scorer

        assets = resolve_hpsv3_assets(root)
        backends["hpsv3"] = HPSv3Scorer(
            assets["base_model"],
            assets["checkpoint"],
            device=hps_device,
            frame_chunk_size=hps_frame_chunk_size or None,
            attn_implementation=attention,
        )
    if "videoalign" in models:
        from lightx2v_rl.rewards.videoalign import VideoAlignReward

        assets = resolve_reward_assets(root)
        backends["videoalign"] = VideoAlignReward(
            assets["videoalign"]["checkpoint_dir"],
            assets["videoalign"]["base_model"],
            device=videoalign_device,
            sample_fps=videoalign_sample_fps,
            attention=attention,
        )
    if "pickscore" in models:
        from lightx2v_rl.rewards.pickscore import PickScore

        backends["pickscore"] = PickScore(
            pickscore_model or root / "PickScore_v1",
            pickscore_processor or root / "PickScore-processor",
            device=pickscore_device,
            max_frames=pickscore_max_frames,
        )
    if HPSV21_METRIC in models:
        from lightx2v_rl.rewards.hpsv2_1 import HPSv21Scorer

        backends[HPSV21_METRIC] = HPSv21Scorer(
            root / "hpsv2.1/HPS_v2.1_compressed.pt",
            device=hps_device,
            frame_chunk_size=hps_frame_chunk_size,
        )
    if HPSV3_PLUS_PLUS_METRIC in models:
        from lightx2v_rl.rewards.hpsv3_plus_plus import HPSv3PlusPlusScorer

        plus = root / "hpsv3_plus_plus"
        backends[HPSV3_PLUS_PLUS_METRIC] = HPSv3PlusPlusScorer(
            plus / "base_model",
            plus / "hpsv3++.pth",
            plus / "source",
            device=hps_device,
            frame_chunk_size=hps_frame_chunk_size or None,
            attn_implementation=attention,
        )
    return ScoreEngine(**backends)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--assets-root", default=None)
    model_names = (*MODEL_METRICS, DIFFUSIONART_MODEL, DIFFUSIONART_PICKSCORE_MODEL)
    parser.add_argument("--models", default="hpsv3,videoalign", help="Available models: " + ", ".join(model_names))
    parser.add_argument("--hps-device", default="cuda:0")
    parser.add_argument("--videoalign-device", default="cuda:1")
    parser.add_argument("--pickscore-device", default="cuda:0")
    parser.add_argument("--pickscore-model")
    parser.add_argument("--pickscore-processor")
    parser.add_argument("--pickscore-max-frames", type=int, default=8)
    parser.add_argument("--hps-frame-chunk-size", type=int, default=16, help="0 scores all frames in one batch")
    parser.add_argument("--videoalign-sample-fps", type=float, default=4.0)
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    models = args.models.split(",")
    if any(name not in model_names for name in models) or len(set(models)) != len(models):
        parser.error("--models must contain unique entries from " + ", ".join(model_names))
    if len(models) > 1 and {DIFFUSIONART_MODEL, DIFFUSIONART_PICKSCORE_MODEL}.intersection(models):
        parser.error("Each DiffusionART scorer runs as its own reward service")
    if HPSV3_PLUS_PLUS_METRIC in models and {"hpsv3", "videoalign"}.intersection(models):
        parser.error("HPSv3++ and legacy HPSv3/VideoAlign require separate reward services")
    if args.hps_frame_chunk_size < 0:
        parser.error("--hps-frame-chunk-size must be >= 0")
    try:
        engine = create_score_engine(
            models,
            assets_root=args.assets_root,
            hps_device=args.hps_device,
            videoalign_device=args.videoalign_device,
            pickscore_device=args.pickscore_device,
            hps_frame_chunk_size=args.hps_frame_chunk_size,
            videoalign_sample_fps=args.videoalign_sample_fps,
            attention=args.attention,
            pickscore_model=args.pickscore_model,
            pickscore_processor=args.pickscore_processor,
            pickscore_max_frames=args.pickscore_max_frames,
        )
        LOGGER.info("Loading local reward models: %s", ", ".join(models))
        engine.load()
        with make_server(engine, args.host, args.port) as server:
            LOGGER.info("Reward server ready at http://%s:%s: %s", *server.server_address, engine.health())
            server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Reward server stopped")
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        parser.exit(1, f"Reward server startup failed: {exc}\n")


if __name__ == "__main__":
    main()
