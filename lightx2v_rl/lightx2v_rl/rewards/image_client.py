"""T2I/I2I image rewards from UnifiedReward, HPSv3, and PickScore."""

import asyncio
import math
from collections.abc import Mapping

import aiohttp

from lightx2v_rl.rewards import client as video_client
from lightx2v_rl.rewards import responses_api, unifiedreward
from lightx2v_rl.rewards.async_http import gather_scores, scoring_limiter, validate_timeout
from lightx2v_rl.rewards.common import DEFAULT_IMAGE_HPS_METRIC, HPS_MODELS, PICKSCORE_METRIC, validate_hps_iteration
from lightx2v_rl.rewards.endpoint_pool import normalize_endpoints, select_endpoint


async def compute_score(
    data_source,
    solution_image,
    ground_truth,
    extra_info=None,
    *,
    unifiedreward_endpoint="http://127.0.0.1:8792",
    hps_endpoint="http://127.0.0.1:8791",
    pickscore_endpoint="http://127.0.0.1:8791",
    local_pickscore=None,
    local_visual=None,
    local_unifiedreward=None,
    unifiedreward_backend="local",
    unifiedreward_api_base_url=None,
    unifiedreward_api_model=None,
    unifiedreward_api_max_retries=2,
    unifiedreward_weight=1.0,
    hps_weight=0.5,
    hps_metric=DEFAULT_IMAGE_HPS_METRIC,
    hps_iteration=0.0,
    pickscore_weight=0.0,
    hps_offset=0.0,
    hps_scale=1.0,
    timeout_seconds=1800.0,
    image_layout="CHW",
    max_tokens=4096,
    max_concurrent_samples=8,
):
    """Score one image, retaining separate raw, normalized and weighted metrics.

    T2I UR = (mean(alignment, coherence, style)-1)/4.
    I2I UR = mean(edit_success, preservation)/25.
    Total includes weighted UR, calibrated HPS, and the raw PickScore logit.
    HPS_mu is unbounded: weight 0.5 does not imply half the effective influence.
    Reference paths are resolved by the dataset/runtime before calling this hook.
    Each endpoint accepts one URL or a nonempty list of equivalent replicas;
    lists use process-local round robin with a distributed worker starting offset.
    Enabled rewards run concurrently through upstream VisualRewardManager's async hook.
    A call owns its HTTP session; at most max_concurrent_samples calls per worker
    event loop enter image preparation and HTTP scoring at once.
    """
    import numpy as np

    if not isinstance(extra_info, Mapping):
        raise ValueError("Image reward requires extra_info.task_type and extra_info.source_images")
    task_type = extra_info.get("task_type")
    sources = extra_info.get("source_images", [])
    if task_type not in {"t2i", "i2i"}:
        raise ValueError("Image reward requires task_type t2i or i2i")
    if isinstance(sources, (str, bytes)):
        raise ValueError("source_images must be a list, not a string")
    sources = list(sources)
    if (task_type == "t2i" and sources) or (task_type == "i2i" and len(sources) != 1):
        raise ValueError("The default image reward supports zero T2I / one I2I reference")
    weights = (unifiedreward_weight, hps_weight, pickscore_weight)
    parameters = (*weights, hps_offset, hps_scale)
    if any(not math.isfinite(value) for value in parameters) or hps_scale <= 0:
        raise ValueError("Reward weights/calibration must be finite and hps_scale positive")
    if min(weights) < 0 or not any(weights):
        raise ValueError("Reward weights must be nonnegative with at least one active reward")
    if hps_metric not in HPS_MODELS:
        raise ValueError(f"hps_metric must be one of {', '.join(HPS_MODELS)}")
    hps_iteration = validate_hps_iteration(hps_iteration)
    if not isinstance(ground_truth, str) or not ground_truth.strip():
        raise ValueError("ground_truth must contain the original generation/edit instruction")
    if unifiedreward_backend not in {"local", "responses"}:
        raise ValueError("unifiedreward_backend must be local or responses.")
    if unifiedreward_weight and unifiedreward_backend == "responses" and task_type != "t2i":
        raise ValueError("The Responses reward backend supports T2I samples.")
    ur_pool = None
    if unifiedreward_weight and unifiedreward_backend == "local" and local_unifiedreward is None:
        ur_pool = normalize_endpoints(unifiedreward_endpoint, name="unifiedreward_endpoint")
    hps_pool = normalize_endpoints(hps_endpoint, name="hps_endpoint") if hps_weight and local_visual is None else None
    pickscore_pool = None
    if pickscore_weight and local_pickscore is None and local_visual is None:
        pickscore_pool = normalize_endpoints(pickscore_endpoint, name="pickscore_endpoint")
    validate_timeout(timeout_seconds)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")

    def prepare_images():
        image = unifiedreward.image_to_rgb(solution_image, image_layout)
        needs_references = unifiedreward_weight and unifiedreward_backend == "local"
        references = [unifiedreward.image_to_rgb(source) for source in sources] if needs_references else []
        video = np.asarray(image).transpose(2, 0, 1)[None, ...] if hps_weight or pickscore_pool or local_visual else None
        return image, references, video

    async def score_ur(session, image, references):
        if unifiedreward_backend == "responses":
            scores = await responses_api.score_image_async(
                ground_truth,
                image,
                base_url=unifiedreward_api_base_url,
                model=unifiedreward_api_model,
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
                max_retries=unifiedreward_api_max_retries,
            )
        else:
            endpoint = select_endpoint(ur_pool, name="unifiedreward_endpoint")
            try:
                scores = await unifiedreward.score_image_async(
                    task_type,
                    ground_truth,
                    image,
                    references,
                    session=session,
                    endpoint=endpoint,
                    timeout_seconds=timeout_seconds,
                    max_tokens=max_tokens,
                )
            except video_client.RemoteRewardError as exc:
                raise video_client.RemoteRewardError(f"UnifiedReward replica {endpoint} failed: {exc}") from exc
        return weighted_ur(scores)

    def weighted_ur(scores):
        return {
            **{"unifiedreward_" + key: value for key, value in scores.items()},
            "unifiedreward": unifiedreward_weight * scores["normalized"],
        }

    async def score_hps(session, video):
        endpoint = select_endpoint(hps_pool, name="hps_endpoint")
        try:
            scores = await video_client.compute_score_async(
                data_source,
                video,
                ground_truth,
                extra_info,
                session=session,
                endpoint=endpoint,
                weights={hps_metric: 1.0},
                aggregation="sum",
                timeout_seconds=timeout_seconds,
                hps_iteration=hps_iteration,
            )
        except video_client.RemoteRewardError as exc:
            raise video_client.RemoteRewardError(f"{hps_metric} replica {endpoint} failed: {exc}") from exc
        return weighted_hps(scores[hps_metric + "_raw"])

    def weighted_hps(raw):
        calibrated = (raw - hps_offset) / hps_scale
        return {
            hps_metric + "_raw": raw,
            hps_metric + "_calibrated": calibrated,
            hps_metric: hps_weight * calibrated,
            "hps_calibrated": calibrated,
        }

    async def score_pickscore(session, video):
        endpoint = select_endpoint(pickscore_pool, name="pickscore_endpoint")
        scores = await video_client.compute_score_async(
            data_source,
            video,
            ground_truth,
            extra_info,
            session=session,
            endpoint=endpoint,
            weights={PICKSCORE_METRIC: pickscore_weight},
            aggregation="sum",
            timeout_seconds=timeout_seconds,
        )
        return {name: scores[name] for name in (PICKSCORE_METRIC, PICKSCORE_METRIC + "_raw")}

    async with scoring_limiter(max_concurrent_samples):
        image, references, video = await asyncio.to_thread(prepare_images)
        local_scores = {}
        if pickscore_weight and local_pickscore is not None:
            # Keep GPU inference on the training rank. The entire group is awaited before replay.
            raw = local_pickscore(image, ground_truth)
            local_scores = {PICKSCORE_METRIC: pickscore_weight * raw, PICKSCORE_METRIC + "_raw": raw}
        if local_visual is not None:
            metrics = {}
            if hps_weight:
                metrics[hps_metric] = 1.0
            if pickscore_weight:
                metrics[PICKSCORE_METRIC] = pickscore_weight
            if metrics:
                options = {"hps_iteration": hps_iteration} if hps_iteration else {}
                scores = local_visual(video, ground_truth, extra_info, weights=metrics, aggregation="sum", **options)
                if hps_weight:
                    local_scores.update(weighted_hps(scores[hps_metric + "_raw"]))
                if pickscore_weight:
                    local_scores.update({name: scores[name] for name in (PICKSCORE_METRIC, PICKSCORE_METRIC + "_raw")})
        remote_ur = bool(unifiedreward_weight)
        if remote_ur and unifiedreward_backend == "local" and local_unifiedreward is not None:
            scores = local_unifiedreward(task_type, ground_truth, image, references, max_tokens=max_tokens)
            local_scores.update(weighted_ur(scores))
            remote_ur = False
        parts = []
        if remote_ur or hps_pool or pickscore_pool:
            # Per-call ownership avoids leaked sessions and cross-loop reuse in Ray.
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=3)) as session:
                requests = []
                if remote_ur:
                    requests.append(score_ur(session, image, references))
                if hps_pool:
                    requests.append(score_hps(session, video))
                if pickscore_pool:
                    requests.append(score_pickscore(session, video))
                parts = await gather_scores(*requests)
    result = {key: value for part in parts for key, value in part.items()}
    result.update(local_scores)
    result["score"] = sum(result.get(metric, 0.0) for metric in ("unifiedreward", hps_metric, PICKSCORE_METRIC))
    # Observability only: label the actual scored task, including HPS-only runs.
    # The trainer consumes `score`; this flag travels as reward_extra_info.
    result["task_is_i2i"] = float(task_type == "i2i")
    if any(not math.isfinite(value) for value in result.values()):
        raise video_client.RemoteRewardError("Image reward produced nonfinite weighted scores")
    return result
