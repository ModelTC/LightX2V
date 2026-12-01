# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from lightx2v.models.networks.vggt.model import VGGTModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.runners.request_fields import COMMON_REQUEST_FIELDS
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


def _process_image(path, target_size):
    with Image.open(path) as source:
        if source.mode == "RGBA":
            image = Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("RGB")
        else:
            image = source.convert("RGB")
        width, height = image.size
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        square = Image.new("RGB", (side, side))
        square.paste(image, (left, top))
        resized = square.resize((target_size, target_size), Image.Resampling.BICUBIC)
        scale = target_size / side
        coords = [left * scale, top * scale, (left + width) * scale, (top + height) * scale, width, height]
        return to_tensor(resized), coords


def load_images(paths, target_size=518, workers=1):
    """Pad to square, resize, and preserve view order in either scheduling mode."""
    if not paths:
        raise ValueError("At least one image is required")
    if workers < 1:
        raise ValueError("preprocess_workers must be positive")
    process = partial(_process_image, target_size=target_size)
    if workers == 1:
        results = list(map(process, paths))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(process, paths))
    images, coords = zip(*results)
    return torch.stack(images), torch.from_numpy(np.asarray(coords)).float()


def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Quaternion Order: XYZW or say ijkr, scalar-last

    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part last,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    (i, j, k, r) = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def pose_encoding_to_extri_intri(pose_encoding, image_size_hw=None, pose_encoding_type="absT_quaR_FoV", build_intrinsics=True):
    """Convert a pose encoding back to camera extrinsics and intrinsics.

    This function performs the inverse operation of extri_intri_to_pose_encoding,
    reconstructing the full camera parameters from the compact encoding.

    Args:
        pose_encoding (torch.Tensor): Encoded camera pose parameters with shape BxSx9,
            where B is batch size and S is sequence length.
            For "absT_quaR_FoV" type, the 9 dimensions are:
            - [:3] = absolute translation vector T (3D)
            - [3:7] = rotation as quaternion quat (4D)
            - [7:] = field of view (2D)
        image_size_hw (tuple): Tuple of (height, width) of the image in pixels.
            Required for reconstructing intrinsics from field of view values.
            For example: (256, 512).
        pose_encoding_type (str): Type of pose encoding used. Currently only
            supports "absT_quaR_FoV" (absolute translation, quaternion rotation, field of view).
        build_intrinsics (bool): Whether to reconstruct the intrinsics matrix.
            If False, only extrinsics are returned and intrinsics will be None.

    Returns:
        tuple: (extrinsics, intrinsics)
            - extrinsics (torch.Tensor): Camera extrinsic parameters with shape BxSx3x4.
              In OpenCV coordinate system (x-right, y-down, z-forward), representing camera from world
              transformation. The format is [R|t] where R is a 3x3 rotation matrix and t is
              a 3x1 translation vector.
            - intrinsics (torch.Tensor or None): Camera intrinsic parameters with shape BxSx3x3,
              or None if build_intrinsics is False. Defined in pixels, with format:
              [[fx, 0, cx],
               [0, fy, cy],
               [0,  0,  1]]
              where fx, fy are focal lengths and (cx, cy) is the principal point,
              assumed to be at the center of the image (W/2, H/2).
    """
    intrinsics = None
    if pose_encoding_type == "absT_quaR_FoV":
        T = pose_encoding[..., :3]
        quat = pose_encoding[..., 3:7]
        fov_h = pose_encoding[..., 7]
        fov_w = pose_encoding[..., 8]
        R = quat_to_mat(quat)
        extrinsics = torch.cat([R, T[..., None]], dim=-1)
        if build_intrinsics:
            (H, W) = image_size_hw
            fy = H / 2.0 / torch.tan(fov_h / 2.0)
            fx = W / 2.0 / torch.tan(fov_w / 2.0)
            intrinsics = torch.zeros(pose_encoding.shape[:2] + (3, 3), device=pose_encoding.device)
            intrinsics[..., 0, 0] = fx
            intrinsics[..., 1, 1] = fy
            intrinsics[..., 0, 2] = W / 2
            intrinsics[..., 1, 2] = H / 2
            intrinsics[..., 2, 2] = 1.0
    else:
        raise NotImplementedError
    return (extrinsics, intrinsics)


@RUNNER_REGISTER("vggt")
class VGGTRunner(BaseRunner):
    supported_request_fields_by_task = {"recon": COMMON_REQUEST_FIELDS | {"input_path"}}

    def init_modules(self):
        if GET_DTYPE() != torch.bfloat16:
            raise ValueError("This inference graph requires DTYPE=BF16")
        unsupported = [key for key in ("parallel", "cpu_offload", "lazy_load", "unload_modules", "dit_quantized", "lora_configs") if self.config.get(key)]
        if unsupported:
            raise NotImplementedError(f"Unsupported inference settings: {', '.join(unsupported)}")
        self.device = torch.device(AI_DEVICE)
        self.model = VGGTModel(self.config, self.device)

    @torch.inference_mode()
    @ProfilingContext4DebugL1("Run Pipeline")
    def run_pipeline(self, input_info):
        source = input_info.input_path
        if isinstance(source, (list, tuple)):
            paths = list(source)
        else:
            path = Path(source)
            paths = sorted((p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})) if path.is_dir() else [path]
        (images, original_coords) = load_images(paths, target_size=518, workers=self.config.get("preprocess_workers", 1))
        images = images.to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16), ProfilingContext4DebugL2("Run VGGT"):
            predictions = self.model.infer(images)
        (extrinsics, intrinsics) = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), image_size_hw=(518, 518))
        predictions.update(extrinsics=extrinsics, intrinsics=intrinsics)
        predictions = {name: value.float().cpu() for (name, value) in predictions.items()}
        predictions["original_coords"] = original_coords
        if input_info.save_result_path:
            output = Path(input_info.save_result_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output, **{name: value.numpy() for (name, value) in predictions.items()})
        return predictions
