# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
from lightx2v.utils.input_info import InputInfo
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.reconstruction import predictions_to_glb, segment_sky, unproject_depth_map_to_point_map
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


def _process_image(path, target_size, mode):
    with Image.open(path) as source:
        if source.mode == "RGBA":
            image = Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("RGB")
        else:
            image = source.convert("RGB")
        width, height = image.size
        if mode == "square":
            side = max(width, height)
            left, top = (side - width) // 2, (side - height) // 2
            square = Image.new("RGB", (side, side))
            square.paste(image, (left, top))
            scale = target_size / side
            coords = [left * scale, top * scale, (left + width) * scale, (top + height) * scale, width, height]
            return to_tensor(square.resize((target_size, target_size), Image.Resampling.BICUBIC)), coords
        if mode == "pad" and height > width:
            new_height = target_size
            new_width = round(width * (new_height / height) / 14) * 14
        else:
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14
        tensor = to_tensor(image.resize((new_width, new_height), Image.Resampling.BICUBIC))
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            tensor = tensor[:, start_y : start_y + target_size, :]
        if mode == "pad":
            h_padding, w_padding = target_size - tensor.shape[1], target_size - tensor.shape[2]
            if h_padding > 0 or w_padding > 0:
                tensor = torch.nn.functional.pad(tensor, (w_padding // 2, w_padding - w_padding // 2, h_padding // 2, h_padding - h_padding // 2), value=1.0)
        return tensor, None


def load_images(paths, target_size=518, workers=1, mode="crop"):
    """Apply the official crop/pad preprocessing, or its square-image helper."""
    if not paths:
        raise ValueError("At least one image is required")
    if workers < 1:
        raise ValueError("preprocess_workers must be positive")
    if mode not in {"crop", "pad", "square"}:
        raise ValueError("preprocess_mode must be crop, pad, or square")
    process = partial(_process_image, target_size=target_size, mode=mode)
    if workers == 1:
        results = list(map(process, paths))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(process, paths))
    images, coords = zip(*results)
    max_height = max(image.shape[1] for image in images)
    max_width = max(image.shape[2] for image in images)
    padded = []
    for image in images:
        h_padding, w_padding = max_height - image.shape[1], max_width - image.shape[2]
        if h_padding > 0 or w_padding > 0:
            image = torch.nn.functional.pad(image, (w_padding // 2, w_padding - w_padding // 2, h_padding // 2, h_padding - h_padding // 2), value=1.0)
        padded.append(image)
    return torch.stack(padded), torch.from_numpy(np.asarray(coords)).float() if mode == "square" else None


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


@dataclass
class VGGTInputInfo(InputInfo):
    input_path: str | list[str] = ""
    prediction_mode: str = "Depthmap and Camera Branch"
    preprocess_mode: str = "crop"
    query_points: list | torch.Tensor | None = None
    conf_thres: float = 50.0
    filter_by_frames: str = "all"
    mask_black_bg: bool = False
    mask_white_bg: bool = False
    show_cam: bool = True
    mask_sky: bool = False
    skyseg_model_path: str | None = None


@RUNNER_REGISTER("vggt")
class VGGTRunner(BaseRunner):
    input_info_cls_by_task = {"recon": VGGTInputInfo}
    supported_request_fields_by_task = {
        "recon": COMMON_REQUEST_FIELDS
        | {"input_path", "preprocess_mode", "query_points", "prediction_mode", "conf_thres", "filter_by_frames", "mask_black_bg", "mask_white_bg", "show_cam", "mask_sky", "skyseg_model_path"}
    }

    def init_modules(self):
        if GET_DTYPE() != torch.bfloat16:
            raise ValueError("This inference graph requires DTYPE=BF16")
        unsupported = [key for key in ("parallel", "cpu_offload", "lazy_load", "unload_modules", "dit_quantized", "lora_configs") if self.config.get(key)]
        if unsupported:
            raise NotImplementedError(f"Unsupported inference settings: {', '.join(unsupported)}")
        self.device = torch.device(AI_DEVICE)
        self.model = VGGTModel(self.config, self.device)
        self.skyseg_session = None
        self.skyseg_model_path = None

    def _sky_masks(self, paths, input_info, image_size):
        import cv2

        if not input_info.skyseg_model_path:
            raise ValueError("mask_sky requires a local skyseg_model_path")
        import onnxruntime

        if self.skyseg_model_path != input_info.skyseg_model_path:
            self.skyseg_session = onnxruntime.InferenceSession(input_info.skyseg_model_path, providers=["CPUExecutionProvider"])
            self.skyseg_model_path = input_info.skyseg_model_path
        return np.stack([cv2.resize(segment_sky(path, self.skyseg_session), (image_size[1], image_size[0])) for path in paths])

    @torch.inference_mode()
    @ProfilingContext4DebugL1("Run Pipeline")
    def run_pipeline(self, input_info):
        source = input_info.input_path
        if isinstance(source, (list, tuple)):
            paths = list(source)
        else:
            path = Path(source)
            paths = sorted((p for p in path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})) if path.is_dir() else [path]
        images, _ = load_images(paths, target_size=518, workers=self.config.get("preprocess_workers", 1), mode=input_info.preprocess_mode)
        images = images.to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16), ProfilingContext4DebugL2("Run VGGT"):
            query_points = torch.as_tensor(input_info.query_points, device=self.device, dtype=torch.float32) if input_info.query_points is not None else None
            predictions = self.model.infer(images, query_points=query_points)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], image_size_hw=images.shape[-2:])
        predictions.update(extrinsic=extrinsic, intrinsic=intrinsic)
        for name, value in predictions.items():
            if isinstance(value, torch.Tensor):
                if value.dtype == torch.bfloat16:
                    value = value.float()
                predictions[name] = value.cpu().numpy().squeeze(0)
        predictions["pose_enc_list"] = None
        predictions["world_points_from_depth"] = unproject_depth_map_to_point_map(predictions["depth"], predictions["extrinsic"], predictions["intrinsic"])
        if input_info.save_result_path:
            output = Path(input_info.save_result_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.suffix == ".glb":
                scene = predictions_to_glb(
                    predictions,
                    conf_thres=input_info.conf_thres,
                    filter_by_frames=input_info.filter_by_frames,
                    mask_black_bg=input_info.mask_black_bg,
                    mask_white_bg=input_info.mask_white_bg,
                    show_cam=input_info.show_cam,
                    prediction_mode=input_info.prediction_mode,
                    sky_masks=self._sky_masks(paths, input_info, images.shape[-2:]) if input_info.mask_sky else None,
                )
                scene.export(output)
            else:
                np.savez(output, **predictions)
        return predictions
