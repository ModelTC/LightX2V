"""Motion decoding, temporal smoothing, skeleton skinning and SMPL-format export."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import savgol_filter
from torch import Tensor

from .geometry import matrix_to_quaternion, quaternion_fix_continuity, quaternion_to_matrix, rot6d_to_rotation_matrix, rotation_matrix_to_angle_axis, rotation_matrix_to_rot6d

LEFT_HAND_MEAN_AA = [
    0.1117,
    0.0429,
    -0.4164,
    0.1088,
    -0.0660,
    -0.7562,
    -0.0964,
    -0.0909,
    -0.1885,
    -0.1181,
    0.0509,
    -0.5296,
    -0.1437,
    0.0552,
    -0.7049,
    -0.0192,
    -0.0923,
    -0.3379,
    -0.4570,
    -0.1963,
    -0.6255,
    -0.2147,
    -0.0660,
    -0.5069,
    -0.3697,
    -0.0603,
    -0.0795,
    -0.1419,
    -0.0859,
    -0.6355,
    -0.3033,
    -0.0579,
    -0.6314,
    -0.1761,
    -0.1321,
    -0.3734,
    0.8510,
    0.2769,
    -0.0915,
    -0.4998,
    0.0266,
    0.0529,
    0.5356,
    0.0460,
    -0.2774,
]


RIGHT_HAND_MEAN_AA = [
    0.1117,
    -0.0429,
    0.4164,
    0.1088,
    0.0660,
    0.7562,
    -0.0964,
    0.0909,
    0.1885,
    -0.1181,
    -0.0509,
    0.5296,
    -0.1437,
    -0.0552,
    0.7049,
    -0.0192,
    0.0923,
    0.3379,
    -0.4570,
    0.1963,
    0.6255,
    -0.2147,
    0.0660,
    0.5069,
    -0.3697,
    0.0603,
    0.0795,
    -0.1419,
    0.0859,
    0.6355,
    -0.3033,
    0.0579,
    0.6314,
    -0.1761,
    0.1321,
    0.3734,
    0.8510,
    -0.2769,
    0.0915,
    -0.4998,
    -0.0266,
    -0.0529,
    0.5356,
    -0.0460,
    0.2774,
]


def simple_lbs(v_template, rot_mats, joints, parents, skin_weights, skin_indices):
    """
    Simple Linear Blend Skinning without shape blending.

    Args:
        v_template: (V, 3) template vertices
        rot_mats: (B, J, 3, 3) rotation matrices for each joint
        joints: (J, 3) joint positions in rest pose
        parents: (J,) parent indices for each joint
        skin_weights: (V, 4) skin weights for 4 bones per vertex
        skin_indices: (V, 4) bone indices for 4 bones per vertex

    Returns:
        vertices: (B, V, 3) transformed vertices
        posed_joints: (B, J, 3) transformed joint positions
    """
    batch_size = rot_mats.shape[0]
    num_joints = rot_mats.shape[1]
    num_verts = v_template.shape[0]
    device = rot_mats.device
    dtype = rot_mats.dtype

    # Compute relative joint positions
    rel_joints = joints.clone()
    rel_joints[1:] = joints[1:] - joints[parents[1:]]

    # Build transformation chain: transforms_mat (B, J, 4, 4)
    transforms_mat = torch.zeros(batch_size, num_joints, 4, 4, device=device, dtype=dtype)
    transforms_mat[..., :3, :3] = rot_mats
    transforms_mat[..., :3, 3] = rel_joints.unsqueeze(0).expand(batch_size, -1, -1)
    transforms_mat[..., 3, 3] = 1.0

    # Forward kinematics: accumulate transforms from root to each joint
    transform_chain = [transforms_mat[:, 0]]
    for i in range(1, num_joints):
        parent_idx = parents[i].item()
        curr_transform = torch.bmm(transform_chain[parent_idx], transforms_mat[:, i])
        transform_chain.append(curr_transform)

    transforms = torch.stack(transform_chain, dim=1)  # (B, J, 4, 4)

    # Get posed joint positions
    posed_joints = transforms[..., :3, 3].clone()  # (B, J, 3)

    # Compute relative transforms (for skinning)
    # We need to subtract the rest pose joint positions from the transform
    rel_transforms = transforms.clone()
    joints_homo = F.pad(joints, [0, 1], value=0)  # (J, 4)
    transformed_rest = torch.einsum("bjcd,jd->bjc", transforms[..., :3, :], joints_homo)
    rel_transforms[..., :3, 3] = transforms[..., :3, 3] - transformed_rest[..., :3]

    # Apply skinning: gather transforms for each vertex's 4 bones
    # skin_indices: (V, 4), skin_weights: (V, 4)
    vertex_transforms = torch.zeros(batch_size, num_verts, 4, 4, 4, device=device, dtype=dtype)
    for k in range(4):
        bone_idx = skin_indices[:, k].long()  # (V,)
        vertex_transforms[:, :, k] = rel_transforms[:, bone_idx]  # (B, V, 4, 4)

    # Weight the transforms
    skin_weights_expanded = skin_weights.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, V, 4, 1, 1)
    skin_weights_expanded = skin_weights_expanded.expand(batch_size, -1, -1, 4, 4)  # (B, V, 4, 4, 4)

    weighted_transforms = (vertex_transforms * skin_weights_expanded).sum(dim=2)  # (B, V, 4, 4)

    # Apply to vertices
    v_homo = F.pad(v_template, [0, 1], value=1.0)  # (V, 4)
    vertices = torch.einsum("bvcd,vd->bvc", weighted_transforms[..., :3, :], v_homo)  # (B, V, 3)

    return vertices, posed_joints


def infer_body_model(weights, params):
    """
    Forward pass to compute deformed vertices.

    Args:
        params: dict containing:
            - 'rot6d': (B, J, 6) 6D rotation representations
            - 'trans': (B, 3) optional translation

    Returns:
        dict with 'vertices' and 'vertices_wotrans'
    """
    rot6d = params["rot6d"]
    batch_size = rot6d.shape[0]
    rot_mats = rot6d_to_rotation_matrix(rot6d).view(batch_size, -1, 3, 3)

    if rot_mats.shape[1] == 22:
        eye = torch.eye(3, device=rot_mats.device, dtype=rot_mats.dtype)[None, None, :, :].repeat(batch_size, 30, 1, 1)
        rot_mats = torch.cat([rot_mats, eye], dim=1)  # (B, 22 + 30, 3, 3)

    # Simple LBS (no shape blending, fixed skeleton)
    vertices, posed_joints = simple_lbs(
        weights.v_template,
        rot_mats,
        weights.j_template,
        weights.parents,
        weights.skin_weights,
        weights.skin_indices,
    )

    # Vertices without translation (for pose-level supervision)
    vertices_wotrans = vertices

    if "trans" in params:
        trans = params["trans"]
        vertices = vertices + trans[:, None, :]

    return {
        "vertices": vertices,
        "vertices_wotrans": vertices_wotrans,
        "keypoints3d": posed_joints,
    }


def smooth_quats(quats: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    from .geometry import gaussian_kernel1d, quaternion_fix_continuity, slice_seq_with_padding, wavg_quaternion_markley

    if len(quats) == 0 or sigma <= 0:
        return quats.copy()

    q_all = quaternion_fix_continuity(torch.from_numpy(quats)).numpy()

    results = q_all.copy()
    truncate = 4.0
    order = 0
    lw = int(truncate * float(sigma) + 0.5)
    weights = gaussian_kernel1d(sigma=sigma, order=order, radius=lw)[::-1]
    kernel_len = len(weights)

    for fr in range(len(q_all)):
        cur_quats = slice_seq_with_padding(q_all, fr, kernel_len)  # (K,4)
        ref = cur_quats[kernel_len // 2 : kernel_len // 2 + 1]  # (1,4)
        dots = (cur_quats * ref).sum(axis=-1, keepdims=True)  # (K,1)
        cur_quats = np.where(dots < 0.0, -cur_quats, cur_quats)

        results[fr, :] = wavg_quaternion_markley(cur_quats, weights)

    return results.copy()


def smooth_rotation(
    quats: np.ndarray,
    # joint_names: List[str],
    # smooth_joints: List[str],
    sigma: float = 1.0,
) -> np.ndarray:
    from .geometry import quaternion_fix_continuity

    if quats.ndim == 4:
        is_batch = True
    else:
        is_batch = False
        quats = quats[None, ...]
    for b in range(quats.shape[0]):
        for j_idx in range(quats.shape[2]):
            cur_quats = quats[b, :, j_idx].copy()
            cur_quats_t = quaternion_fix_continuity(torch.from_numpy(cur_quats)).numpy()
            quats[b, :, j_idx] = smooth_quats(cur_quats_t, sigma=sigma)
    if not is_batch:
        quats = quats.squeeze(0)
    return quats


def decode_motion_from_latent(weights, latent: Tensor, apply_smoothing: bool = True) -> dict[str, Tensor]:
    std_zero = weights.std < 0.001
    std = torch.where(std_zero, torch.zeros_like(weights.std), weights.std)
    latent_denorm = latent * std + weights.mean
    return decode_o6dp(weights, latent_denorm, num_joints=22, rel_trans=False, apply_smoothing=apply_smoothing)


def decode_o6dp(weights, latent_denorm: torch.Tensor, num_joints: int, rel_trans: bool = False, apply_smoothing: bool = True) -> dict:
    device = weights.mean.device
    B, L = latent_denorm.shape[:2]
    nj = num_joints
    body_n = nj - 1
    if not rel_trans:
        transl = latent_denorm[..., 0:3].clone()
    else:
        transl = torch.cumsum(latent_denorm[..., 0:3].clone(), dim=1) / weights.output_mesh_fps
    root_rot6d = latent_denorm[..., 3:9].reshape(B, L, 1, 6).clone()
    body6d_start = 9
    body6d_end = body6d_start + body_n * 6
    body_rot6d_full = latent_denorm[..., body6d_start:body6d_end].clone().reshape(B, L, body_n, 6)
    left_hand_pose = right_hand_pose = None
    if nj == 52:
        body_rot6d = body_rot6d_full[:, :, :21, :].clone()
        left_hand_pose = body_rot6d_full[:, :, 21:36, :].clone()
        right_hand_pose = body_rot6d_full[:, :, 36:51, :].clone()
    else:
        body_rot6d = body_rot6d_full
    if left_hand_pose is not None and right_hand_pose is not None:
        body_full = torch.cat([body_rot6d, left_hand_pose, right_hand_pose], dim=2)
    else:
        body_full = body_rot6d
    rot6d = torch.cat([root_rot6d, body_full], dim=2)
    if apply_smoothing:
        rot6d_body = rot6d[:, :, :22, :]
        rot6d_fingers = rot6d[:, :, 22:, :]
        rot6d_body_smooth = smooth_rotation_6d(rot6d_body, sigma=1.0)
        rot6d_smooth = torch.cat([rot6d_body_smooth, rot6d_fingers], dim=2)
    else:
        rot6d_smooth = rot6d
    root_rotmat_smooth = rot6d_to_rotation_matrix(rot6d_smooth[:, :, 0, :])
    transl_fixed = transl.detach()
    if apply_smoothing:
        transl_smooth = smooth_with_savgol(transl_fixed.detach(), window_length=11, polyorder=5)
    else:
        transl_smooth = transl_fixed
    if weights.body_model is not None:
        with torch.no_grad():
            vertices_all = []
            k3d_all = []
            for bs in range(rot6d_smooth.shape[0]):
                out = infer_body_model(weights.body_model, {"rot6d": rot6d_smooth[bs], "trans": transl_smooth[bs]})
                vertices_all.append(out["vertices"])
                k3d_all.append(out["keypoints3d"])
            vertices = torch.stack(vertices_all, dim=0)
            k3d = torch.stack(k3d_all, dim=0)
        min_y = vertices[..., 1].amin(dim=(1, 2), keepdim=True)
        k3d = k3d.clone()
        k3d[..., 1] -= min_y
        transl_smooth = transl_smooth.clone()
        transl_smooth[..., 1] -= min_y.squeeze(-1).to(device)
    else:
        k3d = torch.zeros(B, L, nj, 3, device=device)
    return {
        "latent_denorm": latent_denorm.cpu().detach(),
        "keypoints3d": k3d.cpu().detach(),
        "rot6d": rot6d_smooth.cpu().detach(),
        "transl": transl_smooth.cpu().detach(),
        "root_rotations_mat": root_rotmat_smooth.cpu().detach(),
    }


def smooth_with_savgol(input: torch.Tensor, window_length: int = 9, polyorder: int = 5) -> torch.Tensor:
    if len(input.shape) == 2:
        is_batch = False
        input = input.unsqueeze(0)
    else:
        is_batch = True
    input_np = input.cpu().numpy()
    input_smooth_np = np.empty_like(input_np, dtype=np.float32)
    for b in range(input_np.shape[0]):
        for j in range(input_np.shape[2]):
            input_smooth_np[b, :, j] = savgol_filter(input_np[b, :, j], window_length, polyorder)
    input_smooth = torch.from_numpy(input_smooth_np).to(input)
    if not is_batch:
        input_smooth = input_smooth.squeeze(0)
    return input_smooth


def smooth_rotation_6d(input: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    def fix_time_continuity(q: Tensor, time_dim: int = -3):
        shape = q.shape
        qv = q.moveaxis(time_dim, 0).contiguous().view(shape[time_dim], -1, 4)
        qv = quaternion_fix_continuity(qv)
        return qv.view(shape[time_dim], *shape[:time_dim], *shape[time_dim + 1 :]).moveaxis(0, time_dim)

    RR = rot6d_to_rotation_matrix(input)
    qq = matrix_to_quaternion(RR)
    qq_np = fix_time_continuity(qq, time_dim=1).cpu().numpy()
    qq_s_np = smooth_rotation(qq_np, sigma=sigma)
    input_smooth = rotation_matrix_to_rot6d(quaternion_to_matrix(torch.from_numpy(qq_s_np)))
    return input_smooth.to(input.device)


def construct_smpl_data_dict(
    rot6d: Tensor,
    transl: Tensor,
    betas: Tensor | None = None,
    gender: str = "neutral",
    use_default_hand_mean_pose: bool = False,
    fps: int = 30,
) -> dict:
    rotation_matrix = rot6d_to_rotation_matrix(rot6d)
    angle_axis = rotation_matrix_to_angle_axis(rotation_matrix)
    left_hand_mean_pose = (
        torch.tensor(
            LEFT_HAND_MEAN_AA,
            device=angle_axis.device,
            dtype=angle_axis.dtype,
        )
        .unsqueeze(0)
        .repeat(angle_axis.shape[0], 1)
        .reshape(angle_axis.shape[0], -1, 3)
    )
    right_hand_mean_pose = (
        torch.tensor(
            RIGHT_HAND_MEAN_AA,
            device=angle_axis.device,
            dtype=angle_axis.dtype,
        )
        .unsqueeze(0)
        .repeat(angle_axis.shape[0], 1)
        .reshape(angle_axis.shape[0], -1, 3)
    )
    if angle_axis.shape[1] == 22:
        angle_axis = torch.cat(
            [
                angle_axis,
                left_hand_mean_pose,
                right_hand_mean_pose,
            ],
            dim=1,
        )
    elif angle_axis.shape[1] == 52:
        if use_default_hand_mean_pose:
            angle_axis = torch.cat(
                [
                    angle_axis[:, :22],
                    left_hand_mean_pose,
                    right_hand_mean_pose,
                ],
                dim=1,
            )
        else:
            pass

    assert angle_axis.shape[1] == 52, f"angle_axis should be 52, but got {angle_axis.shape[1]}"
    dump = {
        "betas": betas.cpu().numpy() if betas is not None else np.zeros((1, 16)),
        "gender": gender,
        "poses": angle_axis.cpu().numpy().reshape(angle_axis.shape[0], -1),
        "trans": transl.cpu().numpy(),
        "mocap_framerate": fps,
        "num_frames": angle_axis.shape[0],
        "Rh": angle_axis.cpu().numpy().reshape(angle_axis.shape[0], -1)[:, :3],
    }
    return dump


class HYMotionPostInfer:
    @staticmethod
    def infer(weights, latent):
        return decode_motion_from_latent(weights, latent)
