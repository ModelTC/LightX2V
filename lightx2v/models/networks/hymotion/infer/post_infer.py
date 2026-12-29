# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
"""Motion decoding, temporal smoothing, skeleton skinning and SMPL-format export."""

import numpy as np
import torch
import torch.nn.functional as F
from hymotion.utils.geometry import rotation_matrix_to_rot6d
from scipy.signal import savgol_filter
from torch import Tensor

from lightx2v_platform.ops.hymotion import smooth_quaternions

from .geometry import gaussian_kernel1d, matrix_to_quaternion, quaternion_to_matrix, rot6d_to_rotation_matrix, rotation_matrix_to_angle_axis, wavg_quaternion_markley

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

    skin_weights_expanded = skin_weights.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, V, 4, 1, 1)
    skin_weights_expanded = skin_weights_expanded.expand(batch_size, -1, -1, 4, 4)  # (B, V, 4, 4, 4)

    weighted_transforms = (vertex_transforms * skin_weights_expanded).sum(dim=2)  # (B, V, 4, 4)

    v_homo = F.pad(v_template, [0, 1], value=1.0)  # (V, 4)
    vertices = torch.einsum("bvcd,vd->bvc", weighted_transforms[..., :3, :], v_homo)  # (B, V, 3)

    return vertices, posed_joints


def infer_body_model(weights, rot6d, transl):
    batch_size = rot6d.shape[0]
    rot_mats = rot6d_to_rotation_matrix(rot6d).view(batch_size, -1, 3, 3)
    missing_joints = weights.num_joints - rot_mats.shape[1]
    eye = torch.eye(3, device=rot_mats.device, dtype=rot_mats.dtype)[None, None].repeat(batch_size, missing_joints, 1, 1)
    rot_mats = torch.cat([rot_mats, eye], dim=1)
    vertices, joints = simple_lbs(weights.v_template, rot_mats, weights.j_template, weights.parents, weights.skin_weights, weights.skin_indices)
    return vertices + transl[:, None, :], joints


def decode_motion_from_latent(weights, latent: Tensor) -> dict[str, Tensor]:
    std = torch.where(weights.std < 0.001, torch.zeros_like(weights.std), weights.std)
    return decode_motion(weights, latent * std + weights.mean)


def decode_motion(weights, latent_denorm: Tensor) -> dict[str, Tensor]:
    """Decode the released 22-joint absolute-translation representation."""
    batch_size, length = latent_denorm.shape[:2]
    transl = latent_denorm[..., :3].clone()
    root_rot6d = latent_denorm[..., 3:9].reshape(batch_size, length, 1, 6).clone()
    body_rot6d = latent_denorm[..., 9:135].clone().reshape(batch_size, length, 21, 6)
    rot6d = torch.cat([root_rot6d, body_rot6d], dim=2)
    rot6d_smooth = smooth_rotation_6d(rot6d)
    root_rotmat = rot6d_to_rotation_matrix(rot6d_smooth[:, :, 0, :])
    transl_smooth = smooth_with_savgol(transl.detach(), window_length=11, polyorder=5)
    vertices_all, joints_all = [], []
    for batch in range(batch_size):
        vertices, joints = infer_body_model(weights.body_model, rot6d_smooth[batch], transl_smooth[batch])
        vertices_all.append(vertices)
        joints_all.append(joints)
    vertices = torch.stack(vertices_all)
    joints = torch.stack(joints_all)
    min_y = vertices[..., 1].amin(dim=(1, 2), keepdim=True)
    joints = joints.clone()
    joints[..., 1] -= min_y
    transl_smooth = transl_smooth.clone()
    transl_smooth[..., 1] -= min_y.squeeze(-1).to(weights.mean.device)
    return {
        "latent_denorm": latent_denorm.cpu().detach(),
        "keypoints3d": joints.cpu().detach(),
        "rot6d": rot6d_smooth.cpu().detach(),
        "transl": transl_smooth.cpu().detach(),
        "root_rotations_mat": root_rotmat.cpu().detach(),
    }


def smooth_with_savgol(input: torch.Tensor, window_length: int = 9, polyorder: int = 5) -> torch.Tensor:
    """Smooth batched translations shaped [B, F, 3]."""
    input_np = input.cpu().numpy()
    input_smooth_np = np.empty_like(input_np, dtype=np.float32)
    for b in range(input_np.shape[0]):
        for j in range(input_np.shape[2]):
            input_smooth_np[b, :, j] = savgol_filter(input_np[b, :, j], window_length, polyorder)
    input_smooth = torch.from_numpy(input_smooth_np).to(input)
    return input_smooth


def smooth_rotation_6d(rotations: Tensor) -> Tensor:
    """Smooth every joint over the original nine-frame Gaussian window."""
    quats = matrix_to_quaternion(rot6d_to_rotation_matrix(rotations))
    matrices = quaternion_to_matrix(smooth_quaternions(quats, _smooth_quaternions_cpu))
    return rotation_matrix_to_rot6d(matrices).to(rotations.device)


def _smooth_quaternions_cpu(quats: Tensor) -> Tensor:
    quats = quats.cpu().numpy()
    radius = 4
    weights = gaussian_kernel1d(sigma=1.0, radius=radius)
    padded = np.pad(quats, ((0, 0), (radius, radius), (0, 0), (0, 0)), mode="edge")
    smoothed = np.empty_like(quats)
    for batch in range(quats.shape[0]):
        for joint in range(quats.shape[2]):
            for frame in range(quats.shape[1]):
                window = padded[batch, frame : frame + len(weights), joint]
                smoothed[batch, frame, joint] = wavg_quaternion_markley(window, weights)
    return torch.from_numpy(smoothed)


def construct_smpl_data_dict(rot6d: Tensor, transl: Tensor) -> dict:
    """Export the model's body motion with the native mean hand poses."""
    rotation_matrix = rot6d_to_rotation_matrix(rot6d)
    angle_axis = rotation_matrix_to_angle_axis(rotation_matrix)
    left_hand = torch.tensor(LEFT_HAND_MEAN_AA, device=angle_axis.device, dtype=angle_axis.dtype).unsqueeze(0).repeat(angle_axis.shape[0], 1).reshape(angle_axis.shape[0], -1, 3)
    right_hand = torch.tensor(RIGHT_HAND_MEAN_AA, device=angle_axis.device, dtype=angle_axis.dtype).unsqueeze(0).repeat(angle_axis.shape[0], 1).reshape(angle_axis.shape[0], -1, 3)
    angle_axis = torch.cat([angle_axis, left_hand, right_hand], dim=1)
    poses = angle_axis.cpu().numpy().reshape(angle_axis.shape[0], -1)
    return {
        "betas": np.zeros((1, 16)),
        "gender": "neutral",
        "poses": poses,
        "trans": transl.cpu().numpy(),
        "Rh": poses[:, :3],
    }
