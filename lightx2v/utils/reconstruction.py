# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.

"""CPU reconstruction and scene export shared by image-to-3D runners.

Camera and sky helpers are reused from the existing WorldMirror visual utilities,
which reference facebookresearch/vggt.
"""

import copy
import os

import numpy as np


def unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam):
    """Unproject [S,H,W,1] depth to world points with VGGT's NumPy arithmetic."""
    world_points = []
    for depth, extrinsic, intrinsic in zip(depth_map, extrinsics_cam, intrinsics_cam):
        depth = depth.squeeze(-1)
        height, width = depth.shape
        assert intrinsic.shape == (3, 3), "Intrinsic matrix must be 3x3"
        assert intrinsic[0, 1] == 0 and intrinsic[1, 0] == 0, "Intrinsic matrix must have zero skew"
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        camera_points = np.stack(((u - intrinsic[0, 2]) * depth / intrinsic[0, 0], (v - intrinsic[1, 2]) * depth / intrinsic[1, 1], depth), axis=-1).astype(np.float32)
        rotation = np.transpose(extrinsic[None, :3, :3], (0, 2, 1))
        translation = -np.matmul(rotation, extrinsic[None, :3, 3:])
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = rotation[0]
        camera_to_world[:3, 3:] = translation[0]
        world_points.append(np.dot(camera_points, camera_to_world[:3, :3].T) + camera_to_world[:3, 3])
    return np.stack(world_points, axis=0)


def predictions_to_glb(
    predictions,
    conf_thres=50.0,
    filter_by_frames="all",
    mask_black_bg=False,
    mask_white_bg=False,
    show_cam=True,
    prediction_mode="Predicted Pointmap",
    sky_masks=None,
):
    """Build VGGT's colored point cloud and camera scene from unbatched arrays.

    Confidence is a percentile, not an absolute score. Filtering and scene
    alignment affect this visualization only; raw predictions are kept intact.
    """
    import matplotlib
    import trimesh
    from scipy.spatial.transform import Rotation

    if "Pointmap" in prediction_mode and "world_points" in predictions:
        points = predictions["world_points"]
        confidence = predictions.get("world_points_conf", np.ones_like(points[..., 0]))
    else:
        points = predictions["world_points_from_depth"]
        confidence = predictions.get("depth_conf", np.ones_like(points[..., 0]))
    if conf_thres is None:
        conf_thres = 10.0
    if not 0 <= conf_thres <= 100:
        raise ValueError("conf_thres must be between 0 and 100")

    images, camera_matrices = predictions["images"], predictions["extrinsic"]
    if sky_masks is not None:
        confidence = confidence * (sky_masks > 0.1).astype(np.float32)
    frame = None
    if filter_by_frames not in {"all", "All"}:
        try:
            frame = int(filter_by_frames.split(":")[0])
        except (ValueError, IndexError):
            pass
    if frame is not None:
        points, confidence = points[frame][None], confidence[frame][None]
        images, camera_matrices = images[frame][None], camera_matrices[frame][None]

    vertices = points.reshape(-1, 3)
    colors = np.transpose(images, (0, 2, 3, 1)) if images.ndim == 4 and images.shape[1] == 3 else images
    colors = (colors.reshape(-1, 3) * 255).astype(np.uint8)
    confidence = confidence.reshape(-1)
    threshold = 0.0 if conf_thres == 0 else np.percentile(confidence, conf_thres)
    keep = (confidence >= threshold) & (confidence > 1e-5)
    if mask_black_bg:
        keep &= colors.sum(axis=1) >= 16
    if mask_white_bg:
        keep &= ~((colors[:, 0] > 240) & (colors[:, 1] > 240) & (colors[:, 2] > 240))
    vertices, colors = vertices[keep], colors[keep]
    if vertices.size == 0:
        # Retain the upstream empty-scene placeholder behavior.
        vertices, colors, scene_scale = np.array([[1, 0, 0]]), np.array([[255, 255, 255]]), 1
    else:
        scene_scale = np.linalg.norm(np.percentile(vertices, 95, axis=0) - np.percentile(vertices, 5, axis=0))

    scene = trimesh.Scene()
    scene.add_geometry(trimesh.PointCloud(vertices=vertices, colors=colors))
    extrinsics = np.zeros((len(camera_matrices), 4, 4))
    extrinsics[:, :3, :4] = camera_matrices
    extrinsics[:, 3, 3] = 1
    if show_cam:
        colormap = matplotlib.colormaps.get_cmap("gist_rainbow")
        for index, world_to_camera in enumerate(extrinsics):
            color = tuple(int(255 * value) for value in colormap(index / len(extrinsics))[:3])
            integrate_camera_into_scene(scene, np.linalg.inv(world_to_camera), color, scene_scale)
    opengl = np.diag([1.0, -1.0, -1.0, 1.0])
    alignment = np.eye(4)
    alignment[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    scene.apply_transform(np.linalg.inv(extrinsics[0]) @ opengl @ alignment)
    return scene


def segment_sky(image_or_path, onnx_session):
    """
    Segments sky from an image using an ONNX model.
    Thanks for the great model provided by https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing

    Args:
        image_or_path: Path to input image (str) or BGR numpy array (H, W, 3)
        onnx_session: ONNX runtime session with loaded model

    Returns:
        np.ndarray: Binary mask where 255 indicates non-sky regions
    """

    import cv2

    if isinstance(image_or_path, (str, os.PathLike)):
        image = cv2.imread(str(image_or_path))
    else:
        image = image_or_path
    result_map = run_skyseg(onnx_session, [320, 320], image)
    # resize the result_map to the original image size
    result_map_original = cv2.resize(result_map, (image.shape[1], image.shape[0]))

    # Fix: Invert the mask so that 255 = non-sky, 0 = sky
    # The model outputs low values for sky, high values for non-sky
    output_mask = np.zeros_like(result_map_original)
    output_mask[result_map_original < 32] = 255  # Use threshold of 32
    return output_mask


def run_skyseg(onnx_session, input_size, image):
    """
    Runs sky segmentation inference using ONNX model.

    Args:
        onnx_session: ONNX runtime session
        input_size: Target size for model input (width, height)
        image: Input image in BGR format

    Returns:
        np.ndarray: Segmentation mask
    """

    # Pre process:Resize, BGR->RGB, Transpose, PyTorch standardization, float32 cast
    import cv2

    temp_image = copy.deepcopy(image)
    resize_image = cv2.resize(temp_image, dsize=(input_size[0], input_size[1]))
    x = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
    x = np.array(x, dtype=np.float32)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    x = (x / 255 - mean) / std
    x = x.transpose(2, 0, 1)
    x = x.reshape(-1, 3, input_size[0], input_size[1]).astype("float32")

    # Inference
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    onnx_result = onnx_session.run([output_name], {input_name: x})

    # Post process
    onnx_result = np.array(onnx_result).squeeze()
    min_value = np.min(onnx_result)
    max_value = np.max(onnx_result)
    onnx_result = (onnx_result - min_value) / (max_value - min_value)
    onnx_result *= 255
    onnx_result = onnx_result.astype("uint8")

    return onnx_result


def integrate_camera_into_scene(
    scene,
    camera_transform: np.ndarray,
    camera_color: tuple,
    scale_factor: float,
):
    """
    Adds a camera visualization mesh to the 3D scene.

    Args:
        scene (trimesh.Scene): The 3D scene to add the camera visualization.
        camera_transform (np.ndarray): 4x4 transformation matrix for camera positioning.
        camera_color (tuple): RGB color tuple for the camera mesh.
        scale_factor (float): Scaling factor for the camera size relative to scene.
    """
    # Define camera dimensions based on scene scale
    import trimesh
    from scipy.spatial.transform import Rotation

    camera_base_width = scale_factor * 0.05
    camera_cone_height = scale_factor * 0.1

    # Create base cone geometry for camera representation
    base_cone = trimesh.creation.cone(camera_base_width, camera_cone_height, sections=4)

    # Setup rotation transformation (45 degrees around z-axis)
    z_rotation_matrix = np.eye(4)
    z_rotation_matrix[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    z_rotation_matrix[2, 3] = -camera_cone_height

    # Setup OpenGL coordinate system conversion
    opengl_coord_transform = np.eye(4)
    opengl_coord_transform[1, 1] = -1  # Flip Y axis
    opengl_coord_transform[2, 2] = -1  # Flip Z axis

    # Combine all transformations
    final_transform = camera_transform @ opengl_coord_transform @ z_rotation_matrix

    # Create slight rotation for mesh variation
    minor_rotation = np.eye(4)
    minor_rotation[:3, :3] = Rotation.from_euler("z", 2, degrees=True).as_matrix()

    # Generate multiple vertex sets for complex camera geometry
    original_vertices = base_cone.vertices
    scaled_vertices = 0.95 * original_vertices
    rotated_vertices = apply_transformation_to_points(minor_rotation, original_vertices)

    # Combine all vertex sets
    all_vertices = np.concatenate([original_vertices, scaled_vertices, rotated_vertices])

    # Transform vertices to final position
    transformed_vertices = apply_transformation_to_points(final_transform, all_vertices)

    # Generate faces for the complete camera mesh
    camera_faces = generate_camera_mesh_faces(base_cone)

    # Create and configure the camera mesh
    camera_mesh = trimesh.Trimesh(vertices=transformed_vertices, faces=camera_faces)
    camera_mesh.visual.face_colors[:, :3] = camera_color

    # Add the camera mesh to the scene
    scene.add_geometry(camera_mesh)


def apply_transformation_to_points(transform_matrix: np.ndarray, point_array: np.ndarray, output_dim: int = None) -> np.ndarray:
    """
    Applies a 4x4 transformation matrix to a collection of 3D points.

    Args:
        transform_matrix (np.ndarray): 4x4 transformation matrix to apply.
        point_array (np.ndarray): Array of points to transform.
        output_dim (int, optional): Target dimension for output points.

    Returns:
        np.ndarray: Array of transformed points.
    """
    point_array = np.asarray(point_array)
    original_shape = point_array.shape[:-1]
    target_dim = output_dim or point_array.shape[-1]

    # Transpose transformation matrix for matrix multiplication
    transposed_transform = transform_matrix.swapaxes(-1, -2)

    # Apply rotation/scaling and translation components
    transformed_points = point_array @ transposed_transform[..., :-1, :] + transposed_transform[..., -1:, :]

    # Extract desired dimensions and restore original shape
    final_result = transformed_points[..., :target_dim].reshape(*original_shape, target_dim)
    return final_result


def generate_camera_mesh_faces(base_cone_mesh):
    """
    Generates face indices for a complex camera mesh composed of multiple cone layers.

    Args:
        base_cone_mesh (trimesh.Trimesh): Base cone geometry used as template.

    Returns:
        np.ndarray: Array of face indices defining the camera mesh topology.
    """
    face_indices = []
    vertex_count_per_cone = len(base_cone_mesh.vertices)

    # Process each face of the base cone
    for triangle_face in base_cone_mesh.faces:
        # Skip faces that include the cone tip (vertex 0)
        if 0 in triangle_face:
            continue

        # Get vertex indices for current triangle
        vertex_a, vertex_b, vertex_c = triangle_face

        # Calculate corresponding vertices in second and third cone layers
        vertex_a_layer2, vertex_b_layer2, vertex_c_layer2 = triangle_face + vertex_count_per_cone
        vertex_a_layer3, vertex_b_layer3, vertex_c_layer3 = triangle_face + 2 * vertex_count_per_cone

        # Create connecting faces between cone layers
        connecting_faces = [
            (vertex_a, vertex_b, vertex_b_layer2),
            (vertex_a, vertex_a_layer2, vertex_c),
            (vertex_c_layer2, vertex_b, vertex_c),
            (vertex_a, vertex_b, vertex_b_layer3),
            (vertex_a, vertex_a_layer3, vertex_c),
            (vertex_c_layer3, vertex_b, vertex_c),
        ]

        face_indices.extend(connecting_faces)

    # Add reverse-winding faces for proper mesh closure
    reversed_faces = [(vertex_c, vertex_b, vertex_a) for vertex_a, vertex_b, vertex_c in face_indices]
    face_indices.extend(reversed_faces)

    return np.array(face_indices)
