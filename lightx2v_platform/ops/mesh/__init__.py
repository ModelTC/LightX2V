"""Mesh operations selected by the platform device capability."""

from importlib import import_module

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


def fill_mesh_holes(vertices, faces, max_hole_perimeter=3e-2):
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    path = getattr(platform, "mesh_hole_fill", "lightx2v_platform.ops.mesh.torch_mesh.fill_mesh_holes")
    module, name = path.rsplit(".", 1)
    device = vertices.device
    result = getattr(import_module(module), name)(vertices, faces, max_hole_perimeter)
    return tuple(value.to(device) for value in result)


def export_textured_mesh(result, path, **settings):
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    backend = getattr(platform, "textured_mesh_export", None)
    if backend is None:
        raise NotImplementedError("Textured GLB export is not available on this platform; use .npz for complete geometry/PBR voxel outputs, or .ply for geometry.")
    module, name = backend.rsplit(".", 1)
    return getattr(import_module(module), name)(result, path, **settings)


def default_mesh_extension():
    platform = PLATFORM_DEVICE_REGISTER[global_var.PLATFORM]
    return ".glb" if getattr(platform, "textured_mesh_export", None) else ".npz"
