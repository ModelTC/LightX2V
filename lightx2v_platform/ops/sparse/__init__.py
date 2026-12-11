"""Platform defaults for the released TRELLIS sparse and image operators."""

from lightx2v_platform.base import global_var


def get_submanifold_override():
    from importlib import import_module

    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    path = getattr(PLATFORM_DEVICE_REGISTER[global_var.PLATFORM], "submanifold_conv3d", None)
    if path is None:
        return None
    module, name = path.rsplit(".", 1)
    return getattr(import_module(module), name)
