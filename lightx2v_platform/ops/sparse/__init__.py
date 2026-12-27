"""Platform defaults for the released TRELLIS sparse and image operators."""

from lightx2v_platform.base import global_var


def _get_operator(capability):
    from importlib import import_module

    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    path = getattr(PLATFORM_DEVICE_REGISTER[global_var.PLATFORM], capability, None)
    if path is None:
        return None
    module, name = path.rsplit(".", 1)
    return getattr(import_module(module), name)


def get_submanifold_override():
    return _get_operator("submanifold_conv3d")


def prepare_birefnet(model):
    wrapper = _get_operator("birefnet_wrapper")
    return wrapper(model).eval() if wrapper is not None else model


def get_trellis2_decoder():
    """Create a decoder plan for one 512 request on supported platforms."""
    factory = _get_operator("trellis2_decoder")
    return factory() if factory is not None else None
