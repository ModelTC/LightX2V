# SPDX-License-Identifier: Apache-2.0
"""LightX2V MAGI-2 DiT networks (WeightModule-based official MAGI-2 and MAGI-2-preview/Refiner)."""

_EXPORTS = {
    "Magi2ArchConfig": ("arch_config", "Magi2ArchConfig"),
    "Magi2PreviewArchConfig": ("arch_config", "Magi2PreviewArchConfig"),
    "Magi2RefinerArchConfig": ("arch_config", "Magi2RefinerArchConfig"),
    "Magi2BaseModel": ("base_model", "Magi2BaseModel"),
    "Magi2Model": ("model", "Magi2Model"),
    "Magi2PreviewModel": ("preview_model", "Magi2PreviewModel"),
    "Magi2RefinerModel": ("refiner_model", "Magi2RefinerModel"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attr_name = target
    module = __import__(f"{__name__}.{module_name}", fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
