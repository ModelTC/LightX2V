# SPDX-License-Identifier: Apache-2.0
__all__ = ["Magi2PreviewRunner", "Magi2Runner"]


def __getattr__(name: str):
    if name == "Magi2Runner":
        from .magi2_runner import Magi2Runner

        globals()[name] = Magi2Runner
        return Magi2Runner
    if name == "Magi2PreviewRunner":
        from .preview_runner import Magi2PreviewRunner

        globals()[name] = Magi2PreviewRunner
        return Magi2PreviewRunner
    raise AttributeError(name)
