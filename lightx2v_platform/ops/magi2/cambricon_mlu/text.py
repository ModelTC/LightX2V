# SPDX-License-Identifier: Apache-2.0
"""Stage Qwen checkpoint shards on MLU."""

from contextlib import contextmanager

from lightx2v.models.input_encoders.hf.magi2.joint_qwen35_encoder import Magi2JointQwen35Encoder

from .safetensors_prefetch import staged_files


class MluJointQwen35Encoder(Magi2JointQwen35Encoder):
    def __init__(self, *, direct_io_workers=0, **kwargs):
        self.direct_io_workers = min(4, direct_io_workers)
        super().__init__(**kwargs)

    @contextmanager
    def _open_shard(self, path, **kwargs):
        with staged_files([path], readers=self.direct_io_workers) as open_file, open_file(path, **kwargs) as handle:
            yield handle
