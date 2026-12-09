# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
"""Fixed skeleton buffers loaded from the external model assets."""

from pathlib import Path

import numpy as np
import torch


def load_model_data(model_path):
    """
    Load wooden model data from binary files.

    Args:
        model_path: path to the directory containing .bin files

    Returns:
        dict containing:
            - v_template: (V, 3) vertex template
            - j_template: (J, 3) joint template
            - skin_weights: (V, 4) skin weights
            - skin_indices: (V, 4) skin indices
            - parents: (J,) parent indices (kintree)
    """
    model_path = Path(model_path)

    # Load vertex template: (V*3,) -> (V, 3)
    with open(model_path / "v_template.bin", "rb") as f:
        v_template_flat = np.frombuffer(f.read(), dtype=np.float32)
    num_verts = len(v_template_flat) // 3
    v_template = v_template_flat.reshape(num_verts, 3)

    # Load joint template: (J*3,) -> (J, 3)
    with open(model_path / "j_template.bin", "rb") as f:
        j_template_flat = np.frombuffer(f.read(), dtype=np.float32)
    num_joints = len(j_template_flat) // 3
    j_template = j_template_flat.reshape(num_joints, 3)

    # Load skin weights: (V*4,) -> (V, 4), 4 bones per vertex
    with open(model_path / "skinWeights.bin", "rb") as f:
        skin_weights_flat = np.frombuffer(f.read(), dtype=np.float32)
    skin_weights = skin_weights_flat.reshape(num_verts, 4)

    # Load skin indices: (V*4,) -> (V, 4), 4 bone indices per vertex
    with open(model_path / "skinIndice.bin", "rb") as f:
        skin_indices_flat = np.frombuffer(f.read(), dtype=np.uint16)
    skin_indices = skin_indices_flat.reshape(num_verts, 4).astype(np.int64)

    # Load kintree (parent indices): (J,)
    with open(model_path / "kintree.bin", "rb") as f:
        parents = np.frombuffer(f.read(), dtype=np.int32)

    return {
        "v_template": v_template,
        "j_template": j_template,
        "skin_weights": skin_weights,
        "skin_indices": skin_indices,
        "parents": parents,
        "num_joints": num_joints,
        "num_verts": num_verts,
    }


class SkeletonWeights(torch.nn.Module):
    """
    Wooden character mesh model that loads from binary files.
    Uses simple LBS without shape blending (fixed skeleton).
    """

    def __init__(self, model_path=None):
        torch.nn.Module.__init__(self)

        # Load model data from .bin files
        if model_path is None:
            raise ValueError("HY-Motion requires an external wooden skeleton directory; provide body_model_path through the model configuration")
        model = load_model_data(model_path)

        # Register buffers like original SMPLMesh
        v_template = torch.tensor(model["v_template"], dtype=torch.float32)
        self.register_buffer("v_template", v_template)

        j_template = torch.tensor(model["j_template"], dtype=torch.float32)
        self.register_buffer("j_template", j_template)

        skin_weights = torch.tensor(model["skin_weights"], dtype=torch.float32)
        self.register_buffer("skin_weights", skin_weights)

        skin_indices = torch.tensor(model["skin_indices"], dtype=torch.long)
        self.register_buffer("skin_indices", skin_indices)

        parents = torch.tensor(model["parents"], dtype=torch.long)
        self.register_buffer("parents", parents)

        # Store non-buffer attributes
        self.num_joints = model["num_joints"]
        self.num_verts = model["num_verts"]
