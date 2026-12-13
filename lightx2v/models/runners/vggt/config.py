from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    """VGGT uses the released architecture and defaults defined in code."""
    return merge_config({}, deployment_config | {"task": deployment_config.get("task") or "recon"})
