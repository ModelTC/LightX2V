"""Official NPZ metadata, browser visualization and FBX motion exports."""

import json
import time
from html import escape
from importlib.resources import files
from pathlib import Path

import numpy as np
from loguru import logger

from ..infer.post_infer import construct_smpl_data_dict


def motion_timestamp():
    now = time.time()
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"{int((now % 1) * 1000):03d}"


def export_motion(result, text, original_text, output_dir, output_filename, output_format, fbx_template, fbx_available):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = motion_timestamp()
    basename = output_filename or timestamp
    if Path(basename).name != basename or basename in (".", ".."):
        raise ValueError("output_filename must be a filename, without directory components")
    rewritten = [text] if isinstance(text, str) else text
    count = result["rot6d"].shape[0]
    metadata = dict(timestamp=timestamp, text=original_text, text_rewrite=rewritten, num_samples=count, base_filename=basename)
    metadata_path = folder / f"{basename}_meta.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    smpl_data, npz_files = [], []
    for index in range(count):
        smpl = construct_smpl_data_dict(result["rot6d"][index].clone(), result["transl"][index].clone(), fps=30)
        arrays = dict(gender=np.array([smpl["gender"]], dtype=str))
        arrays.update({key: smpl[key] for key in ("Rh", "trans", "poses", "betas")})
        path = folder / f"{basename}_{index:03d}.npz"
        np.savez_compressed(path, **arrays)
        smpl_data.append(smpl)
        npz_files.append(str(path))
    frames = [
        [
            dict(
                id=index,
                gender=smpl["gender"],
                Rh=smpl["Rh"][frame : frame + 1].tolist(),
                Th=smpl["trans"][frame : frame + 1].tolist(),
                poses=smpl["poses"][frame : frame + 1].tolist(),
                shapes=smpl["betas"].tolist(),
            )
            for index, smpl in enumerate(smpl_data)
        ]
        for frame in range(result["rot6d"].shape[1])
    ]
    captions = "\n".join(f'<div class="caption-item">{escape(caption)}</div>' for caption in rewritten)
    caption_html = (
        f"""
    <div class="caption-overlay">
        <div class="motion-info" id="motion-info">
            <div class="captions-section">
                {captions}
            </div>
        </div>
    </div>
    """
        if rewritten
        else ""
    )
    template = files(__package__).joinpath("viewer.html").read_text(encoding="utf-8")
    html = template.replace("{{ smpl_data_json }}", json.dumps(frames, ensure_ascii=False)).replace("{{ caption_html }}", caption_html)
    fbx_files = []
    if output_format == "fbx" and not fbx_available:
        logger.warning("FBX SDK or skeleton template is unavailable; returning the native dict/NPZ output")
    if output_format == "fbx" and fbx_available:
        from .fbx import export_fbx

        for index, smpl in enumerate(smpl_data):
            path = folder / f"{basename}_{index:03d}.fbx"
            export_fbx(smpl, path, fbx_template)
            text_path = path.with_suffix(".txt")
            text_path.write_text(original_text if isinstance(original_text, str) else original_text[index], encoding="utf-8")
            fbx_files.extend((str(path), str(text_path)))
    return dict(motion=result, html=html, fbx_files=fbx_files, npz_files=npz_files, metadata_path=str(metadata_path))
