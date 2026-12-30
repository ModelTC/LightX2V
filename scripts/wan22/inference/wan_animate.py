"""Run Wan2.2 Animate with prepared pose and face videos.

Follow tools/preprocess/wan_animate/SKILL.md to create the condition directory.
Set the four-step LoRA path in the 4090D config and ref_image_paths to the original character image. Preprocessing does not create src_ref.png.
"""

import json
from pathlib import Path

from lightx2v import LightX2VPipeline

config = json.loads((Path(__file__).resolve().parents[3] / "configs/wan22/4090/wan22_animate_4090d.json").read_text())
config.update(
    {
        "model_path": "/path/to/Wan2.2-Animate-14B",
        "model_cls": "wan2.2_animate",
        "task": "animate",
    }
)

with LightX2VPipeline(config) as pipe:
    seed = 42
    prompt = "视频中的人在做动作"
    pose_video_path = "/path/to/LightX2V/save_results/animate/process_results/src_pose.mp4"
    face_video_path = "/path/to/LightX2V/save_results/animate/process_results/src_face.mp4"
    ref_image_paths = ["/path/to/LightX2V/save_results/animate/process_results/src_ref.png"]
    save_result_path = "/path/to/save_results/output.mp4"

    pipe.generate(
        seed=seed,
        pose_video_path=pose_video_path,
        face_video_path=face_video_path,
        ref_image_paths=ref_image_paths,
        prompt=prompt,
        save_result_path=save_result_path,
    )
