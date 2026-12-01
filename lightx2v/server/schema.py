from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from ..utils.generate_task_id import generate_task_id


def hide_request_defaults(schema, *, keep_defaults=()):
    """Omitted overrides use runner defaults; retain documented protocol defaults."""
    for name, field_schema in schema["properties"].items():
        if name not in keep_defaults:
            field_schema.pop("default", None)


class UsageInputTokensDetails(BaseModel):
    image_tokens: int = 0
    text_tokens: int = 0


class UsageOutputTokensDetails(BaseModel):
    image_tokens: int = 0
    text_tokens: int = 0


class Usage(BaseModel):
    input_tokens: int
    input_tokens_details: UsageInputTokensDetails
    output_tokens: int
    total_tokens: int
    output_tokens_details: UsageOutputTokensDetails


class TalkObject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio: str = Field(..., description="Audio path")
    mask: str = Field(..., description="Mask path")


class TaskRequest(BaseModel):
    """HTTP envelope. Only submitted fields become runner overrides.

    Schema defaults initialize this envelope; inference defaults come from the
    runner's startup config and InputInfo, not from omitted HTTP fields.
    """

    model_config = ConfigDict(extra="forbid", json_schema_extra=lambda schema: hide_request_defaults(schema))

    task_id: str = Field(default_factory=generate_task_id, description="Task ID (auto-generated)")
    task: Optional[str] = Field(None, description="Required for multi-task runners; single-task services use their only supported task")
    save_result_path: Optional[str] = Field(None, description="Output path; omitted or null skips file saving")
    seed: Optional[int] = Field(None, description="Non-negative seed; omitted or null defaults to 42")

    def get(self, key, default=None):
        return getattr(self, key, default)


class BaseTaskRequest(TaskRequest):
    prompt: str = Field("", description="Generation prompt")
    negative_prompt: Optional[str] = Field("", description="Negative prompt")
    image_path: str = Field("", description="Base64 encoded image or URL")
    last_frame_path: str = Field("", description="Last frame image path (base64, or local path)")
    image_mask_path: str = Field("", description="Mask image path (supports URL, base64, or local path)")
    presigned_url: str = Field("", description="Optional presigned URL for uploading final sync result")
    reuse: bool = Field(False, description="Reuse the previous successful request")
    size: list[int] = Field([], description="Output size in pixels: [height, width]")
    lora_name: Optional[str] = Field(None, description="LoRA filename to load from lora_dir, None to disable LoRA")
    lora_strength: float = Field(1.0, description="LoRA strength")


class ReconstructionTaskRequest(TaskRequest):
    input_path: str | list[str] = Field(..., min_length=1, description="Server-local image file, image directory, or ordered list of image files")
    prediction_mode: Optional[Literal["Pointmap Branch", "Depthmap and Camera Branch"]] = Field(None, description="VGGT GLB branch; defaults to Depthmap and Camera Branch")
    preprocess_mode: Optional[Literal["crop", "pad", "square"]] = Field(None, description="Official preprocessing mode; defaults to crop")
    query_points: Optional[list[list[float]] | list[list[list[float]]]] = Field(None, description="Optional [N,2] or [B,N,2] tracking queries in preprocessed image pixel coordinates")
    conf_thres: Optional[float] = Field(None, ge=0, le=100, description="Percentage of low-confidence points to filter from GLB; defaults to 50")
    filter_by_frames: Optional[str] = Field(None, pattern=r"^(all|All|[0-9]+(:.*)?)$", description="GLB frame selection: all, an index, or index:filename")
    mask_black_bg: Optional[bool] = Field(None, description="Filter black pixels from GLB")
    mask_white_bg: Optional[bool] = Field(None, description="Filter white pixels from GLB")
    show_cam: Optional[bool] = Field(None, description="Include camera meshes in GLB; defaults to true")
    mask_sky: Optional[bool] = Field(None, description="Filter sky from GLB using a local ONNX model")
    skyseg_model_path: Optional[str] = Field(None, description="Server-local skyseg.onnx path; required when mask_sky is true")

    @field_validator("save_result_path")
    @classmethod
    def validate_output_path(cls, value):
        if value and Path(value).suffix not in {"", ".npz", ".glb"}:
            raise ValueError("Reconstruction output must use the .npz or .glb extension")
        return value


class VideoTaskRequest(BaseTaskRequest):
    action_prompts: dict[str, Any] | list[Any] | None = Field(None, description="MiniMax-H3 causal action cues: seconds -> actions, or a list of timed actions")
    num_frames: Optional[int] = Field(
        None,
        description="Number of output frames; defaults to the startup config",
    )
    reuse_prefix_segments: int = Field(
        0,
        ge=0,
        description="Number of prefix segments to reuse from the previous successful request",
    )
    video_path: str = Field("", description="Server-local input video path; comma-separated paths for multiple references")
    sr_ratio: float = Field(2.0, gt=0, description="Super-resolution scale factor (SeedVR: capped by size area; SwiftVR: used when size is not set)")
    match_target_size: Optional[bool] = Field(None, description="Crop or resize output to size (SeedVR SR only)")
    audio_path: str = Field("", description="Input audio path (Wan-Audio)")
    video_duration: float = Field(5, description="Video duration in seconds (Wan-Audio)")
    resize_mode: Optional[str] = Field(None, description="Image and mask resize mode for seko_talk s2v/rs2v; defaults to the startup config")
    fixed_area: Optional[str] = Field(None, description="480p, 720p, or 1080p for seko_talk area/min-side resizing; defaults to the startup config")
    talk_objects: Optional[list[TalkObject]] = Field(None, description="Talk objects (Wan-Audio)")
    ref_image_paths: list[str] = Field(default_factory=list, description="VACE reference images as base64, URL, or server-local paths")
    ref_video_prompt: Optional[str] = Field(None, description="Prompt describing the driving video for Wan-Animate-2")
    pose_video_path: Optional[str] = Field(None, description="Server-local pose video path")
    face_video_path: Optional[str] = Field(None, description="Server-local face video path")
    background_video_path: Optional[str] = Field(None, description="Server-local background video path")
    mask_path: Optional[str] = Field(None, description="Server-local mask video path for VACE or animation replacement")
    pose: str | dict[str, Any] | None = Field(None, description="Action string, server-local pose JSON path, or WorldPlay pose object")
    action_path: Optional[str] = Field(None, description="Server-local action file or control directory")
    state_path: Optional[str] = Field(None, description="Server-local robot state file")
    action_mode: Optional[str] = Field(None, description="Cosmos3 action mode")
    domain_name: Optional[str] = Field(None, description="Cosmos3 embodiment domain")
    view_point: Optional[str] = Field(None, description="Cosmos3 viewpoint")
    save_action_path: Optional[str] = Field(None, description="Action output path, resolved by the runner")
    image_strength: float | list[float] | None = Field(None, description="LTX image conditioning strength, shared or per image")
    image_frame_indices: Optional[list[int]] = Field(None, description="LTX pixel frame index for each conditioning image")
    reference_video_strength: Optional[float] = Field(None, description="LTX reference-video conditioning strength")
    reference_video_frame_cap: Optional[int] = Field(None, description="Maximum number of LTX reference-video frames")
    mux_audio_video_path: Optional[str] = Field(None, description="Server-local media file whose audio is muxed into the saved LTX video")


class ImageTaskRequest(BaseTaskRequest):
    # Sync image APIs return PNG bytes without requiring an output file.
    _prefer_memory_result: bool = PrivateAttr(default=False)

    aspect_ratio: str = Field("16:9", description="Output aspect ratio; when omitted, the runner uses its startup/default sizing rules")
    resolution: Optional[int] = Field(None, gt=0, description="Qwen-Image-2.1 reference/automatic output resolution; defaults to the startup config")
    i2i_denoise_strength: Optional[float] = Field(None, description="Single-image I2I edit denoising strength in [0.0, 1.0]; omit to keep existing behavior")
    inpaint_blur_sigma: Optional[float] = Field(None, description="Flux2 inpainting mask blur sigma")
    inpaint_blur_size: Optional[int] = Field(None, description="Flux2 inpainting mask blur kernel size")
    sr_ratio: float = Field(2.0, gt=0, description="Super-resolution scale factor (SeedVR: capped by size area; SwiftVR: used when size is not set)")
    match_target_size: Optional[bool] = Field(None, description="Crop or resize output to size (SeedVR SR only)")
    keep_aspect_ratio: Optional[bool] = Field(None, description="Preserve a single HiDream reference image's aspect ratio")
    layout_bboxes: Optional[str] = Field(None, description="HiDream layout boxes as a JSON string or server-local JSON file path")
    align_image_size: Optional[bool] = Field(None, description="Align HunyuanImage3 reference image sizes during inference")


class TaskStatusMessage(BaseModel):
    task_id: str = Field(..., description="Task ID")


class TaskResponse(BaseModel):
    task_id: str
    task_status: str
    save_result_path: Optional[str]
    # Filled after image generation in-process; never serialized in JSON responses.
    result_png: Optional[bytes] = Field(default=None, exclude=True)
    usage: Optional[Usage] = Field(default=None, exclude=True)


class StopTaskResponse(BaseModel):
    stop_status: str
    reason: str
