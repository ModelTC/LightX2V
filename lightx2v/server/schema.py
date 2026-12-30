import secrets
import string
from typing import Annotated, ClassVar, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from lightx2v.common.request import get_input_value
from lightx2v.models.runners.registry import get_model_spec
from lightx2v.models.runners.request_args import create_request_model


def generate_task_id():
    alphabet = string.ascii_uppercase + string.digits
    return "-".join("".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(5))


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
    default_save_result_path: ClassVar[str | None] = None

    _required_output: str | None = PrivateAttr(default=None)
    _prefer_memory_result: bool = PrivateAttr(default=False)

    task_id: str = Field(default_factory=generate_task_id, description="Task ID (auto-generated)")
    image_mask_path: str = Field("", description="Mask image path (URL, base64, or local path)")
    presigned_url: str = Field("", description="Optional presigned URL for uploading final sync result")
    reuse: bool = Field(False, description="Reuse the previous successful request")
    lora_name: Optional[str] = Field(None, description="LoRA filename to load from lora_dir, None to disable LoRA")
    lora_strength: float = Field(1.0, description="LoRA strength")

    reuse_prefix_segments: int = Field(0, ge=0, description="Number of prefix segments to reuse from the previous successful request")
    talk_objects: Optional[list[TalkObject]] = Field(None, description="Audio and mask inputs for multi-person speech generation")

    def get(self, key, default=None):
        return getattr(self, key, default)


def build_task_request(config):
    """Describe the deployed model's tasks and request fields."""
    spec = get_model_spec(config["model_cls"])
    tasks = spec.get_tasks(config)
    single_task = len(tasks) == 1
    models = []
    for task in tasks:
        arguments = {name: argument for name, argument in spec.get_arguments(config, task).items() if argument.server and name != "task"}
        fields = {} if single_task else {"task": (Literal[task], Field(..., description="Inference task"))}
        model = create_request_model(
            f"{config['model_cls']}_{task}_TaskRequest",
            arguments,
            base=TaskRequest,
            **fields,
        )
        model.default_save_result_path = get_input_value(config, "save_result_path", None)
        models.append(model)
    if len(models) == 1:
        return models[0]
    return Annotated[Union[tuple(models)], Field(discriminator="task")]


class TaskStatusMessage(BaseModel):
    task_id: str = Field(..., description="Task ID")


class TaskResponse(BaseModel):
    task_id: str
    task_status: str
    save_result_path: Optional[str]


class TaskResult(BaseModel):
    name: str
    type: str
    media_type: str
    url: str


class TaskResults(BaseModel):
    task_id: str
    results: list[TaskResult]


class StopTaskResponse(BaseModel):
    stop_status: str
    reason: str
