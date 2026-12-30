"""Request definitions shared by the CLI, HTTP API and runners."""

import argparse
import json
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import field
from typing import Literal, get_args, get_origin

from lightx2v.models.runners.registry import RUNNER_MODULES, get_model_spec


def is_list_type(annotation):
    return annotation is list or get_origin(annotation) is list or any(arg is list or get_origin(arg) is list for arg in get_args(annotation))


class Argument:
    """A request field. fixed_when keeps its value at startup without hiding the field from CLI or HTTP."""

    def __init__(self, type=str, *, input_info_default=None, repr=True, cli=True, server=True, fixed_when=None, gt=None, ge=None, lt=None, le=None, strict=None, allow_inf_nan=None, **options):
        self.type = type
        self.input_info_default = input_info_default
        self.repr = repr
        self.cli = cli
        self.server = server
        self.fixed_when = fixed_when
        self.options = options
        constraints = {"gt": gt, "ge": ge, "lt": lt, "le": le, "strict": strict, "allow_inf_nan": allow_inf_nan}
        self.constraints = {name: value for name, value in constraints.items() if value is not None}

    def input_field(self):
        return field(default_factory=lambda: deepcopy(self.input_info_default), repr=self.repr)

    def add_to(self, parser, name):
        options = dict(self.options)
        if self.type is bool:
            options.setdefault("action", argparse.BooleanOptionalAction)
        elif get_origin(self.type) is list and get_args(self.type)[0] in (str, int, float):
            options.update(type=get_args(self.type)[0], nargs="+")
        elif self.type in (str, int, float):
            options["type"] = self.type
        else:
            options["type"] = self._parse_cli_value
        parser.add_argument(f"--{name}", default=None, **options)

    def _parse_cli_value(self, value):
        if str in get_args(self.type) and not value.lstrip().startswith(("[", "{")):
            return value
        return json.loads(value)

    def model_field(self):
        from pydantic import Field

        annotation = Literal[tuple(self.options["choices"])] if "choices" in self.options else self.type
        return annotation | None, Field(default=None, description=self.options.get("help"), **self.constraints)


def create_request_model(name, arguments, *, base=None, **fields):
    from pydantic import ConfigDict, create_model

    options = {"__base__": base} if base is not None else {"__config__": ConfigDict(extra="forbid")}
    definitions = {name: argument.model_field() for name, argument in arguments.items()}
    return create_model(name, **options, **(definitions | fields))


class RequestSpec:
    def __init__(self, tasks: dict[str, dict[str, Argument]], *, context=None, config_only=None):
        self.tasks = tasks
        self.context = context or {}
        self.config_only = config_only or {}

    def get_tasks(self, config):
        task = config.get("task", None)
        if task is None:
            raise ValueError("task must be set when the runner is created")
        return (task,)

    def get_arguments(self, config, task):
        return dict(self.tasks[task])

    def get_fields(self, config, task):
        return frozenset(self.get_arguments(config, task))

    def get_input_arguments(self, config, task):
        arguments = dict(self.context)
        for task_arguments in self.tasks.values():
            arguments.update(task_arguments)
        arguments.update(self.get_arguments(config, task))
        return arguments

    def get_cli_arguments(self, config, task):
        return {name: argument for name, argument in self.get_arguments(config, task).items() if argument.cli}

    def prepare_runner(self, runner, args):
        pass


class MultiTaskSpec(RequestSpec):
    def get_tasks(self, config):
        return tuple(self.tasks)


COMMON = {
    "return_result_tensor": Argument(input_info_default=False, type=bool, server=False, action="store_true", help="Whether to return result tensor. (Useful for comfyui)"),
    "save_result_path": Argument(help="The path to save video path/file"),
    "seed": Argument(input_info_default=0, type=int, help="The seed for random generator"),
    "task": Argument(cli=False),
}

PROMPT = {"negative_prompt": Argument(input_info_default="", help="Negative text prompt."), "prompt": Argument(input_info_default="", help="Text prompt.")}

VIDEO_OUTPUT = {
    "size": Argument(input_info_default=[], type=list[int], help="Output size in pixels: HEIGHT WIDTH"),
    "num_frames": Argument(type=int, help="Requested output frame count. Model-specific length constraints apply."),
}

IMAGE = dict(
    COMMON | PROMPT,
    aspect_ratio=Argument(input_info_default="", help="Output aspect ratio."),
    size=Argument(input_info_default=[], type=list[int], help="Output size in pixels: HEIGHT WIDTH"),
)
VIDEO = COMMON | PROMPT | VIDEO_OUTPUT


def without(arguments, *names):
    return {name: argument for name, argument in arguments.items() if name not in names}


def get_request_default_arguments(config):
    """Return request defaults and config-only settings supported by this deployment."""
    model_cls = config.get("model_cls")
    if model_cls not in RUNNER_MODULES:
        raise ValueError("A registered model_cls is required to validate request_defaults")
    spec = get_model_spec(model_cls)
    task = config.get("task")
    if task is not None and task not in spec.tasks:
        raise ValueError(f"{model_cls} does not support task {task!r}")
    try:
        tasks = spec.get_tasks(config)
    except (KeyError, ValueError):
        # Configuration loaders and internal tools may resolve defaults before
        # the caller selects a task or supplies checkpoint-specific variants.
        tasks = (task,) if task is not None else tuple(spec.tasks)
    arguments = dict(spec.config_only)
    for task in tasks:
        for name, argument in spec.get_arguments(config, task).items():
            if not (argument.cli and argument.server):
                continue
            if argument.fixed_when is not None and argument.fixed_when(config):
                continue
            previous = arguments.get(name)
            if previous is not None and previous.type != argument.type:
                argument = copy(argument)
                argument.type = previous.type | argument.type
            arguments[name] = argument
    return arguments


def validate_request_defaults(config, *, arguments):
    """Validate the namespace and return its values without expanding the config."""
    defaults = config.get("request_defaults", {})
    if not isinstance(defaults, Mapping):
        raise ValueError("request_defaults must be a JSON object")
    conflicts = defaults.keys() & config.keys()
    if conflicts:
        raise ValueError(f"Request defaults must not also appear at the top level: {', '.join(sorted(conflicts))}")
    if not defaults:
        return {}
    unsupported = defaults.keys() - arguments.keys()
    if unsupported:
        raise ValueError(f"{config['model_cls']} does not support request_defaults fields: {', '.join(sorted(unsupported))}")
    return create_request_model("RequestDefaults", arguments).model_validate(defaults).model_dump(exclude_unset=True)


def set_input_value(config, name, value):
    """Normalize an input in its own namespace; never flatten request defaults."""
    defaults = config.get("request_defaults", {})
    if name not in config and (name in defaults or name in get_request_default_arguments(config)):
        config["request_defaults"] = {**defaults, name: value}
    else:
        config[name] = value
