"""Request definitions shared by the CLI, HTTP API and runners."""

import argparse
import json
from copy import deepcopy
from dataclasses import field
from typing import Literal, get_args, get_origin


def is_list_type(annotation):
    return annotation is list or get_origin(annotation) is list or any(arg is list or get_origin(arg) is list for arg in get_args(annotation))


class Argument:
    def __init__(self, type=str, *, input_info_default=None, repr=True, cli=True, server=True, gt=None, ge=None, lt=None, le=None, strict=None, allow_inf_nan=None, **options):
        self.type = type
        self.input_info_default = input_info_default
        self.repr = repr
        self.cli = cli
        self.server = server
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
