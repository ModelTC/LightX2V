"""Build the inference CLI from the selected model, task and startup config."""

import argparse
import sys

from lightx2v.models.runners.registry import RUNNER_MODULES, get_model_spec
from lightx2v.models.runners.request_args import create_request_model
from lightx2v.utils.set_config import build_startup_config


def add_startup_arguments(parser, *, model_cls=None, argv=None, required=True):
    """Share model startup options between inference and server entry points."""
    if model_cls is None:
        selector = argparse.ArgumentParser(add_help=False)
        selector.add_argument("--model_cls")
        model_cls = selector.parse_known_args(argv)[0].model_cls
    entry = RUNNER_MODULES.get(model_cls)
    parser.add_argument("--model_cls", required=required, choices=RUNNER_MODULES, help="Model implementation.")
    parser.add_argument("--task", help="Inference task.")
    parser.add_argument("--model_path", required=required, help="Model checkpoint directory.")
    if entry is None or entry.config_required:
        parser.add_argument("--config_json", required=required, help="Startup configuration file.")
    parser.add_argument("--model-variant", help="Model-specific startup weight variant; overrides the configuration file.")
    if entry is not None:
        for name, argument in entry.startup_arguments.items():
            argument.add_to(parser, name)


def _startup_parser(*, argv=None, model_cls=None, add_help=True, required=True):
    parser = argparse.ArgumentParser(add_help=add_help, allow_abbrev=False)
    add_startup_arguments(parser, model_cls=model_cls, argv=argv, required=required)
    return parser


def build_parser(config=None, task=None, argv=None):
    parser = _startup_parser(argv=argv, model_cls=config["model_cls"] if config is not None else None)
    if config is None:
        parser.description = "Select a model, checkpoint and task to see the accepted inputs; supply --config_json when required by the model."
        return parser

    spec = get_model_spec(config["model_cls"])
    parser.description = f"Inputs for {config['model_cls']} / {task}. Omitted inputs use the model defaults."
    group = parser.add_argument_group("request inputs")
    for name, argument in spec.get_cli_arguments(config, task).items():
        argument.add_to(group, name)
    return parser


def parse_cli_inputs(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    startup, _ = _startup_parser(argv=argv, add_help=False, required=False).parse_known_args(argv)
    parser = build_parser(argv=argv)
    entry = RUNNER_MODULES.get(startup.model_cls)
    has_config = startup.model_cls and startup.model_path and (not entry.config_required or getattr(startup, "config_json", None))
    wants_help = "-h" in argv or "--help" in argv
    if not has_config or (wants_help and startup.task is None):
        if startup.model_cls:
            tasks = ", ".join(get_model_spec(startup.model_cls).tasks)
            parser.description += f" Supported tasks for {startup.model_cls}: {tasks}."
        parser.parse_args(argv)

    try:
        config = build_startup_config({key: value for key, value in vars(startup).items() if value is not None}, configure_runtime=False)
        spec = get_model_spec(config["model_cls"])
        if startup.task is not None and startup.task not in spec.tasks:
            parser.error(f"{config['model_cls']} does not support task {startup.task!r}; choose from: {', '.join(spec.tasks)}")
        tasks = spec.get_tasks(config)
        task = startup.task
        if task is None:
            if len(tasks) != 1:
                parser.error(f"--task is required; choose from: {', '.join(tasks)}")
            task = tasks[0]
        if task not in tasks:
            parser.error(f"{config['model_cls']} does not support task {task!r} with this configuration; choose from: {', '.join(tasks)}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args = build_parser(config, task, argv=argv).parse_args(argv)
    from pydantic import ValidationError

    arguments = spec.get_cli_arguments(config, task)
    values = {name: getattr(args, name) for name in arguments if getattr(args, name) is not None}
    try:
        values = create_request_model("CLIRequest", arguments).model_validate(values).model_dump(exclude_unset=True)
    except ValidationError as error:
        parser.error(str(error))
    vars(args).update(values)
    request_fields = spec.get_fields(config, task)
    request = {key: value for key, value in vars(args).items() if key in request_fields and value is not None}
    request["task"] = task
    return args, config, request


def build_cli_inputs(args):
    args_data = {key: value for key, value in vars(args).items() if value is not None}
    startup_fields = {"config_json", "model_cls", "model_variant", "model_path", "task"}
    startup_fields.update(RUNNER_MODULES[args.model_cls].startup_arguments)
    startup_args = {key: value for key, value in args_data.items() if key in startup_fields}
    request_data = {key: value for key, value in args_data.items() if key not in startup_fields}
    request_data["task"] = args.task
    startup_config = build_startup_config(startup_args)
    return startup_config, request_data
