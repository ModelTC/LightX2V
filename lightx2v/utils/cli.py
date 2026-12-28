"""Build the inference CLI from the selected model, task and startup config."""

import argparse
import sys

from lightx2v.models.runners.config import build_startup_config
from lightx2v.models.runners.registry import RUNNER_MODULES, get_model_spec
from lightx2v.models.runners.request_args import create_request_model


def _startup_parser(*, preliminary=False):
    required = not preliminary
    parser = argparse.ArgumentParser(add_help=not preliminary, allow_abbrev=False)
    parser.add_argument("--model_cls", required=required, choices=RUNNER_MODULES, help="Model implementation.")
    parser.add_argument("--task", help="Inference task.")
    parser.add_argument("--model_path", required=required, help="Model checkpoint directory.")
    parser.add_argument("--config_json", required=required, help="Startup configuration file.")
    parser.add_argument("--model-variant", help="Model-specific startup weight variant; overrides the configuration file.")
    return parser


def parse_cli_inputs(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    startup, _ = _startup_parser(preliminary=True).parse_known_args(argv)
    parser = _startup_parser()
    has_config = all((startup.model_cls, startup.model_path, startup.config_json))
    wants_help = "-h" in argv or "--help" in argv
    if not has_config or (wants_help and startup.task is None):
        parser.description = "Add --model_cls, --task, --model_path and --config_json to see the accepted inputs."
        if startup.model_cls:
            tasks = ", ".join(get_model_spec(startup.model_cls).tasks)
            parser.description += f" Supported tasks for {startup.model_cls}: {tasks}."
        parser.parse_args(argv)

    try:
        config = build_startup_config({key: value for key, value in vars(startup).items() if value is not None}, configure_runtime=False)
        spec = get_model_spec(config["model_cls"])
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

    arguments = spec.get_cli_arguments(config, task)
    parser.description = f"Inputs for {config['model_cls']} / {task}. Omitted inputs use the model defaults."
    group = parser.add_argument_group("request inputs")
    for name, argument in arguments.items():
        argument.add_to(group, name)
    args = parser.parse_args(argv)

    from pydantic import ValidationError

    values = {name: value for name, value in vars(args).items() if name in arguments and value is not None}
    try:
        values = create_request_model("CLIRequest", arguments).model_validate(values).model_dump(exclude_unset=True)
    except ValidationError as error:
        parser.error(str(error))
    vars(args).update(values)
    request_fields = spec.get_fields(config, task)
    request = {name: value for name, value in values.items() if name in request_fields}
    request["task"] = task
    return args, config, request
