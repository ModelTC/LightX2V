import os

from lightx2v.models.runners.registry import get_model_spec
from lightx2v.utils.cli import parse_cli_inputs


def main():
    args, startup_config, request_data = parse_cli_inputs()

    import torch.distributed as dist
    from loguru import logger

    from lightx2v.models.runners.config import validate_config_paths
    from lightx2v.models.runners.runner_factory import build_runner
    from lightx2v.utils.config_logging import print_config, print_request
    from lightx2v.utils.parallel import configure_nccl_graph, init_parallel
    from lightx2v.utils.profiler import ProfilingContext4DebugL1
    from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

    configure_nccl_graph(startup_config)
    runner = None
    succeeded = False
    try:
        if startup_config.get("parallel", False):
            platform_device = PLATFORM_DEVICE_REGISTER[os.getenv("PLATFORM", "cuda")]
            platform_device.init_parallel_env()
            init_parallel(startup_config)

        print_config(startup_config, title="Startup config")
        validate_config_paths(startup_config)

        with ProfilingContext4DebugL1("Total Cost"):
            runner = build_runner(startup_config)
            get_model_spec(startup_config["model_cls"]).prepare_runner(runner, args)
            input_info = runner.prepare_request(request_data)
            print_request(input_info, runner.get_supported_request_fields(input_info.task))
            runner.run_request(input_info)
        succeeded = True
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            # On failure, peer ranks may still be blocked in a collective this rank
            # will never join; destroy_process_group() would wait on them and hide
            # the error. Exit instead so torchrun reports it and stops the peers.
            if dist.is_initialized() and succeeded:
                dist.destroy_process_group()
                logger.info("Distributed process group cleaned up")


if __name__ == "__main__":
    main()
