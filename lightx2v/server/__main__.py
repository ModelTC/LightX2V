import argparse

from lightx2v.utils.cli import add_startup_arguments


def build_parser(argv=None):
    parser = argparse.ArgumentParser(description="LightX2V Server")
    add_startup_arguments(parser, argv=argv)
    parser.add_argument("--lora_dir", type=str, default=None, help="Directory containing LoRA files (.safetensors)")

    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--metric_port", type=int, default=None, help="Metrics server port")
    parser.add_argument("--max_queue_size", type=int, default=10, help="Maximum active tasks (pending + processing)")

    return parser


def main():
    args = build_parser().parse_args()

    from .main import run_server

    run_server(args)


if __name__ == "__main__":
    main()
