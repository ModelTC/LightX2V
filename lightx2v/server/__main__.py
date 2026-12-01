import argparse

from lightx2v.utils.set_config import add_config_argument

from .main import run_server


def build_parser(argv=None):
    parser = argparse.ArgumentParser(description="LightX2V Server")

    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--skyseg_model_path", default=None, help="(vggt/recon startup) Local skyseg.onnx path; load once to enable sky filtering.")
    parser.add_argument("--model_cls", type=str, required=True, help="Model class name")
    parser.add_argument("--model-variant", type=str, default=None, help="Model-specific startup weight variant; MiniMax-H3 uses fl2av or ref2av.")
    parser.add_argument("--task", type=str, default=None, help="Startup task for models selected by task; MiniMax-H3 uses --model-variant instead.")
    add_config_argument(parser, argv)
    parser.add_argument("--lora_dir", type=str, default=None, help="Directory containing LoRA files (.safetensors)")

    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--metric_port", type=int, default=None, help="Metrics server port")
    parser.add_argument("--max_queue_size", type=int, default=10, help="Maximum active tasks (pending + processing)")

    return parser


def main():
    run_server(build_parser().parse_args())


if __name__ == "__main__":
    main()
