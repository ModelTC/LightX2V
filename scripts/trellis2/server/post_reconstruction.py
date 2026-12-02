import argparse

import requests

from lightx2v.models.runners.registry import get_model_spec

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit a TRELLIS image-to-3D task")
    parser.add_argument("--url", default="http://localhost:8000")
    spec = get_model_spec("trellis2")
    for name, argument in spec.get_arguments({"model_cls": "trellis2"}, "i23d").items():
        if argument.cli and argument.server:
            argument.add_to(parser, name)
    args = parser.parse_args()
    if not args.image_path:
        parser.error("--image_path is required")
    response = requests.post(args.url.rstrip("/") + "/v1/tasks/", json={name: value for name, value in vars(args).items() if name != "url" and value is not None}, timeout=30)
    response.raise_for_status()
    print(response.json())
