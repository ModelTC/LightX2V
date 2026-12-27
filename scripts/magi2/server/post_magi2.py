# SPDX-License-Identifier: Apache-2.0
import argparse
import json

import requests


def main():
    parser = argparse.ArgumentParser(description="Submit a MAGI-2 video request to LightX2V.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/tasks/video/")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", help="First frame for i2av, accessible to the server.")
    parser.add_argument("--reference-groups", type=json.loads, default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--output", default="save_results/magi2.mp4")
    args = parser.parse_args()
    request = {
        "task": "i2av" if args.image else "t2av",
        "prompt": args.prompt,
        "reference_groups": args.reference_groups,
        "seed": args.seed,
        "seconds": args.seconds,
        "save_result_path": args.output,
    }
    if args.image:
        request["image_path"] = args.image
    response = requests.post(args.url, json=request, timeout=30)
    response.raise_for_status()
    print(response.json()["task_id"])


if __name__ == "__main__":
    main()
