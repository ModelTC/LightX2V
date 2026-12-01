import argparse

import requests
from loguru import logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit a VGGT reconstruction task")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--input_path", required=True, help="Image file or directory on the server")
    parser.add_argument("--save_result_path", default="vggt/reconstruction.npz", help="Output path relative to the server's output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    response = requests.post(
        f"{args.url.rstrip('/')}/v1/tasks/reconstruction/",
        json={"input_path": args.input_path, "save_result_path": args.save_result_path, "seed": args.seed},
        timeout=30,
    )
    response.raise_for_status()
    logger.info(response.json())
