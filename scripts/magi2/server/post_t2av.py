import argparse

import requests
from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit a MAGI-2 T2AV request to LightX2V server")
    parser.add_argument("--url", default="http://localhost:8000/v1/tasks/video/")
    parser.add_argument(
        "--prompt",
        default="A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound.",
    )
    parser.add_argument("--output", default="./magi2_t2av.mp4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, nargs=2, default=[1088, 1920])
    parser.add_argument("--infer-steps", type=int, default=100)
    parser.add_argument("--refiner-steps", type=int, default=5)
    parser.add_argument("--no-refiner", action="store_true")
    args = parser.parse_args()

    payload = {
        "task": "t2av",
        "prompt": args.prompt,
        "seed": args.seed,
        "size": args.size,
        "infer_steps": args.infer_steps,
        "refiner_steps": args.refiner_steps,
        "enable_refiner": not args.no_refiner,
        "save_result_path": args.output,
    }
    logger.info(f"Sending T2AV request: {payload}")
    resp = requests.post(args.url, json=payload)
    resp.raise_for_status()
    logger.info(f"Response: {resp.json()}")


if __name__ == "__main__":
    main()
