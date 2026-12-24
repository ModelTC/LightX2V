import argparse
import base64

import requests
from loguru import logger


def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit a MAGI-2 TI2V (i2av) request to LightX2V server")
    parser.add_argument("--url", default="http://localhost:8000/v1/tasks/video/")
    parser.add_argument("--image", default="assets/inputs/imgs/img_0.jpg")
    parser.add_argument(
        "--prompt",
        default="Animate this scene smoothly with gentle camera motion and realistic ambient audio.",
    )
    parser.add_argument("--output", default="./magi2_i2av.mp4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, nargs=2, default=[1088, 1920])
    parser.add_argument("--infer-steps", type=int, default=100)
    parser.add_argument("--refiner-steps", type=int, default=5)
    parser.add_argument("--no-refiner", action="store_true")
    args = parser.parse_args()

    payload = {
        "task": "i2av",
        "prompt": args.prompt,
        "image_path": image_to_base64(args.image),
        "seed": args.seed,
        "size": args.size,
        "infer_steps": args.infer_steps,
        "refiner_steps": args.refiner_steps,
        "enable_refiner": not args.no_refiner,
        "save_result_path": args.output,
    }
    logger.info(f"Sending I2AV request (image={args.image}, size={args.size})")
    resp = requests.post(args.url, json=payload)
    resp.raise_for_status()
    logger.info(f"Response: {resp.json()}")


if __name__ == "__main__":
    main()
