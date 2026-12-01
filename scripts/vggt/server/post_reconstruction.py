import argparse
import json

import requests
from loguru import logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit a VGGT reconstruction task")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--input_path", required=True, help="Image file or directory on the server")
    parser.add_argument("--save_result_path", default="vggt/reconstruction.npz", help="Output path relative to the server's output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prediction_mode", choices=["Pointmap Branch", "Depthmap and Camera Branch"], default=None)
    parser.add_argument("--preprocess_mode", choices=["crop", "pad", "square"], default=None)
    parser.add_argument("--query_points", type=json.loads, default=None)
    parser.add_argument("--conf_thres", type=float, default=None)
    parser.add_argument("--filter_by_frames", default=None)
    parser.add_argument("--mask_black_bg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mask_white_bg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--show_cam", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--mask_sky", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skyseg_model_path", default=None)
    args = parser.parse_args()

    response = requests.post(
        f"{args.url.rstrip('/')}/v1/tasks/reconstruction/",
        json={key: value for key, value in vars(args).items() if key != "url" and value is not None},
        timeout=30,
    )
    response.raise_for_status()
    logger.info(response.json())
