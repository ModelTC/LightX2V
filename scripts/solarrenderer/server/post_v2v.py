"""Submit a SolarRenderer request, poll completion, and download its MP4."""

import argparse
import time
from pathlib import Path
from urllib.parse import urljoin

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--video-path", required=True, help="Structure MP4 path accessible to the server")
    parser.add_argument("--image-path", default="", help="Optional first frame path accessible to the server")
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--size", nargs=2, type=int, default=[768, 1344], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--num-frames", type=int, default=158)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="solar.mp4")
    parser.add_argument("--timeout", type=float, default=7200)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    message = dict(video_path=args.video_path, image_path=args.image_path, prompt=Path(args.prompt_file).read_text(), size=args.size, num_frames=args.num_frames, seed=args.seed, save_result_path="")
    response = requests.post(f"{base}/v1/tasks/video/", json=message, timeout=60)
    response.raise_for_status()
    task = response.json()["task_id"]
    print(f"Task: {task}", flush=True)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        response = requests.get(f"{base}/v1/tasks/{task}/status", timeout=60)
        response.raise_for_status()
        status = response.json()
        if status["status"] == "completed":
            break
        if status["status"] in ("failed", "cancelled"):
            raise RuntimeError(status)
        time.sleep(2)
    else:
        raise TimeoutError(f"Task {task} is still pending; poll {base}/v1/tasks/{task}/status")
    response = requests.get(f"{base}/v1/tasks/{task}/results", timeout=60)
    response.raise_for_status()
    artifact = next(item for item in response.json()["results"] if item["type"] == "video")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(urljoin(base, artifact["url"]), stream=True, timeout=120) as response:
        response.raise_for_status()
        with output.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
