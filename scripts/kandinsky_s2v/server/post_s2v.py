import base64
from pathlib import Path

import requests
from loguru import logger


def file_to_base64(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/video/"
    assets = Path(__file__).resolve().parents[3] / "assets/inputs/audio"
    message = {
        "seed": 42,
        # Omit the prompt to use the reference talking-head prompt.
        "prompt": "A person speaks to the camera in a calm, friendly manner.",
        "image_path": file_to_base64(assets / "seko_input.png"),
        "audio_path": file_to_base64(assets / "seko_input.mp3"),
    }

    logger.info(f"Submitting s2v request to {url}")
    response = requests.post(url, json=message, timeout=60)
    response.raise_for_status()
    print(response.json()["task_id"])
