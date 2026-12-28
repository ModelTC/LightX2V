import base64
from pathlib import Path

import requests
from loguru import logger

if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/video/"
    image_path = Path("assets/inputs/imgs/img_0.jpg")

    message = {
        "task": "i2av",
        "prompt": "Animate this scene smoothly with gentle camera motion and realistic ambient audio.",
        "image_path": base64.b64encode(image_path.read_bytes()).decode("utf-8"),
        "seconds": 10.0,
        "aspect_ratio": "16:9",
        "seed": 42,
        "save_result_path": "./magi2_i2av.mp4",
    }

    logger.info(f"Sending MAGI-2 I2AV request (image={image_path})")
    response = requests.post(url, json=message, timeout=60)
    response.raise_for_status()
    logger.info(f"response: {response.json()}")
