import json
from pathlib import Path

import requests
from loguru import logger

if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/image/"
    layout = json.loads((Path(__file__).resolve().parents[1] / "layout.json").read_text(encoding="utf-8"))

    message = {
        "prompt": json.dumps(layout, ensure_ascii=False, separators=(",", ":")),
        "seed": 42,
        "size": [864, 1536],
        "save_result_path": "./moss_image_t2i_layout.png",
    }

    logger.info("Submitting image request for {}", message["save_result_path"])
    response = requests.post(url, json=message, timeout=60)
    response.raise_for_status()
    logger.info("Task submitted: {}", response.json())
