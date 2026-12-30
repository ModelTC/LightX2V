import requests
from loguru import logger

if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/image/"

    message = {
        "prompt": "清晨的湖面薄雾弥漫，一艘红色独木舟停靠在岸边。",
        "seed": 42,
        "size": [1024, 1024],
        "save_result_path": "./moss_image_t2i.png",
    }

    logger.info("Submitting image request for {}", message["save_result_path"])
    response = requests.post(url, json=message, timeout=60)
    response.raise_for_status()
    logger.info("Task submitted: {}", response.json())
