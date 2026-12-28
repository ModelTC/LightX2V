import requests
from loguru import logger

if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/video/"

    message = {
        "task": "t2av",
        "prompt": "A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound.",
        "seconds": 10.0,
        "aspect_ratio": "16:9",
        "seed": 42,
        "save_result_path": "./magi2_t2av.mp4",
    }

    logger.info(f"message: {message}")
    response = requests.post(url, json=message, timeout=60)
    response.raise_for_status()
    logger.info(f"response: {response.json()}")
