import requests
from loguru import logger

if __name__ == "__main__":
    url = "http://localhost:8000/v1/tasks/video/"

    message = {
        "prompt": "A man and a woman stand by a bench in a sunny park, talking and gesturing naturally as they respond to each other.",
        # Fixed server-local paths; the audio directory contains config.json, audio and masks.
        "image_path": "/path/to/LightX2V/assets/inputs/audio/multi_person/seko_input.png",
        "audio_path": ["/path/to/LightX2V/assets/inputs/audio/multi_person"],
        "seed": 42,
        "num_frames": 81,  # Frames per segment, including overlapping motion frames.
        "video_duration": 10,
        "save_result_path": "./output_lightx2v_infinitetalk.mp4",
    }

    logger.info(f"message: {message}")
    response = requests.post(url, json=message)
    response.raise_for_status()
    logger.info(f"response: {response.json()}")
