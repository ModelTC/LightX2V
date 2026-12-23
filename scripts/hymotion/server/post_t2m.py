"""Submit one text-to-motion request and print the artifact URLs."""

import time

import requests

if __name__ == "__main__":
    host = "http://127.0.0.1:8000"
    message = {"prompt": "A person walks forward and raises both arms.", "seed": 42, "num_frames": 120}
    response = requests.post(f"{host}/v1/tasks/", json=message, timeout=30)
    response.raise_for_status()
    task = f"{host}/v1/tasks/{response.json()['task_id']}"
    print(task)
    while True:
        response = requests.get(f"{task}/status", timeout=30)
        response.raise_for_status()
        status = response.json()
        if status["status"] == "completed":
            break
        if status["status"] in ("failed", "cancelled"):
            raise RuntimeError(status["error"] or status["status"])
        time.sleep(1)
    response = requests.get(f"{task}/results", timeout=30)
    response.raise_for_status()
    for artifact in response.json()["results"]:
        print(artifact["name"], host + artifact["url"])
