import base64
from pathlib import Path

import requests

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    # Use the same precomputed Magic Prompt caption as the CLI.
    prompt = (root / "scripts/ideogram46/prompts/i2i.json").read_text(encoding="utf-8").strip()
    message = {
        "task": "i2i",
        "prompt": prompt,
        "image_path": [base64.b64encode((root / "assets/inputs/imgs/img_0.jpg").read_bytes()).decode("ascii")],
        "seed": 42,
    }
    response = requests.post("http://127.0.0.1:8000/v1/tasks/sync", json=message, timeout=620)
    response.raise_for_status()
    output = root / "save_results/ideogram46_dev_server_i2i.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(response.content)
    print(output)
