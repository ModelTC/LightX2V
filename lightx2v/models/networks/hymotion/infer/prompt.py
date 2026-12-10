# Adapted from Tencent HY-Motion-1.0; see ../LICENSE.txt.
"""Native optional prompt rewriting and duration prediction."""

import json
import random
import re
import time

import requests
import torch


def _parse_response(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    result = json.loads(text[start : end + 1])
    return round(float(result["duration"]) / 30.0, 2), result["short_caption"]


class PromptRewriter:
    def __init__(self, weights, host):
        self.host = host
        self.weights = weights

    @torch.no_grad()
    def rewrite_prompt_and_infer_time(self, text):
        prompt = REWRITE_AND_INFER_TIME_PROMPT_FORMAT.format(text)
        messages = [{"role": "user", "content": prompt}]
        if self.host:
            for attempt in range(20):
                try:
                    response = requests.post(
                        self.host.rstrip("/") + "/chat/completions", headers={"Authorization": "Bearer EMPTY"}, json={"model": "Qwen3-30B-A3B-SFT", "messages": messages}, timeout=3600
                    )
                    response.raise_for_status()
                    return _parse_response(response.json()["choices"][0]["message"]["content"])
                except (requests.RequestException, ValueError, KeyError) as error:
                    if attempt == 19:
                        raise RuntimeError("Prompt rewriting failed after 20 attempts") from error
                    time.sleep(min(2**attempt * (0.5 + random.random()), 1.0))
        full_prompt = self.weights.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.weights.tokenizer([full_prompt], return_tensors="pt").to(self.weights.model.device)
        output = self.weights.model.generate(**inputs, max_new_tokens=8192)
        response = self.weights.tokenizer.decode(output[0][inputs.input_ids.shape[1] :].tolist(), skip_special_tokens=True)
        try:
            return _parse_response(response)
        except (ValueError, KeyError, TypeError):
            return 5.0, text


REWRITE_AND_INFER_TIME_PROMPT_FORMAT = ' \n    # Role\n    You are an expert in 3D motion analysis, animation timing, and choreography. Your task is to analyze textual action descriptions to estimate execution time and standardize the language for motion generation systems.\n\n    # Task\n    Analyze the user-provided [Input Action] and generate a structured JSON response containing a duration estimate and a refined caption.\n\n    # Instructions\n\n    ### 1. Duration Estimation (frame_count)\n    - Analyze the complexity, speed, and physical constraints of the described action.\n    - Estimate the time required to perform the action in a **smooth, natural, and realistic manner**.\n    - Calculate the total duration in frames based on a **30 fps** (frames per second) standard.\n    - Output strictly as an Integer.\n\n    ### 2. Caption Refinement (short_caption)\n    - Generate a refined, grammatically correct version of the input description in **English**.\n    - **Strict Constraints**:\n        - You must **PRESERVE** the original sequence of events (chronological order).\n        - You must **RETAIN** all original spatial modifiers (e.g., "left," "upward," "quickly").\n        - **DO NOT** add new sub-actions or hallucinate details not present in the input.\n        - **DO NOT** delete any specific movements.\n    - The goal is to improve clarity and flow while maintaining 100% semantic fidelity to the original request.\n\n    ### 3. Output Format\n    - Return **ONLY** a raw JSON object.\n    - Do not use Markdown formatting (i.e., do not use ```json ... ```).\n    - Ensure the JSON is valid and parsable.\n\n    # JSON Structure\n    {{\n        "duration": <Integer, frames at 30fps>,\n        "short_caption": "<String, the refined English description>"\n    }}\n\n    # Input\n    {}\n'
