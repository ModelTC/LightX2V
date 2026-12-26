"""Load the original optional 4-bit prompt and duration predictor."""

import torch


class PromptWeights:
    def __init__(self, model_path, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map={"": device}, quantization_config=BitsAndBytesConfig(load_in_4bit=True)).eval()
