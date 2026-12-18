"""LingBot-Video needs prompt embeddings without the full vocabulary projection."""

import pytest
import torch


@pytest.mark.parametrize("skip", [0, 1])
def test_prompt_embeddings_without_lm_head(monkeypatch, skip):
    monkeypatch.setenv("SKIP_PLATFORM_CHECK", "1")
    transformers = pytest.importorskip("transformers", minversion="5.0.0")
    from lightx2v.models.input_encoders.hf.lingbot_video.qwen3vl import LingBotVideoQwen3VLTextEncoder
    from lightx2v.utils.envs import GET_DTYPE

    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_parameters": {"rope_type": "default", "rope_theta": 5000000, "mrope_section": [3, 3, 2]},
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 32, "deepstack_visual_indexes": []},
    )
    model = transformers.Qwen3VLForConditionalGeneration(config).eval()
    inputs = transformers.BatchEncoding({"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)})
    with torch.no_grad():
        expected = model(**inputs, output_hidden_states=True).hidden_states[-(skip + 1)]

    encoder = LingBotVideoQwen3VLTextEncoder.__new__(LingBotVideoQwen3VLTextEncoder)
    encoder.text_encoder = model
    encoder.cpu_offload = False
    encoder.hidden_state_skip_layer = skip
    encoder._crop_start = 1
    monkeypatch.setattr(encoder, "_build_prompt_inputs", lambda prompt, images: inputs)
    monkeypatch.setattr(model.lm_head, "forward", lambda *args, **kwargs: pytest.fail("prompt encoding projected vocabulary logits"))

    output = encoder.infer("prompt")

    torch.testing.assert_close(output["prompt_embeds"], expected[:, 1:].to(GET_DTYPE()))
    torch.testing.assert_close(output["prompt_mask"], inputs["attention_mask"][:, 1:])
