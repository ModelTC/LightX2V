"""FP32 bidirectional GRU with explicit sequence lengths for Ascend scoring."""

from types import MethodType

import torch
import torch.nn.functional as F


def encode(encoder, inputs, lengths):
    """Compute the existing one-layer bidirectional GRU on valid timesteps.

    The state is left unchanged for padding, including in the reverse pass.
    This retains the learned initial state and PyTorch GRU gate ordering.
    """
    gru = encoder.gru
    if inputs.dtype != torch.float32 or any(p.dtype != torch.float32 for p in encoder.parameters()):
        raise ValueError("The HumanML3D metric GRUs require FP32")
    if gru.num_layers != 1 or not gru.bidirectional or not gru.batch_first or gru.dropout != 0:
        raise ValueError("Unexpected HumanML3D GRU configuration")
    lens = lengths.detach().cpu().tolist()
    if len(lens) != inputs.shape[0] or not lens or min(lens) < 1 or max(lens) > inputs.shape[1]:
        raise ValueError("Invalid variable sequence lengths")
    projected = encoder.input_emb(inputs)
    active = torch.arange(max(lens), device=inputs.device).unsqueeze(1) < torch.tensor(lens, device=inputs.device).unsqueeze(0)
    states = []
    for direction, suffix in enumerate(("", "_reverse")):
        wi = getattr(gru, "weight_ih_l0" + suffix)
        wh = getattr(gru, "weight_hh_l0" + suffix)
        bi = getattr(gru, "bias_ih_l0" + suffix)
        bh = getattr(gru, "bias_hh_l0" + suffix)
        input_gates = F.linear(projected[:, :max(lens)], wi, bi)
        h = encoder.hidden[direction].expand(inputs.shape[0], -1)
        for t in (range(max(lens)) if direction == 0 else range(max(lens) - 1, -1, -1)):
            ir, iz, inn = input_gates[:, t].chunk(3, -1)
            hr, hz, hn = F.linear(h, wh, bh).chunk(3, -1)
            reset, update = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            candidate = (1 - update) * torch.tanh(inn + reset * hn) + update * h
            h = torch.where(active[t].unsqueeze(1), candidate, h)
        states.append(h)
    return encoder.output_net(torch.cat(states, dim=-1))


def install(evaluator):
    """Replace only the two NPU metric encoder forwards for this evaluator."""
    def text_forward(self, word, pos, lengths):
        return encode(self, word + self.pos_emb(pos), lengths)

    def motion_forward(self, inputs, lengths):
        return encode(self, inputs, lengths)

    evaluator.text_encoder.forward = MethodType(text_forward, evaluator.text_encoder)
    evaluator.motion_encoder.forward = MethodType(motion_forward, evaluator.motion_encoder)
