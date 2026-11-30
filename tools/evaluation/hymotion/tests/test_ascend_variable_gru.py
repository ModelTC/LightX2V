import importlib.util
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


path = Path(__file__).resolve().parents[1] / "scripts/platform/ascend_npu/variable_gru.py"
spec = importlib.util.spec_from_file_location("variable_gru", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_emb = nn.Linear(7, 11)
        self.gru = nn.GRU(11, 11, batch_first=True, bidirectional=True)
        self.hidden = nn.Parameter(torch.randn(2, 1, 11))
        self.output_net = nn.Sequential(nn.Linear(22, 11), nn.LayerNorm(11), nn.LeakyReLU(0.2), nn.Linear(11, 5))


class VariableGRUTest(unittest.TestCase):
    def test_valid_lengths_match_packed_bidirectional_gru(self):
        with torch.random.fork_rng():
            torch.manual_seed(42)
            model = Encoder().eval()
            for lengths in ([1], [8, 8, 8], [9, 7, 3, 1], [9] * 16 + [5] * 15 + [1]):
                x = torch.randn(len(lengths), 10, 7)
                packed = pack_padded_sequence(model.input_emb(x), lengths, batch_first=True)
                _, hidden = model.gru(packed, model.hidden.repeat(1, len(lengths), 1))
                ref = model.output_net(torch.cat([hidden[0], hidden[1]], dim=-1))
                actual = module.encode(model, x, torch.tensor(lengths))
                torch.testing.assert_close(actual, ref, rtol=2e-5, atol=2e-6)

    def test_invalid_lengths_rejected(self):
        model = Encoder().eval()
        with self.assertRaises(ValueError):
            module.encode(model, torch.zeros(2, 4, 7), torch.tensor([4, 0]))


if __name__ == "__main__":
    unittest.main()
