import torch


class TeacherEMA:
    """Keep small updates in FP32 even when forward adapters use BF16."""

    def __init__(self, pairs, decay):
        self.pairs = pairs
        self.decay = decay
        self.shadow = {name: teacher.detach().float().clone() for name, (_, teacher) in pairs.items()}
        self.updates = 0

    @torch.no_grad()
    def update(self):
        for name, (student, teacher) in self.pairs.items():
            value = self.shadow[name]
            value.mul_(self.decay).add_(student.detach().float(), alpha=1 - self.decay)
            teacher.copy_(value)
        self.updates += 1
