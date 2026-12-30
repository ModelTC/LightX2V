import torch.nn.functional as F


def velocity_loss(student, teacher):
    """Paper objective with equal state weights and an FP32 reduction."""
    if student.shape != teacher.shape:
        raise ValueError(f"Velocity shape mismatch: {student.shape} vs {teacher.shape}")
    return F.mse_loss(student.float(), teacher.detach().float())
