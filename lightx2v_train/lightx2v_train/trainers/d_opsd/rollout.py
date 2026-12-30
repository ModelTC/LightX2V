import torch

from lightx2v_train.model_capabilities import OPSDCapability

from .loss import velocity_loss


def rollout(ops: OPSDCapability, batch, num_steps):
    """Follow just the student path. Gradients are local to each visited state."""
    with torch.no_grad():
        student_cond, teacher_cond = ops.encode_conditions(batch)
        z = ops.prepare_latents(batch)
        transitions = ops.build_schedule(z, num_steps)
    if len(transitions) != num_steps:
        raise ValueError("Unexpected number of rollout transitions.")

    losses = []
    for t, next_t in transitions:
        z = z.detach().requires_grad_(True)
        with torch.no_grad():
            target = ops.predict_velocity(z, t, teacher_cond, "teacher")
        prediction = ops.predict_velocity(z, t, student_cond, "student")
        losses.append(velocity_loss(prediction, target))
        with torch.no_grad():
            z = ops.step(z, prediction, t, next_t)
    return torch.stack(losses)
