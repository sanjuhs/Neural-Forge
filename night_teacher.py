"""Unconstrained training-only teacher and matched soft-label control."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from night_model import Config, Student


def load_teacher(folder, device, student, data_hash):
    folder = Path(folder)
    plan = json.loads((folder/'plan.json').read_text())
    cfg = Config(**plan['config'])
    if (plan['family'] != 'teacher' or cfg.context < student.context or
            student.vocab != cfg.vocab or data_hash != plan['data_hash']):
        raise ValueError("Distillation requires identical data and vocabulary and sufficient context")
    teacher = Student(cfg).to(device)
    teacher.load_state_dict(torch.load(folder/'best.pt', map_location=device, weights_only=True))
    teacher.q = 0.
    return teacher.requires_grad_(False).eval()


def distill(logits, teacher_logits, targets, alpha=.5, temperature=1.):
    """Cross-entropy to the teacher equals KL plus a fixed entropy term."""
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError("Invalid mixing or temperature")
    y = targets.flatten()
    hard = F.cross_entropy(logits.flatten(0,1), y)
    if not alpha:
        return hard
    soft = (teacher_logits.detach().float()/temperature).softmax(-1)
    nll = -(soft * (logits.float()/temperature).log_softmax(-1)).sum(-1).flatten()
    kept = y.ne(-100)
    return (1-alpha)*hard + alpha*(temperature**2)*(nll*kept).sum()/kept.sum()
