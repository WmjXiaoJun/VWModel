"""Exponential moving average of model weights.

Rollout quality is far more sensitive to weight noise than teacher-forced
accuracy: averaging the last few hundred updates removes the jitter that
integrates into drift over 60 autoregressive steps.
"""
from __future__ import annotations


class EMA:
    def __init__(self, model, decay: float = 0.999, start_step: int = 200):
        self.decay = decay
        self.start_step = start_step
        self.step = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        self.step += 1
        if self.step < self.start_step:
            for k, v in model.state_dict().items():
                self.shadow[k].copy_(v.detach())
            return
        # ramp the decay in so early noisy weights do not pollute the average
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        with __import__("torch").no_grad():
            for k, v in model.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v.detach())

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}
