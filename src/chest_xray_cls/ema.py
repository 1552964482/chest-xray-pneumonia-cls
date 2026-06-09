"""Exponential Moving Average (EMA) of model parameters.

EMA maintains a shadow copy of model weights updated as::

    ema = decay * ema + (1 - decay) * model

We use the ``decay = 1 - (1 + step) ^ -gamma`` warmup commonly used in timm so
the EMA does not lag too much in early steps. Buffers (e.g. BatchNorm running
mean/var) are copied directly because they already represent moving averages.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Iterable

import torch
import torch.nn as nn


class ModelEMA:
    """Lightweight EMA wrapper without the timm dependency."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        warmup_gamma: float = 1.0,
        device: torch.device | None = None,
    ) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup_gamma = float(warmup_gamma)
        self.updates = 0

        self.module = deepcopy(model).eval()
        if device is not None:
            self.module.to(device)
        for p in self.module.parameters():
            p.requires_grad_(False)

    def _current_decay(self) -> float:
        if self.warmup_gamma <= 0.0:
            return self.decay
        warm = 1.0 - (1.0 + self.updates) ** (-self.warmup_gamma)
        return min(self.decay, warm)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = self._current_decay()

        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if not torch.is_floating_point(v):
                v.copy_(msd[k])
                continue
            v.mul_(decay).add_(msd[k].detach(), alpha=1.0 - decay)

    def state_dict(self):
        return {
            "decay": self.decay,
            "warmup_gamma": self.warmup_gamma,
            "updates": self.updates,
            "module": self.module.state_dict(),
        }

    def load_state_dict(self, sd) -> None:
        self.decay = float(sd.get("decay", self.decay))
        self.warmup_gamma = float(sd.get("warmup_gamma", self.warmup_gamma))
        self.updates = int(sd.get("updates", 0))
        self.module.load_state_dict(sd["module"])

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.module.parameters()
