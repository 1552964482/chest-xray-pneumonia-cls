"""Sharpness-Aware Minimization (SAM).

Reference: Foret et al., "Sharpness-Aware Minimization for Efficiently Improving
Generalization", ICLR 2021.

The optimizer wraps an arbitrary base optimizer and turns each step into two:
1. ``first_step``: add an epsilon-perturbation along the gradient direction so
   the model sits at a nearby "worst case" point.
2. ``second_step``: restore the parameters and let the base optimizer update
   from the gradient computed at the perturbed point.

Standard usage in a training loop::

    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.first_step(zero_grad=True)
    loss_fn(model(x), y).backward()
    optimizer.second_step()
"""

from __future__ import annotations

from typing import Iterable

import torch


class SAM(torch.optim.Optimizer):
    """SAM wrapper around a base optimizer (e.g. AdamW)."""

    def __init__(
        self,
        params: Iterable,
        base_optimizer_cls,
        rho: float = 0.05,
        adaptive: bool = False,
        **base_kwargs,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"rho must be non-negative, got {rho}")

        defaults = dict(rho=float(rho), adaptive=bool(adaptive), **base_kwargs)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer_cls(self.param_groups, **base_kwargs)
        # Keep param_groups in sync with the base optimizer so LR schedulers
        # operating on either side observe the same state.
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def _grad_norm(self) -> torch.Tensor:
        # Pick any parameter to determine the device.
        shared_device = self.param_groups[0]["params"][0].device
        norms = []
        for group in self.param_groups:
            adaptive = group.get("adaptive", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if adaptive:
                    g = g * torch.abs(p)
                norms.append(g.norm(p=2).to(shared_device))
        if not norms:
            return torch.zeros((), device=shared_device)
        return torch.norm(torch.stack(norms), p=2)

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        scale_eps = 1e-12
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + scale_eps)
            adaptive = group.get("adaptive", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale.to(p.device)
                if adaptive:
                    e_w = e_w * torch.pow(p, 2)
                p.add_(e_w)
                # Save the perturbation so we can undo it in second_step.
                self.state[p]["e_w"] = e_w
        if zero_grad:
            self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if state is None or "e_w" not in state:
                    continue
                p.sub_(state["e_w"])
                state.pop("e_w", None)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad(set_to_none=True)

    def step(self, closure=None):  # pragma: no cover - SAM uses two-step API
        raise RuntimeError(
            "SAM requires the explicit first_step / second_step protocol; "
            "do not call optimizer.step() directly."
        )

    def load_state_dict(self, state_dict):  # type: ignore[override]
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
