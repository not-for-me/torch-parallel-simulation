"""Simulated optimizers that track state sizes without real computation."""

from __future__ import annotations

from collections.abc import Iterator

from sim_torch.tensor import SimTensor


class SimOptimizer:
    """Base optimizer — tracks parameter references and state memory."""

    def __init__(self, params: Iterator[SimTensor], lr: float = 0.001) -> None:
        self.params = list(params)
        self.lr = lr
        self.state_bytes_per_param: int = 0  # overridden by subclasses

    def step(self) -> None:
        """No-op: real optimizers update weights, we just track timing."""

    def zero_grad(self) -> None:
        """No-op: clear gradients."""

    def state_memory_bytes(self) -> int:
        """Total optimizer state memory across all parameters."""
        return sum(p.nbytes * self.state_bytes_per_param // 4 for p in self.params)


class SimSGD(SimOptimizer):
    """SGD with momentum: stores 1 extra buffer (momentum) per parameter."""

    def __init__(
        self,
        params: Iterator[SimTensor],
        lr: float = 0.01,
        momentum: float = 0.9,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        # momentum buffer = 1x parameter size (same dtype)
        self.state_bytes_per_param = 4  # one float32 per element


class SimAdam(SimOptimizer):
    """Adam: stores 2 extra buffers (first & second moment) per parameter."""

    def __init__(
        self,
        params: Iterator[SimTensor],
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
    ) -> None:
        super().__init__(params, lr)
        self.betas = betas
        # first moment + second moment = 2x parameter size
        self.state_bytes_per_param = 8  # two float32 per element
