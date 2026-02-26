"""SimModule: Base class mirroring torch.nn.Module interface."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from sim_torch.tensor import SimTensor


class SimModule:
    """Base class mirroring torch.nn.Module interface."""

    def __init__(self) -> None:
        self._parameters: dict[str, SimTensor] = {}
        self._modules: dict[str, SimModule] = {}
        self.training: bool = True

    def parameters(self) -> Iterator[SimTensor]:
        """Yield all parameters in this module and its children."""
        for p in self._parameters.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def named_parameters(self) -> Iterator[tuple[str, SimTensor]]:
        """Yield (name, param) pairs for this module and its children."""
        for name, p in self._parameters.items():
            yield name, p
        for mod_name, m in self._modules.items():
            for param_name, p in m.named_parameters():
                yield f"{mod_name}.{param_name}", p

    def children(self) -> Iterator[SimModule]:
        """Yield immediate child modules."""
        yield from self._modules.values()

    def named_children(self) -> Iterator[tuple[str, SimModule]]:
        """Yield (name, module) pairs for immediate children."""
        yield from self._modules.items()

    def num_parameters(self) -> int:
        """Total number of scalar parameters."""
        return sum(p.numel() for p in self.parameters())

    def total_param_bytes(self) -> int:
        """Total bytes occupied by all parameters."""
        return sum(p.nbytes for p in self.parameters())

    def forward(self, x: SimTensor) -> SimTensor:
        raise NotImplementedError

    def __call__(self, x: SimTensor, **kwargs: Any) -> SimTensor:
        return self.forward(x, **kwargs)

    def to(self, device: str) -> SimModule:
        """Move all parameters and child modules to a device."""
        for name, p in self._parameters.items():
            self._parameters[name] = p.to(device)
        for m in self._modules.values():
            m.to(device)
        return self

    def train(self, mode: bool = True) -> SimModule:
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self) -> SimModule:
        return self.train(False)

    def __repr__(self) -> str:
        lines = [f"{self.__class__.__name__}("]
        for name, module in self._modules.items():
            lines.append(f"  ({name}): {module}")
        lines.append(")")
        return "\n".join(lines)
