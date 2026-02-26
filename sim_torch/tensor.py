"""SimTensor: Metadata-only tensor that tracks shape, dtype, device without real computation."""

from __future__ import annotations

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
}


class SimTensor:
    """Tracks metadata only. No actual computation."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str = "float32",
        device: str = "cpu",
        requires_grad: bool = False,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.requires_grad = requires_grad
        self.grad: SimTensor | None = None
        self.nbytes = self._calc_bytes()

    def _calc_bytes(self) -> int:
        elements = 1
        for s in self.shape:
            elements *= s
        return elements * DTYPE_SIZES.get(self.dtype, 4)

    def to(self, device: str) -> SimTensor:
        """Simulate H2D / D2H transfer."""
        return SimTensor(self.shape, self.dtype, device, self.requires_grad)

    def size(self) -> tuple[int, ...]:
        return self.shape

    def numel(self) -> int:
        elements = 1
        for s in self.shape:
            elements *= s
        return elements

    def __repr__(self) -> str:
        return f"SimTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"
