"""Simulated neural network layers that only track parameter sizes."""

from __future__ import annotations

from sim_torch.tensor import SimTensor
from sim_torch.nn.module import SimModule


class SimLinear(SimModule):
    """Simulates nn.Linear — tracks weight and bias shapes."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self._parameters["weight"] = SimTensor((out_features, in_features))
        if bias:
            self._parameters["bias"] = SimTensor((out_features,))

    def forward(self, x: SimTensor) -> SimTensor:
        batch_dims = x.shape[:-1]
        return SimTensor((*batch_dims, self.out_features), dtype=x.dtype, device=x.device)

    def __repr__(self) -> str:
        return f"SimLinear(in={self.in_features}, out={self.out_features})"


class SimConv2d(SimModule):
    """Simulates nn.Conv2d — tracks kernel weight and bias shapes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.kernel_size = (kh, kw)
        self.stride = stride
        self.padding = padding
        self._parameters["weight"] = SimTensor((out_channels, in_channels, kh, kw))
        if bias:
            self._parameters["bias"] = SimTensor((out_channels,))

    def forward(self, x: SimTensor) -> SimTensor:
        # x: (N, C_in, H, W) -> (N, C_out, H_out, W_out)
        n, _, h, w = x.shape
        h_out = (h + 2 * self.padding - self.kernel_size[0]) // self.stride + 1
        w_out = (w + 2 * self.padding - self.kernel_size[1]) // self.stride + 1
        return SimTensor((n, self.out_channels, h_out, w_out), dtype=x.dtype, device=x.device)

    def __repr__(self) -> str:
        return (
            f"SimConv2d(in={self.in_channels}, out={self.out_channels}, "
            f"kernel={self.kernel_size})"
        )


class SimBatchNorm2d(SimModule):
    """Simulates nn.BatchNorm2d — tracks running stats parameters."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.num_features = num_features
        self._parameters["weight"] = SimTensor((num_features,))
        self._parameters["bias"] = SimTensor((num_features,))

    def forward(self, x: SimTensor) -> SimTensor:
        return SimTensor(x.shape, dtype=x.dtype, device=x.device)

    def __repr__(self) -> str:
        return f"SimBatchNorm2d({self.num_features})"
