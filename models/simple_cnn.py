"""Simple CNN model for DDP simulation demos."""

from sim_torch.tensor import SimTensor
from sim_torch.nn.module import SimModule
from sim_torch.nn.layers import SimConv2d, SimBatchNorm2d, SimLinear


class SimpleCNN(SimModule):
    """A small CNN for quick DDP simulation.

    Architecture: 3 conv blocks -> flatten -> 2 FC layers
    ~2.3M parameters — small enough to show DDP working efficiently.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        # Conv blocks
        self._modules["conv1"] = SimConv2d(3, 32, kernel_size=3, padding=1)
        self._modules["bn1"] = SimBatchNorm2d(32)
        self._modules["conv2"] = SimConv2d(32, 64, kernel_size=3, padding=1)
        self._modules["bn2"] = SimBatchNorm2d(64)
        self._modules["conv3"] = SimConv2d(64, 128, kernel_size=3, padding=1)
        self._modules["bn3"] = SimBatchNorm2d(128)

        # FC layers (assuming 224x224 input -> 28x28 after 3 max pools)
        self._modules["fc1"] = SimLinear(128 * 28 * 28, 512)
        self._modules["fc2"] = SimLinear(512, num_classes)

    def forward(self, x: SimTensor) -> SimTensor:
        # Conv block 1: conv -> bn -> relu -> maxpool (224 -> 112)
        x = self._modules["conv1"](x)
        x = self._modules["bn1"](x)
        # Simulated maxpool: halve spatial dims
        n, c, h, w = x.shape
        x = SimTensor((n, c, h // 2, w // 2), dtype=x.dtype, device=x.device)

        # Conv block 2: conv -> bn -> relu -> maxpool (112 -> 56)
        x = self._modules["conv2"](x)
        x = self._modules["bn2"](x)
        n, c, h, w = x.shape
        x = SimTensor((n, c, h // 2, w // 2), dtype=x.dtype, device=x.device)

        # Conv block 3: conv -> bn -> relu -> maxpool (56 -> 28)
        x = self._modules["conv3"](x)
        x = self._modules["bn3"](x)
        n, c, h, w = x.shape
        x = SimTensor((n, c, h // 2, w // 2), dtype=x.dtype, device=x.device)

        # Flatten + FC
        n, c, h, w = x.shape
        x = SimTensor((n, c * h * w), dtype=x.dtype, device=x.device)
        x = self._modules["fc1"](x)
        x = self._modules["fc2"](x)

        return x
