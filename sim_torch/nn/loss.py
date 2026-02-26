"""Simulated loss functions."""

from sim_torch.tensor import SimTensor


class SimCrossEntropyLoss:
    """Simulates nn.CrossEntropyLoss — returns a scalar SimTensor."""

    def __call__(self, predictions: SimTensor, targets: SimTensor) -> SimTensor:
        return SimTensor(shape=(1,), dtype=predictions.dtype, device=predictions.device)
