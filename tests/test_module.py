"""Basic tests for SimModule and layers."""

from sim_torch.nn.module import SimModule
from sim_torch.nn.layers import SimLinear, SimConv2d, SimBatchNorm2d
from sim_torch.tensor import SimTensor


def test_linear_shapes():
    layer = SimLinear(128, 64)
    x = SimTensor((4, 128))
    out = layer(x)
    assert out.shape == (4, 64)


def test_conv2d_shapes():
    conv = SimConv2d(3, 16, kernel_size=3, padding=1)
    x = SimTensor((2, 3, 32, 32))
    out = conv(x)
    assert out.shape == (2, 16, 32, 32)


def test_module_parameters():
    layer = SimLinear(10, 5, bias=True)
    params = list(layer.parameters())
    assert len(params) == 2  # weight + bias


def test_nested_module():
    parent = SimModule()
    parent._modules["fc1"] = SimLinear(10, 5)
    parent._modules["fc2"] = SimLinear(5, 2)
    params = list(parent.parameters())
    assert len(params) == 4  # 2 layers * (weight + bias)


def test_module_to_device():
    layer = SimLinear(10, 5)
    layer.to("cuda:0")
    for p in layer.parameters():
        assert p.device == "cuda:0"
