"""Basic tests for SimTensor."""

from sim_torch.tensor import SimTensor


def test_tensor_creation():
    t = SimTensor((2, 3, 4))
    assert t.shape == (2, 3, 4)
    assert t.dtype == "float32"
    assert t.device == "cpu"
    assert t.nbytes == 2 * 3 * 4 * 4  # float32 = 4 bytes


def test_tensor_to_device():
    t = SimTensor((10,), device="cpu")
    t_gpu = t.to("cuda:0")
    assert t_gpu.device == "cuda:0"
    assert t_gpu.shape == t.shape


def test_tensor_numel():
    t = SimTensor((3, 4, 5))
    assert t.numel() == 60


def test_tensor_fp16_size():
    t = SimTensor((100,), dtype="float16")
    assert t.nbytes == 100 * 2
