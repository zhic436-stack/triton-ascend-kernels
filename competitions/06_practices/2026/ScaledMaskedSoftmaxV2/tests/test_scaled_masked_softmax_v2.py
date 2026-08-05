import torch
import pytest
import triton

from golden import golden
from ScaledMaskedSoftmaxV2 import fused_scale_mask_softmax
from helper import calculate_errors, current_device_str

if current_device_str() == "npu":
    import torch_npu

print("Current device: ", current_device_str())
DEVICE = [current_device_str()]

SHAPES = [(1, 1, 32, 32), (2, 2, 32, 32), (10, 2, 128, 1024), (356, 12, 512, 384)]

BASE_DTYPES = [torch.float32, torch.float16]
if current_device_str() == "npu":
    FLOAT_DTYPES = BASE_DTYPES + [torch.bfloat16]
else:
    FLOAT_DTYPES = BASE_DTYPES
FLOAT_DTYPES = [torch.float32]
SCALE = [1.0, 0.125, 10.0]


@pytest.mark.ScaledMaskedSoftmaxV2
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("scale", SCALE)
def test_accuracy_fused_scale_mask_softmax(shape, dtype, scale, warmup=5):
    if len(shape) != 4:
        pytest.skip("only support 4-dim scalar tensors.")

    B, N, S1, S2 = shape
    x = torch.randn(B, N, S1, S2, dtype=dtype, device="npu")
    mask = torch.randint(0, 2, (B, N, S1, S2), device="npu").bool()

    for _ in range(warmup):
        _ = fused_scale_mask_softmax(x, mask, scale)

    y_triton = fused_scale_mask_softmax(x, mask, scale)
    y_torch = golden(x, mask, scale)

    print(calculate_errors(y_triton.to("cpu"), y_torch.to("cpu")))
    assert torch.allclose(y_triton.to("cpu"), y_torch.to("cpu"), atol=1e-5)

    return True


def test_performance_fused_scale_mask_softmax(shape, dtype, scale, warmup=5):
    if not test_accuracy_fused_scale_mask_softmax(shape, dtype, scale, warmup):
        print("accuracy failed")
        return
    B, N, S1, S2 = shape
    x = torch.randn(B, N, S1, S2, dtype=dtype, device="npu")
    mask = torch.randint(0, 2, (B, N, S1, S2), device="npu").bool()

    quantiles = [0.5, 0.2, 0.8]

    ms, min_ms, max_ms = triton.testing.do_bench(
        lambda: fused_scale_mask_softmax(x, mask, scale), quantiles=quantiles
    )

    bytes_per_iter = (
        2 * x.numel() * x.element_size() + mask.numel() * mask.element_size()
    )
    gbps = bytes_per_iter / 1e9 / (ms / 1000)
    print("gbps:", gbps)
    print("Triton:", ms, min_ms, max_ms)

    ms_golden, min_ms, max_ms = triton.testing.do_bench(
        lambda: golden(x, mask, scale), quantiles=quantiles
    )
    print("Torch:", ms_golden, min_ms, max_ms)
    print("提升比:", ms_golden / ms)


if __name__ == "__main__":
    torch.manual_seed(42)
    test_performance_fused_scale_mask_softmax((2, 8, 512, 4096), torch.float32, 0.125)
