import pytest

from triton_ascend_kernels.utils import is_arch35


# Skip decorated test cases on non-arch3.5 hardware (anything other than Ascend910_95 / Ascend950).
skip_if_not_arch35 = pytest.mark.skipif(
    not is_arch35(),
    reason="requires Ascend arch 3.5 (Ascend910_95 / Ascend950)",
)
