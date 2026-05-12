# kernel/__init__.py

# 声明对外公开的接口
__all__ = ["decode_attention_fwd_stage1", "select_block_n", "_fwd_kernel_stage1"]

from .triton_decode_attention import _fwd_kernel_stage1  # 可选导出，如果你想兼容旧代码
from .triton_decode_attention import decode_attention_fwd_stage1, select_block_n
