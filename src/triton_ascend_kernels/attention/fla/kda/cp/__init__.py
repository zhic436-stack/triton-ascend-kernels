# Copyright © 2026 Huawei Technologies Co., Ltd.
# Based on flash-linear-attention: https://github.com/fla-org/flash-linear-attention
#
# This file contains code copied and/or modified from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li


# Context Parallel operators and utilities

from .comm import (
    all_gather_into_tensor,
    all_reduce_sum,
    conv_cp_send_recv_bwd,
    conv_cp_send_recv_fwd,
    send_recv_bwd,
    send_recv_fwd,
)
from .context import (
    FLACPContext,
    build_cp_context,
)

__all__ = [
    "FLACPContext",
    "all_gather_into_tensor",
    "all_reduce_sum",
    "build_cp_context",
    "conv_cp_send_recv_bwd",
    "conv_cp_send_recv_fwd",
    "send_recv_bwd",
    "send_recv_fwd",
]
