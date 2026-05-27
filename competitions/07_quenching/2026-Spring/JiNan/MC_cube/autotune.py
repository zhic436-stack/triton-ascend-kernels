# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Copyright 2018-2020 Philippe Tillet
# Copyright 2020-2022 OpenAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""
Vector Addition
===============

In this tutorial, you will write a simple vector addition using Triton.

In doing so, you will learn about:

* The basic programming model of Triton.

* The `triton.jit` decorator, which is used to define Triton kernels.

* The best practices for validating and benchmarking your custom ops against native reference implementations.

"""

# %%
# Compute Kernel
# --------------

import torch
import torch_npu

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Autotune configuration
# ---------------------------------------------------------------------------
# Centralise the tunable knobs here so the search space is easy to extend
# without touching the kernel. Each entry is fed to `triton.autotune` as a
# `triton.Config`. On Ascend NPU the meaningful axes are:
#   * BLOCK_SIZE  — elements processed per program; must be a power of two
#                   that fits into UB and is large enough to amortise launch.
#   * num_warps   — number of warps per program; controls vector parallelism.
#   * num_stages  — software pipeline depth for load/compute overlap.
# Adjust the lists below to widen/narrow the search.

BLOCK_SIZES = [256, 512, 1024, 2048, 4096, 8192]
NUM_WARPS = [1, 2, 4]
NUM_STAGES = [1, 2, 3]


def get_autotune_config():
    """Build the Cartesian product of the tunable knobs above."""
    configs = []
    for block_size in BLOCK_SIZES:
        for num_warps in NUM_WARPS:
            for num_stages in NUM_STAGES:
                configs.append(
                    triton.Config(
                        {"BLOCK_SIZE": block_size},
                        num_warps=num_warps,
                        num_stages=num_stages,
                    )
                )
    return configs


@triton.autotune(configs=get_autotune_config(), key=["n_elements"])
@triton.jit
def add_kernel(
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    n_elements,  # Size of the vector.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
    # NOTE: `constexpr` so it can be used as a shape value.
):
    # There are multiple 'programs' processing different data. We identify which program
    # we are here:
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a vector of length 256 and block_size of 64, the programs
    # would each access the elements [0:64, 64:128, 128:192, 192:256].
    # Note that offsets is a list of pointers:
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Create a mask to guard memory operations against out-of-bounds accesses.
    mask = offsets < n_elements
    # Load inputs from DRAM, masking out any extra elements in case the input is not a
    # multiple of the block size.
    x_block = tl.load(x_ptr + offsets, mask=mask)
    y_block = tl.load(y_ptr + offsets, mask=mask)
    output = x_block + y_block
    # Write back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)


# %%
# Let's also declare a helper function to (1) allocate the output tensor
# and (2) enqueue the above kernel with appropriate grid/block sizes:


def add(x_in: torch.Tensor, y_in: torch.Tensor):
    output = torch.empty_like(x_in)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    add_kernel[grid](x_in, y_in, output, n_elements)
    return output


# %%
# We can now use the above function to compute the element-wise sum of two `torch.tensor` objects and test its correctness:
def main():
    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device="npu")
    y = torch.rand(size, device="npu")
    output_torch = x + y
    output_triton = add(x, y)
    print(output_torch)
    print(output_triton)
    print(
        f"The maximum difference between torch and triton is "
        f"{torch.max(torch.abs(output_torch - output_triton))}"
    )


if __name__ == "__main__":
    main()
