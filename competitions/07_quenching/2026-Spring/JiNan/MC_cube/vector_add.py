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


@triton.jit
def add_kernel(
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    n_elements,  # Size of the vector.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
    # NOTE: `constexpr` so it can be used as a shape value.
):
    # On Ascend NPU the launch grid (number of programs) is bounded, so for very
    # large `n_elements` we cannot use one program per BLOCK_SIZE block. Instead
    # each program iterates over a strided subset of blocks (grid-stride loop),
    # which lets a small, fixed grid cover an arbitrarily large input.
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    num_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for i in range(pid, num_blocks, num_programs):
        block_start = i * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x_block = tl.load(x_ptr + offsets, mask=mask)
        y_block = tl.load(y_ptr + offsets, mask=mask)
        output = x_block + y_block
        tl.store(output_ptr + offsets, output, mask=mask)


# %%
# Let's also declare a helper function to (1) allocate the output tensor
# and (2) enqueue the above kernel with appropriate grid/block sizes:


def add(x_in: torch.Tensor, y_in: torch.Tensor):
    output = torch.empty_like(x_in)
    n_elements = output.numel()
    block_size = 8192
    # Fix the grid to a small number of programs (~ NPU AI core count). Each
    # program will loop over multiple block_size-sized tiles via the grid-stride
    # loop inside add_kernel.
    num_programs = 32
    grid = (min(num_programs, triton.cdiv(n_elements, block_size)),)
    add_kernel[grid](x_in, y_in, output, n_elements, BLOCK_SIZE=block_size)
    return output


# %%
# We can now use the above function to compute the element-wise sum of two `torch.tensor` objects and test its correctness:
def main():
    torch.manual_seed(0)
    size = 98432 * 4096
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
