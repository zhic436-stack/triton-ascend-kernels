"""
Dequant-SwiGLU-Quant Triton Operator

This module provides a Triton implementation of the dequant_swiglu_quant operator,
which performs dequantization, SwiGLU activation, and quantization in a single operation.
"""

__version__ = "2.0.0"

from .dequant_swiglu_quant import (
    dequant_swiglu_quant,
)

__all__ = [
    "dequant_swiglu_quant",
]
