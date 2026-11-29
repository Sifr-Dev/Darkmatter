"""Kernel-level implementations and their reference semantics."""

from darkmatter.kernels.attention import attention_reference, attention_sdpa
from darkmatter.kernels.attention_triton import attention_triton, triton_attention_available
from darkmatter.kernels.rmsnorm import RMSNorm, rmsnorm
from darkmatter.kernels.rmsnorm_jax import jax_available, rmsnorm_jax, rmsnorm_jax_jit
from darkmatter.kernels.rmsnorm_torch import rmsnorm_compiled
from darkmatter.kernels.rmsnorm_triton import rmsnorm_triton, triton_available

__all__ = [
    "RMSNorm",
    "rmsnorm",
    "rmsnorm_triton",
    "triton_available",
    "rmsnorm_torch" ,
    "rmsnorm_compiled",
    "rmsnorm_jax",
    "rmsnorm_jax_jit",
    "jax_available",
    "attention_reference",
    "attention_sdpa",
    "attention_triton",
    "triton_attention_available",
]
