"""Independent, explicit PyTorch oracles for scalar-head recurrences.

Use FP64 for comparisons. The state axis is last, [batch, head, value, state].
Inputs to these functions have already received native gating and normalization.
"""
from collections.abc import Callable

import torch


def gdn_step(state, q, k, value, decay, beta):
    """Apply the signed Gated Delta rule and read after the write."""
    prediction = (state @ k.unsqueeze(-1)).squeeze(-1)
    write = beta.unsqueeze(-1) * (value - decay.unsqueeze(-1) * prediction)
    state = decay[..., None, None] * state + write.unsqueeze(-1) * k.unsqueeze(-2)
    return (state @ q.unsqueeze(-1)).squeeze(-1), state


def mamba_step(state, x, b, c, dt, a, skip):
    """Apply scalar Mamba-2 with dt after bias/softplus and A before discretization."""
    write = (dt.unsqueeze(-1) * x).unsqueeze(-1) * b.unsqueeze(-2)
    state = torch.exp(a * dt)[..., None, None] * state + write
    read = (state @ c.unsqueeze(-1)).squeeze(-1) + skip.unsqueeze(-1) * x
    return read, state


@torch.inference_mode()
def scan(step: Callable, state, *sequence_inputs):
    """Scan input tensors with time on axis 1. Returns all reads and final state."""
    if not sequence_inputs or sequence_inputs[0].shape[1] == 0:
        raise ValueError("A nonempty input sequence is required")
    outputs = []
    for values in zip(*(x.unbind(dim=1) for x in sequence_inputs), strict=True):
        output, state = step(state, *values)
        outputs.append(output)
    return torch.stack(outputs, dim=1), state


def project(vectors, basis):
    """Project [..., head, state] onto a per-head basis [head, state, rank]."""
    return torch.einsum("...hs,hsr->...hr", vectors, basis)


def normalize_gdn(q, k):
    width = q.shape[-1]
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * width**-0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    return q, k
