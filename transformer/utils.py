from __future__ import annotations
import torch
from torch import Tensor


def generate_square_subsequent_mask(
    sz: int, device: torch.device | None = None
) -> Tensor:
    """Return an (sz, sz) mask with -inf above the main diagonal and 0.0 elsewhere.

    This is the standard *look-ahead* mask used in the decoder to prevent a
    position from attending to subsequent positions.

    Args:
        sz: sequence length
        device: optional device to place the mask

    Returns:
        Tensor of shape (sz, sz) with dtype=torch.float32
    """
    device = device if device is not None else torch.device("cpu")
    mask = torch.triu(torch.ones((sz, sz), device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf")).masked_fill(mask == 0, 0.0)
    return mask


def make_padding_mask(pad: Tensor, seq_len: int | None = None) -> Tensor:
    """Create a key_padding_mask (batch, seq_len) given lengths or pad booleans.

    Args:
        pad: Either boolean mask of shape (batch, seq) where True marks padding,
             or tensor of lengths of shape (batch,) indicating valid lengths.
        seq_len: If pad is lengths, you must pass seq_len to build the mask.

    Returns:
        Bool tensor of shape (batch, seq_len) where True indicates *pad* positions.
    """
    if pad.dtype == torch.bool:
        return pad
    if pad.dim() != 1:
        raise ValueError("If pad is lengths, it must be 1D (batch,)")
    if seq_len is None:
        raise ValueError("seq_len is required when pad is lengths.")
    rng = torch.arange(seq_len, device=pad.device)[None, :]
    return rng >= pad[:, None]
