from __future__ import annotations
from typing import Optional, Tuple
import torch
from torch import Tensor, nn
import math


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention.

    Given queries (Q), keys (K), and values (V), compute:
        softmax((Q K^T) / sqrt(d_k) + mask) V

    - Supports an additive attention mask (attn_mask) where masked positions contain -inf.
    - Supports a key_padding_mask where True entries are masked (ignored).

    Shapes:
        Q: (batch, heads, tgt_len, d_k)
        K: (batch, heads, src_len, d_k)
        V: (batch, heads, src_len, d_v)
        attn_mask (optional): broadcastable to (batch, heads, tgt_len, src_len)
        key_padding_mask (optional): (batch, src_len) where True == pad

    Returns:
        output: (batch, heads, tgt_len, d_v)
        attn_weights: (batch, heads, tgt_len, src_len)
    """

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Q: Tensor,
        K: Tensor,
        V: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        d_k = Q.size(-1)
        # (batch, heads, tgt_len, src_len)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

        if attn_mask is not None:
            # Additive mask with -inf where we want to block attention
            scores = scores + attn_mask

        if key_padding_mask is not None:
            # Expand to (batch, 1, 1, src_len) to broadcast to all heads/tgt positions
            mask = key_padding_mask[:, None, None, :].to(dtype=torch.bool)
            scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = attn_weights @ V
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention.

    Projects inputs to queries, keys, values (per head), applies scaled dot-product
    attention in parallel, then concatenates and projects.

    Args:
        d_model: model dimension
        num_heads: number of attention heads (must divide d_model)
        dropout: dropout applied to attention weights and output projection

    Shapes:
        x_q: (batch, tgt_len, d_model)
        x_k: (batch, src_len, d_model)
        x_v: (batch, src_len, d_model)
        attn_mask: broadcastable to (batch, heads, tgt_len, src_len), contains 0 or -inf
        key_padding_mask: (batch, src_len) with True at PAD positions

    Returns:
        out: (batch, tgt_len, d_model)
        attn_weights (optional): (batch, heads, tgt_len, src_len) if need_weights=True
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn = ScaledDotProductAttention(dropout=dropout)
        self.out_dropout = nn.Dropout(dropout)

    def _shape(self, x: Tensor, seq_len: int, bsz: int) -> Tensor:
        # (batch, seq_len, d_model) -> (batch, heads, seq_len, d_k)
        return x.view(bsz, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def forward(
        self,
        x_q: Tensor,
        x_k: Tensor,
        x_v: Tensor,
        attn_mask: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:

        bsz, tgt_len, _ = x_q.size()
        bsz_k, src_len, _ = x_k.size()
        assert bsz == bsz_k, "Batch size mismatch between query and key/value"

        # Linear projections
        Q = self._shape(self.W_q(x_q), tgt_len, bsz)
        K = self._shape(self.W_k(x_k), src_len, bsz)
        V = self._shape(self.W_v(x_v), src_len, bsz)

        if attn_mask is not None:
            # Ensure mask is broadcastable to (batch, heads, tgt_len, src_len)
            if attn_mask.dim() == 2:
                attn_mask = attn_mask[None, None, :, :]
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask[:, None, :, :]

        # Scaled dot-product attention per head
        attn_out, attn_weights = self.attn(
            Q, K, V, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )

        # Concatenate heads
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(bsz, tgt_len, self.d_model)
        )
        out = self.out_proj(attn_out)
        out = self.out_dropout(out)

        if need_weights:
            return out, attn_weights
        return out, None
