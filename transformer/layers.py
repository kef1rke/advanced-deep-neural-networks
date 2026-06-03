from __future__ import annotations
from typing import Optional, Literal
import torch
from torch import Tensor, nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward


class AddNorm(nn.Module):
    """Residual connection followed by LayerNorm: LayerNorm(x + sublayer(x))."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, sublayer_out: Tensor) -> Tensor:
        return self.norm(x + self.dropout(sublayer_out))


class EncoderLayer(nn.Module):
    """Single Transformer encoder layer.

    Sub-layers:
      1) Multi-head self-attention
      2) Position-wise feed-forward network

    Each sub-layer is wrapped with residual connection + LayerNorm (post-norm).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu"] = "relu",
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.addnorm1 = AddNorm(d_model, dropout)
        self.ff = PositionwiseFeedForward(
            d_model, d_ff, dropout=dropout, activation=activation
        )
        self.addnorm2 = AddNorm(d_model, dropout)

    def forward(
        self,
        x: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # Self-attention
        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        x = self.addnorm1(x, attn_out)
        # Feed-forward
        ff_out = self.ff(x)
        x = self.addnorm2(x, ff_out)
        return x


class DecoderLayer(nn.Module):
    """Single Transformer decoder layer.

    Sub-layers:
      1) Masked multi-head self-attention (prevent attending to subsequent positions)
      2) Multi-head cross-attention over the encoder output
      3) Position-wise feed-forward network

    Each sub-layer uses residual connection + LayerNorm (post-norm).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu"] = "relu",
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.addnorm1 = AddNorm(d_model, dropout)

        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.addnorm2 = AddNorm(d_model, dropout)

        self.ff = PositionwiseFeedForward(
            d_model, d_ff, dropout=dropout, activation=activation
        )
        self.addnorm3 = AddNorm(d_model, dropout)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # Masked self-attention
        self_attn_out, _ = self.self_attn(
            x,
            x,
            x,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )
        x = self.addnorm1(x, self_attn_out)

        # Cross-attention over encoder memory
        cross_attn_out, _ = self.cross_attn(
            x,
            memory,
            memory,
            attn_mask=None,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        x = self.addnorm2(x, cross_attn_out)

        # Feed-forward
        ff_out = self.ff(x)
        x = self.addnorm3(x, ff_out)
        return x
