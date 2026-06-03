from __future__ import annotations
from typing import Optional
import torch
from torch import Tensor, nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Adds fixed sinusoidal encodings to token embeddings to inject position information
    without recurrence or convolution.

    Args:
        d_model: model dimension
        max_len: maximum sequence length supported
        dropout: dropout applied after adding positional encodings
        scale: if True, multiply input embeddings by sqrt(d_model) before addition.
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 10000,
        dropout: float = 0.0,
        scale: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.scale = scale
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe, persistent=False)

        self.d_model = d_model

    def forward(self, x: Tensor) -> Tensor:
        """Add positional encodings to embeddings.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            Tensor of same shape with positional encodings added.
        """
        if self.scale:
            x = x * math.sqrt(self.d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)
