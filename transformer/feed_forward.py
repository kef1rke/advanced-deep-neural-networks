from __future__ import annotations
from typing import Literal
import torch
from torch import Tensor, nn


class PositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward network.

    Applies two linear layers with an activation in between to each position independently.
    Equivalent to a 1x1 convolution across the channel dimension.

    Args:
        d_model: input/output dimension
        d_ff: hidden dimension
        dropout: dropout probability
        activation: 'relu' or 'gelu'
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        activation: Literal["relu", "gelu"] = "relu",
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError("activation must be 'relu' or 'gelu'")

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc2(self.dropout(self.act(self.fc1(x))))
        return x
