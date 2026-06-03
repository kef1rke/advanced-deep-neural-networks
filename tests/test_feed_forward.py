import torch
from transformer.feed_forward import PositionwiseFeedForward


def test_positionwise_feed_forward_shapes():
    torch.manual_seed(0)
    b, t, d_model, d_ff = 3, 5, 16, 64
    x = torch.randn(b, t, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout=0.1, activation='relu')
    y = ff(x)
    assert y.shape == (b, t, d_model)
