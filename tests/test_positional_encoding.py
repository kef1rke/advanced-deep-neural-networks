import torch
from transformer.positional_encoding import PositionalEncoding


def test_positional_encoding_values_at_pos0():
    d_model = 6
    pe = PositionalEncoding(d_model=d_model, max_len=10, dropout=0.0, scale=False)
    x = torch.zeros(1, 1, d_model)
    out = pe(x)

    assert torch.allclose(out[0, 0, 0::2], torch.zeros(3), atol=1e-6)
    assert torch.allclose(out[0, 0, 1::2], torch.ones(3), atol=1e-6)


def test_positional_encoding_shape_and_dropout():
    d_model = 32
    pe = PositionalEncoding(d_model=d_model, max_len=50, dropout=0.1, scale=True)
    x = torch.randn(4, 7, d_model)
    out = pe(x)
    assert out.shape == x.shape
