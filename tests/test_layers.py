import torch
from transformer.layers import EncoderLayer, DecoderLayer
from transformer.utils import generate_square_subsequent_mask


def test_encoder_layer_forward():
    torch.manual_seed(0)
    b, s, d = 2, 6, 32
    h, d_ff = 4, 64
    x = torch.randn(b, s, d)
    pad_mask = torch.zeros(b, s, dtype=torch.bool)
    pad_mask[:, -1] = True

    layer = EncoderLayer(d_model=d, num_heads=h, d_ff=d_ff, dropout=0.1)
    y = layer(x, src_mask=None, src_key_padding_mask=pad_mask)
    assert y.shape == (b, s, d)


def test_decoder_layer_causal_and_cross_attention():
    torch.manual_seed(0)
    b, t, s, d = 2, 5, 6, 32
    h, d_ff = 4, 64
    x = torch.randn(b, t, d)
    mem = torch.randn(b, s, d)

    tgt_mask = generate_square_subsequent_mask(t)
    tgt_pad_mask = torch.zeros(b, t, dtype=torch.bool)
    mem_pad_mask = torch.zeros(b, s, dtype=torch.bool)

    layer = DecoderLayer(d_model=d, num_heads=h, d_ff=d_ff, dropout=0.1)
    y = layer(x, memory=mem, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_pad_mask, memory_key_padding_mask=mem_pad_mask)
    assert y.shape == (b, t, d)
