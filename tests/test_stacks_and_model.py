import torch
from transformer.stacks import Encoder, Decoder
from transformer.model import Transformer
from transformer.utils import generate_square_subsequent_mask


def test_encoder_decoder_stacks():
    torch.manual_seed(0)
    b, s, t, d = 2, 7, 6, 64
    h, d_ff = 8, 128

    enc = Encoder(num_layers=2, d_model=d, num_heads=h, d_ff=d_ff, dropout=0.1)
    dec = Decoder(num_layers=2, d_model=d, num_heads=h, d_ff=d_ff, dropout=0.1)

    src = torch.randn(b, s, d)
    memory = enc(src)
    assert memory.shape == (b, s, d)

    tgt = torch.randn(b, t, d)
    tgt_mask = generate_square_subsequent_mask(t)
    out = dec(tgt, memory, tgt_mask=tgt_mask)
    assert out.shape == (b, t, d)


def test_full_transformer_forward():
    torch.manual_seed(0)
    src_vocab = 50
    tgt_vocab = 60
    model = Transformer(src_vocab, tgt_vocab, d_model=64, num_encoder_layers=2, num_decoder_layers=2, num_heads=8, d_ff=128)

    b, s, t = 3, 5, 6
    src = torch.randint(0, src_vocab, (b, s))
    tgt_in = torch.randint(0, tgt_vocab, (b, t))

    src_pad = torch.zeros(b, s, dtype=torch.bool)
    tgt_pad = torch.zeros(b, t, dtype=torch.bool)

    logits = model(src, tgt_in, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
    assert logits.shape == (b, t, tgt_vocab)
    assert torch.isfinite(logits).all()
