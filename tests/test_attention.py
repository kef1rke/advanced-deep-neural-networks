import torch
from transformer.attention import ScaledDotProductAttention, MultiHeadAttention


def test_scaled_dot_product_attention_shapes_and_masking():
    torch.manual_seed(0)
    b, h, t, s, d = 2, 3, 4, 5, 8
    Q = torch.randn(b, h, t, d)
    K = torch.randn(b, h, s, d)
    V = torch.randn(b, h, s, d)

    key_padding_mask = torch.zeros(b, s, dtype=torch.bool)
    key_padding_mask[:, -2:] = True

    attn = ScaledDotProductAttention()
    out, w = attn(Q, K, V, attn_mask=None, key_padding_mask=key_padding_mask)

    assert out.shape == (b, h, t, d)
    assert w.shape == (b, h, t, s)

    assert torch.allclose(w[:, :, :, -2:].sum(dim=-1), torch.zeros(b, h, t), atol=1e-6)

    sums = w[:, :, :, :-2].sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_multi_head_attention_shapes_and_masking():
    torch.manual_seed(0)
    b, t, s, d = 2, 4, 5, 16
    h = 4
    x_q = torch.randn(b, t, d)
    x_k = torch.randn(b, s, d)
    x_v = torch.randn(b, s, d)

    attn_mask = torch.triu(torch.ones(t, s), 1)
    attn_mask = attn_mask.masked_fill(attn_mask == 1, float("-inf")).masked_fill(
        attn_mask == 0, 0.0
    )

    key_padding_mask = torch.zeros(b, s, dtype=torch.bool)
    key_padding_mask[:, -1] = True

    mha = MultiHeadAttention(d_model=d, num_heads=h, dropout=0.0)
    out, weights = mha(
        x_q,
        x_k,
        x_v,
        attn_mask=attn_mask,
        key_padding_mask=key_padding_mask,
        need_weights=True,
    )

    assert out.shape == (b, t, d)
    assert weights.shape == (b, h, t, s)
    assert torch.allclose(weights[..., -1], torch.zeros(b, h, t), atol=1e-6)
