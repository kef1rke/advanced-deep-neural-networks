from __future__ import annotations
from typing import Optional, Literal, Tuple
import torch
from torch import Tensor, nn

from .positional_encoding import PositionalEncoding
from .stacks import Encoder, Decoder
from .utils import generate_square_subsequent_mask


class Transformer(nn.Module):
    """Full Transformer model.

    This combines token embeddings, positional encodings, encoder/decoder stacks,
    and a final linear projection to vocabulary logits.

    Args:
        src_vocab_size: size of source vocabulary
        tgt_vocab_size: size of target vocabulary
        d_model: model dimension
        num_encoder_layers: number of encoder layers (N)
        num_decoder_layers: number of decoder layers (N)
        num_heads: attention heads (h)
        d_ff: feed-forward hidden size
        dropout: dropout rate
        activation: 'relu' or 'gelu'
        tie_decoder_output: if True, share weights between decoder embedding and output projection
        share_all_embeddings: if True, share src and tgt embeddings as well (requires same vocab size)
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu"] = "relu",
        tie_decoder_output: bool = True,
        share_all_embeddings: bool = False,
        max_len: int = 10000,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Embeddings
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)

        # Positional encodings
        self.pos_encoding_src = PositionalEncoding(
            d_model, max_len=max_len, dropout=dropout, scale=True
        )
        self.pos_encoding_tgt = PositionalEncoding(
            d_model, max_len=max_len, dropout=dropout, scale=True
        )

        # Stacks
        self.encoder = Encoder(
            num_encoder_layers,
            d_model,
            num_heads,
            d_ff,
            dropout=dropout,
            activation=activation,
        )
        self.decoder = Decoder(
            num_decoder_layers,
            d_model,
            num_heads,
            d_ff,
            dropout=dropout,
            activation=activation,
        )

        # Generator (pre-softmax linear)
        self.generator = nn.Linear(d_model, tgt_vocab_size, bias=False)

        # Optional weight tying
        if tie_decoder_output:
            self.generator.weight = self.tgt_embed.weight  # tie weights

        if share_all_embeddings:
            if src_vocab_size != tgt_vocab_size:
                raise ValueError(
                    "share_all_embeddings=True requires src and tgt vocab to be equal size."
                )
            self.src_embed.weight = (
                self.tgt_embed.weight
            )  # share src/tgt embedding matrices

    def encode(
        self, src_tokens: Tensor, src_key_padding_mask: Optional[Tensor] = None
    ) -> Tensor:
        """Encode source tokens to memory.

        Args:
            src_tokens: (batch, src_len) integer token ids
            src_key_padding_mask: (batch, src_len) True at PAD positions

        Returns:
            memory: (batch, src_len, d_model)
        """
        x = self.src_embed(src_tokens)
        x = self.pos_encoding_src(x)
        memory = self.encoder(
            x, src_mask=None, src_key_padding_mask=src_key_padding_mask
        )
        return memory

    def decode(
        self,
        tgt_tokens: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        x = self.tgt_embed(tgt_tokens)
        x = self.pos_encoding_tgt(x)
        x = self.decoder(
            x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        logits = self.generator(x)
        return logits

    def forward(
        self,
        src_tokens: Tensor,
        tgt_tokens_in: Tensor,
        src_key_padding_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        use_autoregressive_mask: bool = True,
    ) -> Tensor:
        """Compute logits for the next-token distribution at each position in tgt_tokens_in.

        Args:
            src_tokens: (batch, src_len) source token ids
            tgt_tokens_in: (batch, tgt_len) target input token ids (shifted right)
            src_key_padding_mask: (batch, src_len) True at PAD
            tgt_key_padding_mask: (batch, tgt_len) True at PAD
            use_autoregressive_mask: if True, apply causal mask to decoder self-attention

        Returns:
            logits: (batch, tgt_len, tgt_vocab_size)
        """
        memory = self.encode(src_tokens, src_key_padding_mask=src_key_padding_mask)

        tgt_mask = None
        if use_autoregressive_mask:
            tgt_len = tgt_tokens_in.size(1)
            tgt_mask = generate_square_subsequent_mask(
                tgt_len, device=tgt_tokens_in.device
            )

        logits = self.decode(
            tgt_tokens_in,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return logits
