"""One-layer frequency-token Transformer adapted from legacy TokenIdentityExpert.

The old model used input_tokenizer -> input_normalization -> input_projection
-> learned position_embedding -> TransformerEncoder -> token_normalization
-> mean token pooling -> embedding_projection. Here each token is a verified
PLV frequency layer, *not* an identity / fatigue token. Weights are NEW.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SingleLayerFrequencyTransformer(nn.Module):
    """Classify triad behavioral label from [batch,5,features] PLV tokens."""

    def __init__(self, *, n_bands: int = 5, n_features: int = 102,
                 hidden: int = 32, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if n_bands != 5 or n_features <= 0 or hidden <= 0 or heads <= 0 or hidden % heads:
            raise ValueError("Expected five frequency bands and valid attention dimensions")
        self.input_tokenizer = nn.Identity()
        self.input_normalization = nn.LayerNorm(n_features)
        self.input_projection = nn.Linear(n_features, hidden)
        self.position_embedding = nn.Parameter(torch.zeros(1, n_bands, hidden))
        nn.init.normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=2 * hidden,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.token_normalization = nn.LayerNorm(hidden)
        self.embedding_projection = nn.Linear(hidden, hidden)
        self.classifier = nn.Linear(hidden, 2)

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Held-out attention [batch,5,5], averaged over heads.

        Mirrors old transformer_attention_maps() but for ONE encoder layer.
        Attention is a model communication pattern, not measured physiological
        cross-frequency coupling or a causal feature-importance estimate.
        """
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] != self.input_projection.in_features:
            raise ValueError("Expected [batch,5,n_features] frequency tokens")
        tokens = self.input_projection(self.input_normalization(self.input_tokenizer(x)))
        tokens = tokens + self.position_embedding
        layer = self.encoder.layers[0]
        attn_input = layer.norm1(tokens) if layer.norm_first else tokens
        _out, weights = layer.self_attn(
            attn_input, attn_input, attn_input,
            need_weights=True, average_attn_weights=False,
        )
        return weights.mean(dim=1)

    def forward(self, x: torch.Tensor, *, return_embedding: bool = False):
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] != self.input_projection.in_features:
            raise ValueError("Expected [batch,5,n_features] frequency tokens")
        tokens = self.input_tokenizer(x)
        tokens = self.input_normalization(tokens)
        tokens = self.input_projection(tokens) + self.position_embedding
        tokens = self.encoder(tokens)
        tokens = self.token_normalization(tokens)
        pooled = tokens.mean(dim=1)
        embedding = F.normalize(self.embedding_projection(pooled), p=2, dim=-1)
        logits = self.classifier(embedding)
        return (logits, embedding) if return_embedding else logits


class FlattenedLinearBaseline(nn.Module):
    """Conventional L2-regularized logistic head; no attention or hidden layer."""

    def __init__(self, *, n_bands: int = 5, n_features: int = 102):
        super().__init__()
        self.n_bands, self.n_features = n_bands, n_features
        self.classifier = nn.Linear(n_bands * n_features, 2)

    def forward(self, x: torch.Tensor):
        if x.ndim != 3 or x.shape[1:] != (self.n_bands, self.n_features):
            raise ValueError("Expected band-token tensor")
        return self.classifier(x.flatten(start_dim=1))
