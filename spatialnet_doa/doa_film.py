"""Shared DOA embedding and FiLM modulation.

`DoaEmbedding` turns a batch of target azimuths into one small shared embedding per forward
call. `FiLMLayer` reads that same embedding at every stage boundary of `SpatialNet` (once
after the encoder, once after each `SpatialNetLayer`) to modulate the T-F hidden
representation. Both are plain `nn.Module`s with no audio/STFT dependency.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class DoaEmbedding(nn.Module):
    """`theta_deg -> [cos(theta), sin(theta)] -> small shared MLP -> doa_embed`."""

    def __init__(self, dim_doa_embed: int) -> None:
        super().__init__()
        self.dim_doa_embed = dim_doa_embed
        self.mlp = nn.Sequential(
            nn.Linear(2, dim_doa_embed),
            nn.SiLU(),
            nn.Linear(dim_doa_embed, dim_doa_embed),
        )

    def forward(self, theta_deg: Tensor) -> Tensor:
        """
        Args:
            theta_deg: shape [B], degrees

        Returns:
            doa_embed: shape [B, dim_doa_embed]
        """
        theta_rad = theta_deg.to(torch.float32) * (math.pi / 180.0)
        trig = torch.stack([torch.cos(theta_rad), torch.sin(theta_rad)], dim=-1)  # [B, 2]
        return self.mlp(trig)


class FiLMLayer(nn.Module):
    """One tiny `Linear(dim_doa_embed, 2*dim_hidden)` producing `(gamma, beta)`."""

    def __init__(self, dim_hidden: int, dim_doa_embed: int) -> None:
        super().__init__()
        self.dim_hidden = dim_hidden
        self.to_gamma_beta = nn.Linear(dim_doa_embed, 2 * dim_hidden)

    def forward(self, x: Tensor, doa_embed: Tensor) -> Tensor:
        """
        Args:
            x: shape [B, F, T, dim_hidden]
            doa_embed: shape [B, dim_doa_embed]

        Returns:
            modulated x, shape [B, F, T, dim_hidden]
        """
        gamma, beta = self.to_gamma_beta(doa_embed).chunk(2, dim=-1)  # each [B, dim_hidden]
        gamma = gamma[:, None, None, :]
        beta = beta[:, None, None, :]
        return x * (1 + gamma) + beta
