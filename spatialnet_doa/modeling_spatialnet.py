"""Hugging Face wrapper for DOA-conditioned SpatialNet.

The stack is encoder, then FiLM, then ``SpatialNetLayer`` and FiLM again for each layer,
then a decoder. ``theta_deg`` is required. There is no blind mode. The training loss is
negative SI-SDR, plus a silence loss when ``is_null`` is true.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import ModelOutput

from .audio_io import STFT, Norm
from .doa_film import DoaEmbedding, FiLMLayer
from .spatialnet_layer import SpatialNetLayer


class SpatialNetConfig(PretrainedConfig):
    model_type = "spatialnet_doa"

    def __init__(
        self,
        dim_hidden: int = 96,
        dim_ffn: int = 192,
        num_layers: int = 8,
        num_freqs: Optional[int] = None,
        dim_squeeze: int = 8,
        num_heads: int = 2,
        kernel_size: Tuple[int, int] = (5, 3),
        conv_groups: Tuple[int, int] = (8, 8),
        norms: Optional[List[str]] = None,
        encoder_kernel_size: int = 5,
        full_share: int = 0,
        channels: Optional[List[int]] = None,
        ref_channel: int = 0,
        n_fft: int = 512,
        n_hop: int = 256,
        sample_rate: int = 16000,
        dim_doa_embed: int = 64,
        **kwargs,
    ) -> None:
        if norms is None:
            norms = ["LN", "LN", "GN", "LN", "LN", "LN"]
        if channels is None:
            # Bundled 4-mic square. Training overrides this from the manifest's ``mics_m``.
            channels = [0, 1, 2, 3]
        if num_freqs is None:
            num_freqs = n_fft // 2 + 1

        self.dim_hidden = dim_hidden
        self.dim_ffn = dim_ffn
        self.num_layers = num_layers
        self.num_freqs = num_freqs
        self.dim_squeeze = dim_squeeze
        self.num_heads = num_heads
        self.kernel_size = list(kernel_size)
        self.conv_groups = list(conv_groups)
        self.norms = list(norms)
        self.encoder_kernel_size = encoder_kernel_size
        self.full_share = full_share
        self.channels = list(channels)
        self.ref_channel = ref_channel
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.sample_rate = sample_rate
        self.dim_doa_embed = dim_doa_embed
        super().__init__(**kwargs)


@dataclass
class SpatialNetOutput(ModelOutput):
    loss: Optional[Tensor] = None
    enhanced: Optional[Tensor] = None


def neg_si_sdr(preds: Tensor, target: Tensor) -> Tensor:
    """Negative scale-invariant SDR. preds/target: [B, T] -> [B]."""
    return -si_sdr(preds=preds, target=target)


class SpatialNetModel(PreTrainedModel):
    config_class = SpatialNetConfig

    def __init__(self, config: SpatialNetConfig) -> None:
        super().__init__(config)

        n_channels = len(config.channels)
        dim_input = 2 * n_channels
        dim_output = 2  # single complex target channel (real, imag)

        self.stft = STFT(n_fft=config.n_fft, n_hop=config.n_hop, win_len=config.n_fft)
        self.norm = Norm()

        self.doa_embedding = DoaEmbedding(config.dim_doa_embed)
        self.encoder = nn.Conv1d(dim_input, config.dim_hidden, kernel_size=config.encoder_kernel_size, padding="same")
        self.film_layers = nn.ModuleList([FiLMLayer(config.dim_hidden, config.dim_doa_embed) for _ in range(config.num_layers + 1)])

        full = None
        layers = []
        for l in range(config.num_layers):
            layer = SpatialNetLayer(
                dim_hidden=config.dim_hidden,
                dim_ffn=config.dim_ffn,
                dim_squeeze=config.dim_squeeze,
                num_freqs=config.num_freqs,
                num_heads=config.num_heads,
                kernel_size=tuple(config.kernel_size),
                conv_groups=tuple(config.conv_groups),
                norms=list(config.norms),
                full=full if l > config.full_share else None,
            )
            full = layer.full
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

        self.decoder = nn.Linear(config.dim_hidden, dim_output)

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        # Every submodule already initializes its own parameters in __init__ (matching the
        # ported NBSS code and DoaEmbedding/FiLMLayer's own defaults) -- nothing to do here.
        pass

    def forward(
        self,
        mixture: Tensor,
        theta_deg: Tensor,
        target: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
        is_null: Optional[Tensor] = None,
        **kwargs,
    ) -> SpatialNetOutput:
        """
        Args:
            mixture: [B, C, T_samples], float32, waveform roughly in [-1, 1]
            theta_deg: [B], float32, degrees -- always required
            target: [B, T_samples], float32, optional -- omitted at inference
            lengths: [B], int64, optional -- true (unpadded) sample counts, used to mask the
                loss when the collator has zero-padded a batch
            is_null: [B], bool, optional -- rows whose queried `theta_deg` has no speaker.
                SI-SDR against an all-zero target is undefined, so these rows use
                `_null_output_loss` instead. Omit when a batch has none.

        Returns:
            SpatialNetOutput(loss, enhanced)
        """
        if theta_deg is None:
            raise ValueError("theta_deg is required: DOA conditioning is always on, there is no blind mode.")

        B = mixture.shape[0]
        x = mixture[:, self.config.channels, :]

        X, orig_len = self.stft.stft(x)  # [B,C,F,T], complex
        ref_idx = self.config.channels.index(self.config.ref_channel)
        X, norm_paras = self.norm.norm(X, ref_channel=ref_idx)

        F_bins, T_frames = X.shape[-2], X.shape[-1]
        Xri = torch.view_as_real(X.permute(0, 2, 3, 1)).reshape(B, F_bins, T_frames, -1)  # [B,F,T,2C]

        doa_embed = self.doa_embedding(theta_deg)  # [B, dim_doa_embed]

        h = self.encoder(Xri.reshape(B * F_bins, T_frames, -1).permute(0, 2, 1)).permute(0, 2, 1)  # [B*F,T,H]
        H = h.shape[-1]
        h = h.reshape(B, F_bins, T_frames, H)
        h = self.film_layers[0](h, doa_embed)
        for i, layer in enumerate(self.layers):
            h, _ = layer(h)
            h = self.film_layers[i + 1](h, doa_embed)

        out = self.decoder(h)  # [B,F,T,2]
        out_complex = torch.view_as_complex(out.float().contiguous())  # [B,F,T]

        Yr_hat = self.norm.inorm(out_complex.unsqueeze(1), norm_paras).squeeze(1)  # [B,F,T]
        enhanced = self.stft.istft(Yr_hat, original_len=orig_len)  # [B, T_samples]

        loss = None
        if target is not None:
            ref_wave = mixture[:, self.config.ref_channel, :]  # raw ref-mic waveform, same length as `enhanced`
            loss = self._compute_loss(enhanced, target, lengths, is_null=is_null, ref_wave=ref_wave)

        return SpatialNetOutput(loss=loss, enhanced=enhanced)

    @staticmethod
    def _null_output_loss(enhanced_i: Tensor, ref_wave_i: Tensor, eps: float = 1e-8) -> Tensor:
        """Output power relative to the (raw) reference-mic input power, in dB, for one
        null-direction row -- minimizing it drives the enhanced output toward silence. Plain
        SI-SDR against an all-zero target is undefined (the scale-fitting `alpha` in
        `si_sdr` divides by `dot(ref, ref)`), so this null branch is the loss counterpart to
        the shared silence target `write_session_outputs` points these rows at."""
        out_power = (enhanced_i ** 2).mean()
        ref_power = (ref_wave_i ** 2).mean() + eps
        return (10.0 * torch.log10(out_power / ref_power + eps)).reshape(1)

    @staticmethod
    def _compute_loss(
        enhanced: Tensor,
        target: Tensor,
        lengths: Optional[Tensor],
        is_null: Optional[Tensor] = None,
        ref_wave: Optional[Tensor] = None,
    ) -> Tensor:
        if is_null is None or not bool(is_null.any()):
            if lengths is None:
                return neg_si_sdr(enhanced, target).mean()
            losses = []
            for i in range(enhanced.shape[0]):
                L = int(lengths[i])
                losses.append(neg_si_sdr(enhanced[i:i + 1, :L], target[i:i + 1, :L]))
            return torch.cat(losses).mean()

        losses = []
        for i in range(enhanced.shape[0]):
            L = int(lengths[i]) if lengths is not None else enhanced.shape[-1]
            e_i = enhanced[i:i + 1, :L]
            if bool(is_null[i]):
                losses.append(SpatialNetModel._null_output_loss(e_i, ref_wave[i:i + 1, :L]))
            else:
                losses.append(neg_si_sdr(e_i, target[i:i + 1, :L]))
        return torch.cat(losses).mean()
