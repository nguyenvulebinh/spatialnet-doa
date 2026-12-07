"""STFT and utterance normalization as plain `nn.Module`s.

Ported from NBSS (https://github.com/Audio-WestlakeU/NBSS), `models/io/stft.py` and
`models/io/norm.py`.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class STFT(nn.Module):

    def __init__(self, n_fft: int, n_hop: int, win_len: Optional[int] = None, win: str = 'hann_window') -> None:
        super().__init__()
        self.n_fft, self.n_hop, self.win_len = n_fft, n_hop, win_len if win_len is not None else n_fft
        self.repr = str((n_fft, n_hop, win, win_len))

        assert win in ['hann_window', 'sqrt_hann_window'], win
        if win == 'hann_window':
            window = torch.hann_window(self.n_fft)
        else:
            assert win == 'sqrt_hann_window', win
            window = torch.sqrt(torch.hann_window(self.n_fft))
        self.register_buffer('window', window)

    def stft(self, x: Tensor) -> Tuple[Tensor, int]:
        """
        Args:
            x: [..., time]

        Returns:
            the complex STFT domain representation of shape [..., freq, time] and the original
            length of the time domain waveform
        """
        shape = list(x.shape)
        x = x.reshape(-1, shape[-1])
        if x.is_cuda:
            with torch.autocast(device_type=x.device.type, dtype=torch.float32):
                X = torch.stft(x, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, return_complex=True)
        else:
            X = torch.stft(x, n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, return_complex=True)
        F, T = X.shape[-2:]
        X = X.reshape(shape=shape[:-1] + [F, T])
        return X, shape[-1]

    def istft(self, X: Tensor, original_len: int = None) -> Tensor:
        """
        Args:
            X: complex [..., F, T]
            original_len: returned by stft

        Returns:
            the time-domain waveform, shape [..., original_len]
        """
        shape = list(X.shape)
        X = X.reshape(-1, *shape[-2:])
        if X.is_cuda:
            with torch.autocast(device_type=X.device.type, dtype=torch.float32):
                xs = [torch.istft(X[b], n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, length=original_len) for b in range(X.shape[0])]
                x = torch.stack(xs, dim=0)
        else:
            xs = [torch.istft(X[b], n_fft=self.n_fft, hop_length=self.n_hop, win_length=self.win_len, window=self.window, length=original_len) for b in range(X.shape[0])]
            x = torch.stack(xs, dim=0)
        x = x.reshape(shape=shape[:-2] + [original_len])
        return x

    def extra_repr(self) -> str:
        return self.repr

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        return


class Norm(nn.Module):
    """Utterance-level magnitude normalization (mode='utterance', online=True in NBSS terms):
    every channel of `X` is divided by the reference channel's mean magnitude over frequency
    at each frame, and the same factor is used to invert the normalization on the network's
    output later.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def norm(self, X: Tensor, ref_channel: int) -> Tuple[Tensor, Any]:
        """
        Args:
            X: [B, C, F, T], complex

        Returns:
            the normalized tensor and (Xr, XrMM) needed to invert the normalization
        """
        Xr = X[:, [ref_channel], :, :].clone()  # [B,1,F,T], complex
        XrMM = torch.abs(Xr).mean(dim=(2,), keepdim=True) + self.eps  # [B,1,1,T]
        X = X / XrMM
        return X, (Xr, XrMM)

    def inorm(self, X: Tensor, norm_paras: Any) -> Tensor:
        _, XrMM = norm_paras
        return X * XrMM

    def extra_repr(self) -> str:
        return f"utterance, eps={self.eps}"
