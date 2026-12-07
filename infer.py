#!/usr/bin/env python
"""Enhance one or more target azimuths from a multichannel recording.

Selects the microphone channels, resamples to the model rate, and writes one mono
``enhanced_theta{deg}.wav`` per azimuth. ``--visualize-doa`` also runs classical NormMUSIC and
writes ``doa_estimated.json`` / ``doa_estimated.png``, a cross-check for the angles you request.

The defaults are the bundled checkpoint and ``samples/XVF3800_sample.wav``, a 6-channel
XVF3800 capture whose raw microphones are channels 2-5.

Usage:
    python infer.py
    python infer.py --wav rec.wav --mic-channels 2,3,4,5 --theta-range 0-315 --theta-step 45
    pip install -r requirements-viz.txt
    python infer.py --visualize-doa
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from spatialnet_doa import SpatialNetModel  # noqa: E402

_DEFAULT_THETA_DEG = [45.0, 315.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wav", type=Path, default=_REPO_ROOT / "samples" / "XVF3800_sample.wav", help="multichannel WAV")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=_REPO_ROOT / "checkpoints" / "spatialnet_doa_xvf3800",
        help="Hugging Face checkpoint directory (config.json + weights)",
    )
    parser.add_argument(
        "--mic-channels",
        type=str,
        default="2,3,4,5",
        help="comma-separated 0-based recording channels, in the geometry's mics_m order",
    )
    parser.add_argument(
        "--geo",
        type=Path,
        default=_REPO_ROOT / "samples" / "geo" / "square_66mm.json",
        help="microphone geometry JSON, used by --visualize-doa",
    )
    theta = parser.add_mutually_exclusive_group()
    theta.add_argument("--theta-deg", type=float, nargs="+", default=None, help="target azimuth(s) in degrees (default: 45 315)")
    theta.add_argument("--theta-range", type=str, default=None, metavar="START-END", help="inclusive range, e.g. 0-315 (needs --theta-step)")
    parser.add_argument("--theta-step", type=float, default=None, help="step in degrees for --theta-range")
    parser.add_argument("--batch-size", type=int, default=8, help="azimuths per forward pass")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "runs" / "infer")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--target-db", type=float, default=-23.0, help="RMS level in dBFS for each enhanced wav")
    parser.add_argument("--no-normalize", action="store_true", help="write raw model output (only clip safety applies)")
    parser.add_argument("--max-gain-db", type=float, default=30.0, help="cap on normalization gain, for near-silent outputs")
    parser.add_argument("--visualize-doa", action="store_true", help="also run NormMUSIC (install requirements-viz.txt)")
    return parser.parse_args()


def parse_channels(spec: str) -> List[int]:
    channels = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not channels:
        raise ValueError("--mic-channels must list at least one index")
    return channels


def _parse_theta_range(spec: str) -> Tuple[float, float]:
    parts = [p.strip() for p in spec.replace(",", "-").split("-")]
    if len(parts) != 2 or parts[0] == "" or parts[1] == "":
        raise ValueError(f"--theta-range must look like START-END, got {spec!r}")
    return float(parts[0]), float(parts[1])


def resolve_theta_deg(theta_deg: Optional[Sequence[float]], theta_range: Optional[str], theta_step: Optional[float]) -> List[float]:
    """Azimuths from --theta-deg, or from an inclusive --theta-range / --theta-step."""
    if theta_range is not None:
        if theta_step is None:
            raise ValueError("--theta-range requires --theta-step")
        if theta_step <= 0:
            raise ValueError(f"--theta-step must be > 0, got {theta_step}")
        lo, hi = _parse_theta_range(theta_range)
        if hi < lo:
            raise ValueError(f"--theta-range end must be >= start, got {theta_range!r}")
        n = int(round((hi - lo) / theta_step))
        thetas = [lo + i * theta_step for i in range(n + 1)]
        if abs(thetas[-1] - hi) > 1e-6:
            thetas.append(hi)
        else:
            thetas[-1] = hi
        return thetas
    if theta_step is not None:
        raise ValueError("--theta-step requires --theta-range (or use --theta-deg)")
    if theta_deg is not None:
        return [float(t) for t in theta_deg]
    return list(_DEFAULT_THETA_DEG)


def _normalize_to_target_db(x: np.ndarray, target_db: float, max_gain_db: float, peak_ceiling: float = 0.98) -> Tuple[np.ndarray, float]:
    """RMS-normalize to `target_db`, with the gain capped by `max_gain_db` and by clipping."""
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    if rms < 1e-9:
        return x, 0.0
    gain_db = float(np.clip(target_db - 20.0 * np.log10(rms), -max_gain_db, max_gain_db))
    gain = 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(x)))
    if peak > 0 and gain > peak_ceiling / peak:
        gain = peak_ceiling / peak
        gain_db = 20.0 * np.log10(gain)
    return x * gain, gain_db


def write_wav(path: Path, audio: np.ndarray, sample_rate: int, target_db: Optional[float] = None, max_gain_db: float = 30.0) -> Optional[float]:
    """Write mono float audio, optionally RMS-normalized; scale down if it would clip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float32)
    gain_db: Optional[float] = None
    if target_db is not None:
        x, gain_db = _normalize_to_target_db(x, target_db, max_gain_db)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x * (0.95 / peak)
    sf.write(str(path), x, sample_rate)
    return gain_db


def _theta_tag(theta: float) -> str:
    return str(int(round(theta))) if float(theta).is_integer() else str(float(theta))


def select_and_resample(audio_tc: np.ndarray, sr_in: int, mic_channels: Sequence[int], sr_out: int) -> torch.Tensor:
    """`[T, C]` recording -> `[M, T]` microphone tensor at `sr_out`."""
    n_ch = audio_tc.shape[1]
    for ch in mic_channels:
        if ch < 0 or ch >= n_ch:
            raise ValueError(f"mic channel {ch} out of range for a WAV with {n_ch} channels")
    mics = torch.from_numpy(audio_tc[:, list(mic_channels)].T.copy())
    if sr_in != sr_out:
        mics = AF.resample(mics, sr_in, sr_out)
    return mics.contiguous()


def run_batched_infer(
    model: SpatialNetModel,
    mixture: torch.Tensor,
    theta_deg: Sequence[float],
    out_dir: Path,
    sample_rate: int,
    batch_size: int,
    device: str,
    target_db: Optional[float],
    max_gain_db: float,
) -> None:
    """Repeat the mixture along the batch, one azimuth per row, and write each output."""
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    mixture = mixture.to(device)
    gains_db: List[float] = []
    for start in range(0, len(theta_deg), batch_size):
        chunk = list(theta_deg[start : start + batch_size])
        mixture_b = mixture.unsqueeze(0).expand(len(chunk), -1, -1).contiguous()
        theta_t = torch.tensor(chunk, dtype=torch.float32, device=device)
        with torch.no_grad():
            enhanced = model(mixture=mixture_b, theta_deg=theta_t).enhanced.cpu().numpy()
        for i, theta in enumerate(chunk):
            gain_db = write_wav(out_dir / f"enhanced_theta{_theta_tag(theta)}.wav", enhanced[i], sample_rate, target_db, max_gain_db)
            if gain_db is not None:
                gains_db.append(gain_db)
        print(f"      {start + len(chunk)}/{len(theta_deg)} azimuths")
    if gains_db:
        print(f"      normalized to {target_db:g} dBFS (gain {min(gains_db):+.1f} .. {max(gains_db):+.1f} dB)")


def load_mics_m(geo_path: Path) -> np.ndarray:
    geo = json.loads(Path(geo_path).read_text(encoding="utf-8"))
    return np.asarray(geo["mics_m"], dtype=np.float64)


def run_doa_estimation(audio_tc: np.ndarray, sr_in: int, mic_channels: Sequence[int], mics_m: np.ndarray, wav_path: Path, out_dir: Path) -> List[Dict[str, float]]:
    """NormMUSIC on the selected channels; writes doa_estimated.json and doa_estimated.png."""
    try:
        from estimator_doa.config import AZIMUTH_GRID_DEG
        from estimator_doa.estimator import compute_spectrum
        from estimator_doa.peak_detection import find_doa_peaks, normalize_spectrum, smooth_spectrum
        from estimator_doa.visualization import plot_polar_spectrum
    except ImportError as exc:
        raise SystemExit("--visualize-doa needs extra packages:\n  pip install -r requirements-viz.txt") from exc
    if len(mics_m) != len(mic_channels):
        raise SystemExit(f"--geo has {len(mics_m)} microphones but --mic-channels lists {len(mic_channels)}")

    spectrum = compute_spectrum(audio_tc.T, fs=sr_in, mic_channels=mic_channels, mic_pos=mics_m)
    smoothed = smooth_spectrum(normalize_spectrum(spectrum))
    candidates = find_doa_peaks(smoothed)
    result = {
        "wav": str(wav_path),
        "sample_rate_in": sr_in,
        "mic_channels": list(mic_channels),
        "candidates": candidates,
        "azimuth_deg": AZIMUTH_GRID_DEG.tolist(),
        "spectrum": smoothed.tolist(),
    }
    (out_dir / "doa_estimated.json").write_text(json.dumps(result, indent=2))
    plot_polar_spectrum(smoothed, peaks=candidates, title="Spatial spectrum P(θ) and detected DOAs", save_path=out_dir / "doa_estimated.png")
    print(f"      candidates: {[(round(c['theta'], 1), round(c['score'], 3)) for c in candidates]}")
    return candidates


def main() -> None:
    args = parse_args()
    theta_deg = resolve_theta_deg(args.theta_deg, args.theta_range, args.theta_step)
    mic_channels = parse_channels(args.mic_channels)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    target_db = None if args.no_normalize else args.target_db
    t0 = time.perf_counter()

    print(f"loading checkpoint {args.checkpoint} on {args.device} ...")
    model = SpatialNetModel.from_pretrained(str(args.checkpoint))
    model.to(args.device)
    model.eval()
    n_model_ch = len(model.config.channels)
    if len(mic_channels) != n_model_ch:
        raise SystemExit(
            f"the checkpoint expects {n_model_ch} microphone channels, but --mic-channels lists "
            f"{len(mic_channels)}: {mic_channels}"
        )
    sr_model = int(model.config.sample_rate)

    print(f"loading {args.wav} ...")
    audio_tc, sr_in = sf.read(str(args.wav), always_2d=True, dtype="float32")
    print(f"      shape={audio_tc.shape}  sr={sr_in}  mic_channels={mic_channels}")
    mixture = select_and_resample(audio_tc, int(sr_in), mic_channels, sr_model)
    write_wav(out_dir / "mic0_ref.wav", mixture[0].numpy(), sr_model)

    if args.visualize_doa:
        print("estimating DOA (NormMUSIC) ...")
        run_doa_estimation(audio_tc, int(sr_in), mic_channels, load_mics_m(args.geo), args.wav, out_dir)

    print(f"enhancing {len(theta_deg)} azimuth(s): {theta_deg[0]:g} .. {theta_deg[-1]:g} deg")
    run_batched_infer(model, mixture, theta_deg, out_dir, sr_model, args.batch_size, args.device, target_db, args.max_gain_db)
    print(f"done in {time.perf_counter() - t0:.1f}s. outputs in {out_dir}")


if __name__ == "__main__":
    main()
