"""Feature extraction, caching, and manifest loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

from src.config import (
    AE_FRAMES,
    AE_N_MELS,
    CACHE_DIR,
    CNN_N_MELS,
    HOP_LENGTH,
    N_FFT,
    PROCESSED_DIR,
    RAW_FAN_DIR,
    SAMPLE_RATE,
    TARGET_NUM_SAMPLES,
)


def load_full_manifest(rebuild: bool = False) -> pd.DataFrame:
    """Load all 5,550 fan recordings across train/validation/test manifests.

    Falls back to scanning RAW_FAN_DIR directly if manifests are missing.
    """
    manifest_paths = [
        PROCESSED_DIR / "train.csv",
        PROCESSED_DIR / "validation.csv",
        PROCESSED_DIR / "test.csv",
    ]
    if not rebuild and all(p.exists() for p in manifest_paths):
        dfs = []
        for split_name, path in zip(("train", "validation", "test"), manifest_paths):
            df = pd.read_csv(path)
            df["legacy_split"] = split_name
            dfs.append(df)
        combined = pd.concat(dfs, ignore_index=True)
    else:
        records = []
        for fan_dir in sorted(RAW_FAN_DIR.iterdir()):
            if not fan_dir.is_dir():
                continue
            for class_dir in sorted(fan_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                for wav in sorted(class_dir.glob("*.wav")):
                    records.append(
                        {
                            "file_path": str(wav),
                            "fan_id": fan_dir.name,
                            "label": class_dir.name,
                            "legacy_split": "unassigned",
                        }
                    )
        combined = pd.DataFrame(records)

    combined["y"] = (combined["label"] != "normal").astype(np.int64)
    return combined.reset_index(drop=True)


def _read_audio_tensor(file_path: str | Path, target_sr: int = SAMPLE_RATE, target_len: int = TARGET_NUM_SAMPLES) -> torch.Tensor:
    """Read a WAV file using soundfile, convert to mono, resample, and pad/trim."""
    data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    # Average channels -> mono [samples]
    mono = data.mean(axis=1)
    waveform = torch.from_numpy(mono)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform.unsqueeze(0), sr, target_sr).squeeze(0)
    if waveform.numel() < target_len:
        pad = target_len - waveform.numel()
        waveform = torch.nn.functional.pad(waveform, (0, pad))
    elif waveform.numel() > target_len:
        waveform = waveform[:target_len]
    return waveform


def build_mel_transform(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = CNN_N_MELS,
    power: float = 2.0,
) -> torchaudio.transforms.MelSpectrogram:
    """Create a deterministic Slaney/standard MelSpectrogram transform."""
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=power,
        center=True,
        pad_mode="reflect",
    )


def extract_log_mel_single(
    file_path: str | Path,
    n_mels: int = CNN_N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    target_len: int = TARGET_NUM_SAMPLES,
    device: torch.device | None = None,
    eps: float = 1e-10,
) -> np.ndarray:
    """Extract absolute-referenced log-mel spectrogram (dB, ref=1.0) for one clip.

    Unlike the legacy pipeline (`ref=np.max`), using a fixed reference (`ref=1.0`)
    preserves true relative spectral energy across recordings and machines.
    """
    dev = device or torch.device("cpu")
    mel_tf = build_mel_transform(
        sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    ).to(dev)
    wav = _read_audio_tensor(file_path, target_sr=sample_rate, target_len=target_len).to(dev)
    with torch.no_grad():
        mel = mel_tf(wav.unsqueeze(0)).squeeze(0)  # [n_mels, T]
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=eps))
    return log_mel.cpu().numpy().astype(np.float32)


def extract_and_cache_log_mel(
    n_mels: int = CNN_N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    cache_name: str | None = None,
    force: bool = False,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract and cache absolute log-mel spectrograms (dB, ref=1.0) for all clips.

    Returns:
        X: float32 array of shape [N, n_mels, T]
        y: int64 array of shape [N] (0 = normal, 1 = abnormal)
        fan_ids: array of machine ID strings [N]
        file_paths: array of file paths [N]
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    name = cache_name or f"logmel_ref1_m{n_mels}_fft{n_fft}_hop{hop_length}.npz"
    cache_path = CACHE_DIR / name

    if cache_path.exists() and not force:
        data = np.load(cache_path, allow_pickle=False)
        return (
            data["X"].astype(np.float32),
            data["y"].astype(np.int64),
            data["fan_ids"],
            data["file_paths"],
        )

    df = load_full_manifest()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_tf = build_mel_transform(
        sample_rate=SAMPLE_RATE, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    ).to(dev)

    print(f"Extracting {len(df)} log-mel spectrograms (n_mels={n_mels}, ref=1.0) on {dev}...")
    features = []
    paths = df["file_path"].tolist()
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        wavs = torch.stack([_read_audio_tensor(p) for p in batch_paths]).to(dev)
        with torch.no_grad():
            mel = mel_tf(wavs)  # [B, n_mels, T]
            log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        features.append(log_mel.cpu().numpy().astype(np.float16))
        done = min(start + batch_size, len(paths))
        if done % 1024 == 0 or done == len(paths):
            print(f"  {done}/{len(paths)}")

    X_fp16 = np.concatenate(features, axis=0)
    y = df["y"].to_numpy(dtype=np.int64)
    fan_ids = df["fan_id"].to_numpy(dtype=str)
    file_paths = df["file_path"].to_numpy(dtype=str)

    np.savez_compressed(cache_path, X=X_fp16, y=y, fan_ids=fan_ids, file_paths=file_paths)
    print(f"Saved cache: {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return X_fp16.astype(np.float32), y, fan_ids, file_paths


def build_frame_context(log_mel: np.ndarray, frames: int = AE_FRAMES) -> np.ndarray:
    """Convert a [n_mels, T] spectrogram into [T - frames + 1, n_mels * frames].

    Standard MIMII/DCASE sliding context-frame representation.
    """
    n_mels, total_frames = log_mel.shape
    if total_frames < frames:
        raise ValueError(f"Spectrogram has {total_frames} frames, fewer than frames={frames}.")
    num_vectors = total_frames - frames + 1
    out = np.empty((num_vectors, n_mels * frames), dtype=np.float32)
    for idx in range(frames):
        # slice shape: [n_mels, num_vectors] -> transpose [num_vectors, n_mels]
        out[:, idx * n_mels : (idx + 1) * n_mels] = log_mel[:, idx : idx + num_vectors].T
    return out


def build_frame_matrix(X: np.ndarray, frames: int = AE_FRAMES) -> np.ndarray:
    """Convert [N, n_mels, T] spectrograms to [N * (T - frames + 1), n_mels * frames]."""
    n, n_mels, total_frames = X.shape
    num_vectors = total_frames - frames + 1
    # Vectorized sliding window via concatenation along last feature dim
    parts = [X[:, :, idx : idx + num_vectors].transpose(0, 2, 1) for idx in range(frames)]
    stacked = np.concatenate(parts, axis=2)  # [N, num_vectors, n_mels * frames]
    return stacked.reshape(n * num_vectors, n_mels * frames).astype(np.float32)


def compute_channel_stats(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-mel-band mean and std strictly from the training split."""
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = X_train.std(axis=(0, 2), keepdims=True).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def standardize_spectrograms(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize [N, n_mels, T] using precomputed train-set per-band mean/std."""
    return ((X - mean) / std).astype(np.float32)


def ensure_default_ae_cache():
    """Convenience helper for MIMII 128-mel cache."""
    return extract_and_cache_log_mel(n_mels=AE_N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
