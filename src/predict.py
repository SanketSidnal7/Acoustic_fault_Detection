"""Standalone CLI for single-file acoustic fault detection / anomaly scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import AE_FRAMES, AE_N_MELS, CNN_N_MELS, HOP_LENGTH, N_FFT
from src.features import build_frame_context, extract_log_mel_single
from src.models import CompactAcousticCNN, FrameAutoencoder


def predict_file(audio_path: Path, checkpoint_path: Path, arch: str, threshold: float | None = None) -> dict:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if arch == "compact_cnn":
        log_mel = extract_log_mel_single(
            audio_path,
            n_mels=ckpt.get("n_mels", CNN_N_MELS),
            n_fft=ckpt.get("n_fft", N_FFT),
            hop_length=ckpt.get("hop_length", HOP_LENGTH),
            device=device,
        )
        mean = ckpt["norm_mean"].numpy()
        std = ckpt["norm_std"].numpy()
        x = ((log_mel[None, :, :] - mean) / std).astype(np.float32)
        tensor = torch.from_numpy(x).unsqueeze(1)  # [1, 1, F, T]

        model = CompactAcousticCNN(dropout=ckpt.get("dropout", 0.25))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            prob_abn = float(torch.softmax(model(tensor), dim=1)[0, 1].item())

        thr = 0.5 if threshold is None else threshold
        return {
            "file": str(audio_path),
            "arch": arch,
            "checkpoint": str(checkpoint_path),
            "score_type": "abnormal_probability",
            "score": prob_abn,
            "threshold": thr,
            "prediction": "abnormal" if prob_abn >= thr else "normal",
        }

    elif arch == "frame_ae":
        log_mel = extract_log_mel_single(
            audio_path,
            n_mels=ckpt.get("n_mels", AE_N_MELS),
            n_fft=ckpt.get("n_fft", N_FFT),
            hop_length=ckpt.get("hop_length", HOP_LENGTH),
            device=device,
        )
        frames = build_frame_context(log_mel, frames=ckpt.get("frames", AE_FRAMES))
        mean = ckpt["norm_mean"].numpy()
        std = ckpt["norm_std"].numpy()
        frames_norm = (frames - mean) / std
        tensor = torch.from_numpy(frames_norm)

        model = FrameAutoencoder(
            input_dim=ckpt["input_dim"],
            hidden_dim=ckpt["hidden_dim"],
            latent_dim=ckpt["latent_dim"],
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            recon = model(tensor)
            mse = float(torch.mean((tensor - recon) ** 2).item())

        thr = float(ckpt.get("threshold_p95", 1.0)) if threshold is None else threshold
        return {
            "file": str(audio_path),
            "arch": arch,
            "checkpoint": str(checkpoint_path),
            "score_type": "reconstruction_mse",
            "score": mse,
            "threshold": thr,
            "prediction": "abnormal" if mse >= thr else "normal",
        }

    raise ValueError(f"Unsupported arch: {arch}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a single WAV file for acoustic faults.")
    parser.add_argument("audio", type=str, help="Path to a .wav file.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--arch", type=str, default="frame_ae", choices=("compact_cnn", "frame_ae"))
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    result = predict_file(Path(args.audio), Path(args.checkpoint), args.arch, args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
