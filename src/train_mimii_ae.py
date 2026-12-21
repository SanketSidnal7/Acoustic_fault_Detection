"""MIMII-style unsupervised normal-only FrameAutoencoder evaluation.

Trains ONLY on normal machine recordings (no abnormal labels ever seen during
training) and scores clips by mean squared reconstruction error.

Evaluates two honest protocols across all 4 fan IDs:
  1. per_machine: Standard MIMII benchmark (train on 80% normal of id_XX,
     test on held-out 20% normal + all abnormal of id_XX).
  2. cross_machine_lomo: Strict unseen-machine transfer (train on normal clips
     of the other 3 machines, test on all normal + abnormal clips of id_XX).
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    AE_FRAMES,
    AE_N_MELS,
    AE_RESULTS_DIR,
    HOP_LENGTH,
    MACHINE_IDS,
    MODELS_DIR,
    N_FFT,
    SEED,
)
from src.features import build_frame_context, build_frame_matrix, extract_and_cache_log_mel
from src.metrics import compute_binary_metrics, format_metrics
from src.models import FrameAutoencoder, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_frame_ae(
    X_train_clips: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[FrameAutoencoder, np.ndarray, np.ndarray]:
    """Train a FrameAutoencoder purely on normal clips."""
    # Compute global scalar/vector mean & std strictly from training normal frames
    frame_mat = build_frame_matrix(X_train_clips, frames=AE_FRAMES)
    mean = frame_mat.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(frame_mat.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    frame_mat_norm = (frame_mat - mean) / std

    input_dim = frame_mat_norm.shape[1]
    model = FrameAutoencoder(input_dim=input_dim, hidden_dim=128, latent_dim=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(frame_mat_norm))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"    Epoch [{epoch:02d}/{epochs}] recon_MSE={total_loss / len(dataset):.5f}")

    return model, mean, std


def score_clips(
    model: FrameAutoencoder,
    X_clips: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute clip-level anomaly score = mean squared reconstruction error."""
    model.eval()
    scores = np.empty(len(X_clips), dtype=np.float64)
    with torch.no_grad():
        for idx in range(len(X_clips)):
            frames = build_frame_context(X_clips[idx], frames=AE_FRAMES)
            frames_norm = (frames - mean) / std
            t = torch.from_numpy(frames_norm).to(device)
            recon = model(t)
            mse = torch.mean((t - recon) ** 2).item()
            scores[idx] = mse
    return scores


def evaluate_protocol(
    protocol: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    fan_ids: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> List[Dict[str, object]]:
    results = []
    ae_model_dir = MODELS_DIR / "mimii_ae"
    ae_model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ MIMII AE PROTOCOL: {protocol.upper()} ================")
    for machine in MACHINE_IDS:
        set_seed(args.seed)

        if protocol == "per_machine":
            norm_idx = np.where((fan_ids == machine) & (y_all == 0))[0]
            abn_idx = np.where((fan_ids == machine) & (y_all == 1))[0]
            train_norm_idx, test_norm_idx = train_test_split(
                norm_idx, test_size=args.normal_test_fraction, random_state=args.seed
            )
            # Small calibration set of normal clips to pick threshold at ~95th percentile
            train_idx = train_norm_idx
            test_idx = np.concatenate([test_norm_idx, abn_idx])
        elif protocol == "cross_machine_lomo":
            train_idx = np.where((fan_ids != machine) & (y_all == 0))[0]
            test_idx = np.where(fan_ids == machine)[0]
            assert len(set(fan_ids[train_idx]) & {machine}) == 0
            assert (y_all[train_idx] == 0).all()
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        print(f"\n--- {protocol} | target={machine} | train_normal={len(train_idx)} test={len(test_idx)} (N={(y_all[test_idx]==0).sum()}, A={(y_all[test_idx]==1).sum()}) ---")
        model, mean, std = fit_frame_ae(X_all[train_idx], args.epochs, args.batch_size, args.lr, device)

        # Threshold calibrated ONLY from training normal reconstruction errors (95th percentile -> ~5% FPR)
        train_scores = score_clips(model, X_all[train_idx[: min(len(train_idx), 300)]], mean, std, device)
        threshold = float(np.percentile(train_scores, 95))

        test_scores = score_clips(model, X_all[test_idx], mean, std, device)
        metrics = compute_binary_metrics(y_all[test_idx], test_scores, threshold=threshold)
        print(format_metrics(metrics, title=f"  [{protocol} | {machine}]"))

        ckpt_path = ae_model_dir / f"frame_ae_{protocol}_{machine}.pth"
        torch.save(
            {
                "arch": "frame_ae",
                "protocol": protocol,
                "target_machine": machine,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "input_dim": model.input_dim,
                "hidden_dim": model.hidden_dim,
                "latent_dim": model.latent_dim,
                "parameter_count": count_parameters(model),
                "norm_mean": torch.from_numpy(mean),
                "norm_std": torch.from_numpy(std),
                "threshold_p95": threshold,
                "n_mels": AE_N_MELS,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "frames": AE_FRAMES,
                "test_metrics": metrics,
            },
            ckpt_path,
        )

        results.append(
            {
                "protocol": protocol,
                "machine": machine,
                "params": count_parameters(model),
                "train_normal_clips": int(len(train_idx)),
                "test_clips": int(len(test_idx)),
                "roc_auc": metrics["roc_auc"],
                "pauc_10": metrics["pauc_10"],
                "threshold_p95": threshold,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "normal_recall": metrics["normal_recall"],
                "abnormal_recall": metrics["abnormal_recall"],
                "mean_mse_normal": metrics["mean_score_normal"],
                "mean_mse_abnormal": metrics["mean_score_abnormal"],
                "checkpoint": str(ckpt_path),
            }
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MIMII-style unsupervised FrameAutoencoder.")
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=["per_machine", "cross_machine_lomo"],
        choices=("per_machine", "cross_machine_lomo"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--normal-test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running MIMII FrameAutoencoder on device={device} (n_mels={AE_N_MELS}, frames={AE_FRAMES})")

    X_all, y_all, fan_ids, _ = extract_and_cache_log_mel(
        n_mels=AE_N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH, force=args.force_extract, device=device
    )

    all_rows = []
    for proto in args.protocols:
        all_rows.extend(evaluate_protocol(proto, X_all, y_all, fan_ids, args, device))

    df = pd.DataFrame(all_rows)
    AE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = AE_RESULTS_DIR / "mimii_ae_summary.csv"
    df.to_csv(csv_out, index=False)

    summary_by_proto = {}
    print("\n================ MIMII AUTOENCODER SUMMARY ================")
    for proto, grp in df.groupby("protocol"):
        s = {
            "mean_roc_auc": float(grp["roc_auc"].mean()),
            "std_roc_auc": float(grp["roc_auc"].std(ddof=0)),
            "mean_pauc_10": float(grp["pauc_10"].mean()),
            "std_pauc_10": float(grp["pauc_10"].std(ddof=0)),
            "mean_accuracy": float(grp["accuracy"].mean()),
            "mean_macro_f1": float(grp["macro_f1"].mean()),
        }
        summary_by_proto[proto] = s
        print(
            f"{proto:20s} | AUC={s['mean_roc_auc']:.4f} +/- {s['std_roc_auc']:.4f} | "
            f"pAUC@0.1={s['mean_pauc_10']:.4f} +/- {s['std_pauc_10']:.4f} | "
            f"Acc={s['mean_accuracy']*100:.2f}% | MacroF1={s['mean_macro_f1']:.4f}"
        )

    json_out = AE_RESULTS_DIR / "mimii_ae_summary.json"
    json_out.write_text(json.dumps({"protocols": summary_by_proto, "runs": all_rows}, indent=2), encoding="utf-8")
    print(f"Saved: {csv_out}, {json_out}")


if __name__ == "__main__":
    main()
