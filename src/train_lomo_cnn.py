"""4-fold Leave-One-Machine-Out (LOMO) training for CompactAcousticCNN.

Uses absolute-referenced log-mel features (ref=1.0), strictly train-only
per-band standardization, domain-generalization augmentations (SpecAugment,
spectral tilt, gain jitter, circular time shift), and reports ROC-AUC,
pAUC@0.1, macro F1, and accuracy across all 4 unseen machines.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.config import (
    CNN_N_MELS,
    HOP_LENGTH,
    LOMO_RESULTS_DIR,
    MACHINE_IDS,
    MODELS_DIR,
    N_FFT,
    SEED,
)
from src.dataset import SpectrogramDataset
from src.features import compute_channel_stats, extract_and_cache_log_mel, standardize_spectrograms
from src.metrics import compute_binary_metrics, format_metrics
from src.models import CompactAcousticCNN, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            logits = model(inputs.to(device, non_blocking=True))
            p = torch.softmax(logits, dim=1)[:, 1]
            probs.append(p.cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def train_fold(
    test_machine: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    fan_ids: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    set_seed(args.seed)

    test_mask = fan_ids == test_machine
    dev_indices = np.where(~test_mask)[0]
    test_indices = np.where(test_mask)[0]

    # Stratified split strictly inside the 3 training machines for early stopping.
    # The held-out machine is NEVER used for standardization, tuning, or stopping.
    dev_strat_key = np.array([f"{fan_ids[i]}_{y_all[i]}" for i in dev_indices])
    train_idx, val_idx = train_test_split(
        dev_indices,
        test_size=args.val_fraction,
        random_state=args.seed,
        stratify=dev_strat_key,
    )

    assert len(set(fan_ids[train_idx]) & {test_machine}) == 0
    assert len(set(fan_ids[val_idx]) & {test_machine}) == 0

    X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
    X_val_raw, y_val = X_all[val_idx], y_all[val_idx]
    X_test_raw, y_test = X_all[test_indices], y_all[test_indices]

    # Fit per-mel-band mean/std ONLY on the training split.
    mean, std = compute_channel_stats(X_train_raw)
    X_train = standardize_spectrograms(X_train_raw, mean, std)
    X_val = standardize_spectrograms(X_val_raw, mean, std)
    X_test = standardize_spectrograms(X_test_raw, mean, std)

    train_ds = SpectrogramDataset(
        X_train, y_train, augment=not args.no_augment,
        freq_mask_param=8, time_mask_param=24, noise_std=0.05,
        gain_jitter_std=0.2, tilt_std=0.15,
    )
    val_ds = SpectrogramDataset(X_val, y_val, augment=False)
    test_ds = SpectrogramDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CompactAcousticCNN(dropout=args.dropout).to(device)
    class_counts = np.bincount(y_train, minlength=2)
    class_weights = torch.tensor(len(y_train) / (2.0 * class_counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    history: List[Dict[str, float]] = []

    print(f"\n--- LOMO Fold: holdout={test_machine} | train={len(train_idx)} val={len(val_idx)} test={len(test_indices)} | params={count_parameters(model):,} ---")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        scheduler.step()
        train_loss = running_loss / len(train_ds)

        model.eval()
        val_running_loss = 0.0
        val_probs, val_labels = [], []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets_d = targets.to(device, non_blocking=True)
                logits = model(inputs)
                loss = criterion(logits, targets_d)
                val_running_loss += loss.item() * inputs.size(0)
                val_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
                val_labels.append(targets.numpy())
        val_loss = val_running_loss / len(val_ds)
        val_metrics = compute_binary_metrics(np.concatenate(val_labels), np.concatenate(val_probs), threshold=0.5)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pauc_10": val_metrics["pauc_10"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch % 5 == 0 or epoch == 1 or wait >= args.patience:
            print(
                f"  Epoch [{epoch:02d}/{args.epochs}] "
                f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_AUC={val_metrics['roc_auc']:.4f} val_Acc={val_metrics['accuracy']*100:.2f}%"
            )

        if wait >= args.patience:
            print(f"  Early stopping at epoch {epoch} (best={best_epoch}).")
            break

    model.load_state_dict(best_state)
    val_scores, val_targets = predict_probs(model, val_loader, device)
    test_scores, test_targets = predict_probs(model, test_loader, device)

    val_final = compute_binary_metrics(val_targets, val_scores, threshold=0.5)
    test_final = compute_binary_metrics(test_targets, test_scores, threshold=0.5)

    print(format_metrics(test_final, title=f"  [UNSEEN {test_machine}] CompactAcousticCNN (best epoch {best_epoch})"))

    # Save fold checkpoint + normalization stats so predict.py and export_edge.py work cleanly.
    fold_dir = MODELS_DIR / "lomo"
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = fold_dir / f"compact_cnn_holdout_{test_machine}.pth"
    torch.save(
        {
            "arch": "compact_cnn",
            "model_state_dict": best_state,
            "holdout_machine": test_machine,
            "best_epoch": best_epoch,
            "parameter_count": count_parameters(model),
            "norm_mean": torch.from_numpy(mean),
            "norm_std": torch.from_numpy(std),
            "n_mels": CNN_N_MELS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "dropout": args.dropout,
            "val_metrics": val_final,
            "test_metrics": test_final,
        },
        ckpt_path,
    )

    LOMO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(LOMO_RESULTS_DIR / f"history_holdout_{test_machine}.csv", index=False)

    return {
        "holdout_machine": test_machine,
        "best_epoch": best_epoch,
        "params": count_parameters(model),
        "val_roc_auc": val_final["roc_auc"],
        "val_accuracy": val_final["accuracy"],
        "test_roc_auc": test_final["roc_auc"],
        "test_pauc_10": test_final["pauc_10"],
        "test_accuracy": test_final["accuracy"],
        "test_macro_f1": test_final["macro_f1"],
        "test_normal_recall": test_final["normal_recall"],
        "test_abnormal_recall": test_final["abnormal_recall"],
        "test_mean_score_normal": test_final["mean_score_normal"],
        "test_mean_score_abnormal": test_final["mean_score_abnormal"],
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-fold LOMO CV for CompactAcousticCNN.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 4-fold LOMO CompactAcousticCNN on device={device} (augment={not args.no_augment})")

    X_all, y_all, fan_ids, _ = extract_and_cache_log_mel(
        n_mels=CNN_N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH, force=args.force_extract, device=device
    )

    fold_results = []
    for machine in MACHINE_IDS:
        fold_results.append(train_fold(machine, X_all, y_all, fan_ids, args, device))

    df_res = pd.DataFrame(fold_results)
    LOMO_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = LOMO_RESULTS_DIR / "lomo_summary.csv"
    df_res.to_csv(csv_out, index=False)

    summary = {
        "model": "CompactAcousticCNN",
        "params": int(df_res["params"].iloc[0]),
        "augment": not args.no_augment,
        "mean_test_roc_auc": float(df_res["test_roc_auc"].mean()),
        "std_test_roc_auc": float(df_res["test_roc_auc"].std(ddof=0)),
        "mean_test_pauc_10": float(df_res["test_pauc_10"].mean()),
        "std_test_pauc_10": float(df_res["test_pauc_10"].std(ddof=0)),
        "mean_test_accuracy": float(df_res["test_accuracy"].mean()),
        "mean_test_macro_f1": float(df_res["test_macro_f1"].mean()),
        "folds": fold_results,
    }
    json_out = LOMO_RESULTS_DIR / "lomo_summary.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ 4-FOLD LOMO SUMMARY ================")
    print(df_res[["holdout_machine", "test_roc_auc", "test_pauc_10", "test_accuracy", "test_macro_f1", "test_normal_recall", "test_abnormal_recall"]].to_string(index=False))
    print(
        f"\nMean Test ROC-AUC : {summary['mean_test_roc_auc']:.4f} +/- {summary['std_test_roc_auc']:.4f}"
        f"\nMean Test pAUC@0.1: {summary['mean_test_pauc_10']:.4f} +/- {summary['std_test_pauc_10']:.4f}"
        f"\nMean Test Accuracy: {summary['mean_test_accuracy']*100:.2f}%"
        f"\nMean Test Macro F1: {summary['mean_test_macro_f1']:.4f}"
        f"\nSaved: {csv_out}, {json_out}"
    )


if __name__ == "__main__":
    main()
