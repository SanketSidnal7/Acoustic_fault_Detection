"""Evaluate any saved CNN checkpoint with ROC-AUC, pAUC, and per-machine metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import LEGACY_FEATURES_DIR, LEGACY_TEMPORAL_FEATURES_DIR, MODELS_DIR, PROCESSED_DIR, RESULTS_DIR
from src.metrics import compute_binary_metrics, format_metrics
from src.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze predictions of a trained CNN checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "acoustic_cnn_best.pth"))
    parser.add_argument("--arch", type=str, default="legacy_cnn", choices=("legacy_cnn", "compact_cnn"))
    parser.add_argument(
        "--features-dir",
        type=str,
        default=str(LEGACY_FEATURES_DIR),
        help="Directory containing {train,validation,test}_features.npz.",
    )
    parser.add_argument("--tag", type=str, default="legacy_baseline")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-csv", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.arch).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Checkpoint: {args.checkpoint} (epoch={checkpoint.get('epoch', '?')}, device={device})")

    features_dir = Path(args.features_dir)
    for split in ("train", "validation", "test"):
        csv_path = PROCESSED_DIR / f"{split}.csv"
        npz_path = features_dir / f"{split}_features.npz"
        if not npz_path.exists():
            continue

        df = pd.read_csv(csv_path)
        data = np.load(npz_path)
        X = torch.from_numpy(data["X"].astype(np.float32)).unsqueeze(1)
        y = data["y"].astype(np.int64)

        loader = DataLoader(TensorDataset(X), batch_size=64, shuffle=False)
        probs_list = []
        with torch.no_grad():
            for (inputs,) in loader:
                logits = model(inputs.to(device))
                probs = torch.softmax(logits, dim=1)[:, 1]
                probs_list.append(probs.cpu().numpy())

        y_score = np.concatenate(probs_list)
        y_pred = (y_score >= args.threshold).astype(np.int64)

        overall = compute_binary_metrics(y, y_score, threshold=args.threshold)
        print()
        print(format_metrics(overall, title=f"=== {args.tag} | {split.upper()} ==="))

        df["actual"] = y
        df["predicted"] = y_pred
        df["abnormal_probability"] = y_score

        for fan_id, grp in df.groupby("fan_id"):
            m = compute_binary_metrics(grp["actual"], grp["abnormal_probability"], threshold=args.threshold)
            print(
                f"    {fan_id}: AUC={m['roc_auc']:.4f} pAUC={m['pauc_10']:.4f} "
                f"Acc={m['accuracy']*100:.2f}% NormR={m['normal_recall']:.3f} "
                f"AbnR={m['abnormal_recall']:.3f} "
                f"meanP(N/A)={m['mean_score_normal']:.3f}/{m['mean_score_abnormal']:.3f}"
            )

        if args.save_csv:
            out_path = RESULTS_DIR / f"{args.tag}_{split}_prediction_analysis.csv"
            df.to_csv(out_path, index=False)
            print(f"    Saved: {out_path}")


if __name__ == "__main__":
    main()
