"""Generate visual evaluation graphs, ROC curves, score distributions, and edge benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.config import (
    AE_FRAMES,
    AE_N_MELS,
    AE_RESULTS_DIR,
    HOP_LENGTH,
    LOMO_RESULTS_DIR,
    MACHINE_IDS,
    MODELS_DIR,
    N_FFT,
    RESULTS_DIR,
    SEED,
)
from src.features import build_frame_context, extract_and_cache_log_mel
from src.models import FrameAutoencoder

REPORT_DIR = RESULTS_DIR / "report"


def plot_training_curves() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Legacy baseline & temporal loss
    ax = axes[0, 0]
    leg_path = RESULTS_DIR / "training_history.csv"
    tmp_path = RESULTS_DIR / "training_history_temporal.csv"
    if leg_path.exists():
        df = pd.read_csv(leg_path)
        ax.plot(df["epoch"], df["train_loss"], label="Legacy train", color="#1f77b4")
        ax.plot(df["epoch"], df["validation_loss"], "--", label="Legacy val", color="#1f77b4")
        best_e = int(df.loc[df["validation_loss"].idxmin(), "epoch"])
        ax.axvline(best_e, color="#1f77b4", alpha=0.35, linestyle=":", label=f"Legacy best (ep {best_e})")
    if tmp_path.exists():
        df = pd.read_csv(tmp_path)
        ax.plot(df["epoch"], df["train_loss"], label="Temporal train", color="#d62728", alpha=0.8)
        ax.plot(df["epoch"], df["validation_loss"], "--", label="Temporal val", color="#d62728", alpha=0.8)
    ax.set_title("Legacy CNN Loss (Same-Machine Split)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Cross-Entropy Loss")
    ax.set_ylim(0, 2.2)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 2. Legacy validation accuracy
    ax = axes[0, 1]
    if leg_path.exists():
        df = pd.read_csv(leg_path)
        ax.plot(df["epoch"], df["validation_accuracy"] * 100, label="Legacy val acc", color="#1f77b4")
    if tmp_path.exists():
        df = pd.read_csv(tmp_path)
        ax.plot(df["epoch"], df["validation_accuracy"] * 100, label="Temporal val acc", color="#d62728")
    ax.axhline(26.67, color="#1f77b4", linestyle=":", label="Legacy id_06 test acc (26.7%)")
    ax.axhline(18.17, color="#d62728", linestyle=":", label="Temporal id_06 test acc (18.2%)")
    ax.set_title("Legacy Val Acc vs Actual Unseen Test Acc (id_06)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 3. CompactAcousticCNN LOMO losses
    ax = axes[1, 0]
    for m in MACHINE_IDS:
        p = LOMO_RESULTS_DIR / f"history_holdout_{m}.csv"
        if p.exists():
            df = pd.read_csv(p)
            ax.plot(df["epoch"], df["val_loss"], label=f"val loss (holdout {m})")
    ax.set_title("CompactAcousticCNN LOMO Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (label_smoothing=0.05)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 4. CompactAcousticCNN val AUC vs unseen test AUC
    ax = axes[1, 1]
    lomo_json = LOMO_RESULTS_DIR / "lomo_summary.json"
    if lomo_json.exists():
        summary = json.loads(lomo_json.read_text(encoding="utf-8"))
        folds = summary["folds"]
        machines = [f["holdout_machine"] for f in folds]
        val_aucs = [f["val_roc_auc"] for f in folds]
        test_aucs = [f["test_roc_auc"] for f in folds]
        x = np.arange(len(machines))
        w = 0.35
        ax.bar(x - w / 2, val_aucs, width=w, label="In-domain val AUC", color="#2ca02c")
        ax.bar(x + w / 2, test_aucs, width=w, label="Unseen-machine test AUC", color="#ff7f0e")
        for i, (va, ta) in enumerate(zip(val_aucs, test_aucs)):
            ax.text(i - w / 2, va + 0.02, f"{va:.3f}", ha="center", fontsize=8)
            ax.text(i + w / 2, ta + 0.02, f"{ta:.3f}", ha="center", fontsize=8)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Random (0.50)")
        ax.set_xticks(x)
        ax.set_xticklabels(machines)
    ax.set_title("Over-Optimistic Val AUC vs True Unseen Test AUC")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Training Progress & Generalization Gap", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = REPORT_DIR / "01_training_curves.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_model_comparison() -> Path:
    ae_df = pd.read_csv(AE_RESULTS_DIR / "mimii_ae_summary.csv")
    lomo_df = pd.read_csv(LOMO_RESULTS_DIR / "lomo_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(MACHINE_IDS))
    w = 0.24

    pm_ae = ae_df[ae_df["protocol"] == "per_machine"].set_index("machine").loc[list(MACHINE_IDS)]
    xm_ae = ae_df[ae_df["protocol"] == "cross_machine_lomo"].set_index("machine").loc[list(MACHINE_IDS)]
    cnn_lomo = lomo_df.set_index("holdout_machine").loc[list(MACHINE_IDS)]

    for ax, col_ae, col_cnn, title in (
        (axes[0], "roc_auc", "test_roc_auc", "ROC-AUC by Machine"),
        (axes[1], "pauc_10", "test_pauc_10", "Standardized pAUC@0.1 by Machine"),
    ):
        b1 = ax.bar(x - w, cnn_lomo[col_cnn].values, width=w, label="CompactCNN (LOMO)", color="#d62728")
        b2 = ax.bar(x, xm_ae[col_ae].values, width=w, label="FrameAE (cross-machine)", color="#ff7f0e")
        b3 = ax.bar(x + w, pm_ae[col_ae].values, width=w, label="FrameAE (per-machine, MIMII)", color="#2ca02c")

        if col_ae == "roc_auc":
            ax.scatter([3], [0.4092], color="#1f77b4", zorder=5, s=65, marker="D", label="Legacy CNN (id_06=0.409)")
            ax.scatter([3], [0.2109], color="#9467bd", zorder=5, s=65, marker="X", label="Legacy Temporal (id_06=0.211)")
        else:
            ax.scatter([3], [0.4949], color="#1f77b4", zorder=5, s=65, marker="D", label="Legacy CNN (id_06=0.495)")
            ax.scatter([3], [0.4889], color="#9467bd", zorder=5, s=65, marker="X", label="Legacy Temporal (id_06=0.489)")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=7)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(MACHINE_IDS)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.set_ylabel(title.split(" by")[0])
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("All Models Compared: ROC-AUC & pAUC@0.1 (MIMII Fan 0 dB)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = REPORT_DIR / "02_model_comparison_auc.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_mimii_roc_and_scores() -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_all, y_all, fan_ids, _ = extract_and_cache_log_mel(
        n_mels=AE_N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH, device=device
    )

    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    cm_data = []

    for col, machine in enumerate(MACHINE_IDS):
        ckpt_path = MODELS_DIR / "mimii_ae" / f"frame_ae_per_machine_{machine}.pth"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = FrameAutoencoder(
            input_dim=ckpt["input_dim"], hidden_dim=ckpt["hidden_dim"], latent_dim=ckpt["latent_dim"]
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        norm_idx = np.where((fan_ids == machine) & (y_all == 0))[0]
        abn_idx = np.where((fan_ids == machine) & (y_all == 1))[0]
        _, test_norm_idx = train_test_split(norm_idx, test_size=0.2, random_state=SEED)
        test_idx = np.concatenate([test_norm_idx, abn_idx])

        mean = ckpt["norm_mean"].cpu().numpy()
        std = ckpt["norm_std"].cpu().numpy()
        thr = float(ckpt["threshold_p95"])

        scores = np.empty(len(test_idx), dtype=np.float64)
        with torch.no_grad():
            for i, idx in enumerate(test_idx):
                frames = build_frame_context(X_all[idx], frames=AE_FRAMES)
                t = torch.from_numpy((frames - mean) / std).to(device)
                recon = model(t)
                scores[i] = torch.mean((t - recon) ** 2).item()

        y_true = y_all[test_idx]
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = ckpt["test_metrics"]["roc_auc"]
        pauc_val = ckpt["test_metrics"]["pauc_10"]

        ax_roc = axes[0, col]
        ax_roc.plot(fpr, tpr, color="#2ca02c", lw=2, label=f"AUC={auc_val:.4f}\npAUC@0.1={pauc_val:.4f}")
        ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        ax_roc.axvspan(0, 0.1, color="orange", alpha=0.12, label="pAUC region")
        ax_roc.set_title(f"{machine} ROC Curve")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(fontsize=8, loc="lower right")
        ax_roc.grid(alpha=0.3)

        ax_hist = axes[1, col]
        norm_s = scores[y_true == 0]
        abn_s = scores[y_true == 1]
        hi = float(np.percentile(scores, 98))
        bins = np.linspace(float(scores.min()), hi, 35)
        ax_hist.hist(np.clip(norm_s, bins[0], bins[-1]), bins=bins, alpha=0.65, density=True, label="Normal", color="#1f77b4")
        ax_hist.hist(np.clip(abn_s, bins[0], bins[-1]), bins=bins, alpha=0.65, density=True, label="Abnormal", color="#d62728")
        ax_hist.axvline(thr, color="black", linestyle="--", lw=1.5, label=f"p95 thr={thr:.2f}")
        ax_hist.set_title(f"{machine} Anomaly Score (MSE)")
        ax_hist.set_xlabel("Reconstruction MSE")
        ax_hist.set_ylabel("Density")
        ax_hist.legend(fontsize=7.5)
        ax_hist.grid(alpha=0.3)

        cm_data.append(
            (
                f"FrameAE\n{machine} (AUC={auc_val:.3f})",
                np.array(
                    [
                        [ckpt["test_metrics"]["tn"], ckpt["test_metrics"]["fp"]],
                        [ckpt["test_metrics"]["fn"], ckpt["test_metrics"]["tp"]],
                    ]
                ),
            )
        )

    fig.suptitle("MIMII Unsupervised FrameAutoencoder (Per-Machine): ROC Curves & MSE Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_roc = REPORT_DIR / "03_mimii_ae_roc_and_scores.png"
    fig.savefig(out_roc, dpi=180)
    plt.close(fig)

    cm_data.append(("Legacy CNN\nUnseen id_06 (AUC=0.409)", np.array([[31, 984], [25, 336]])))
    fig2, axes2 = plt.subplots(1, 5, figsize=(18, 3.8))
    for ax, (title, cm) in zip(axes2, cm_data):
        ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > cm.max() / 2 else "black"
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred N", "Pred A"])
        ax.set_yticklabels(["True N", "True A"])
        ax.set_title(title, fontsize=10)
    fig2.suptitle("Confusion Matrices: Per-Machine FrameAutoencoder vs Legacy Unseen id_06", fontsize=13, fontweight="bold")
    fig2.tight_layout(rect=(0, 0, 1, 0.90))
    out_cm = REPORT_DIR / "04_confusion_matrices.png"
    fig2.savefig(out_cm, dpi=180)
    plt.close(fig2)
    return out_roc


def plot_edge_benchmarks() -> Path:
    names = ["legacy_cnn", "compact_cnn", "frame_ae"]
    labels = ["Legacy CNN", "Compact CNN", "FrameAE"]
    reports = [json.loads((RESULTS_DIR / f"edge_benchmark_{n}.json").read_text(encoding="utf-8")) for n in names]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    x = np.arange(len(labels))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    vals = [r["parameters"] / 1000.0 for r in reports]
    axes[0].bar(x, vals, color=colors)
    for i, v in enumerate(vals):
        axes[0].text(i, v + max(vals) * 0.03, f"{v:.1f}K", ha="center", fontsize=9)
    axes[0].set_title("Parameters (thousands)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, max(vals) * 1.2)
    axes[0].grid(axis="y", alpha=0.3)

    vals = [r["estimated_mflops"] for r in reports]
    axes[1].bar(x, vals, color=colors)
    for i, v in enumerate(vals):
        axes[1].text(i, v + max(vals) * 0.03, f"{v:.1f}", ha="center", fontsize=9)
    axes[1].set_title("Compute per 10s Clip (MFLOPs)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, max(vals) * 1.2)
    axes[1].grid(axis="y", alpha=0.3)

    fp32_kb = [r["sizes_kb"]["fp32_state_dict_kb"] for r in reports]
    int8_kb = [r["sizes_kb"]["dynamic_int8_state_dict_kb"] for r in reports]
    w = 0.35
    axes[2].bar(x - w / 2, fp32_kb, width=w, label="FP32 state", color="#4c72b0")
    axes[2].bar(x + w / 2, int8_kb, width=w, label="Dynamic INT8", color="#55a868")
    for i, (f_v, q_v) in enumerate(zip(fp32_kb, int8_kb)):
        axes[2].text(i - w / 2, f_v + 25, f"{f_v:.0f}", ha="center", fontsize=7.5)
        axes[2].text(i + w / 2, q_v + 25, f"{q_v:.0f}", ha="center", fontsize=7.5)
    axes[2].set_title("State Dict Size (KB)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0, max(fp32_kb) * 1.2)
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    ep_ms = [r["cpu_latency_ms_per_clip"]["exported_program_fp32"]["median_ms"] for r in reports]
    q_ms = [r["cpu_latency_ms_per_clip"]["dynamic_int8_linear"]["median_ms"] for r in reports]
    axes[3].bar(x - w / 2, ep_ms, width=w, label="ExportedProgram FP32", color="#4c72b0")
    axes[3].bar(x + w / 2, q_ms, width=w, label="Dynamic INT8", color="#dd8452")
    for i, (e_v, q_v) in enumerate(zip(ep_ms, q_ms)):
        axes[3].text(i - w / 2, e_v + 0.12, f"{e_v:.2f}", ha="center", fontsize=7.5)
        axes[3].text(i + w / 2, q_v + 0.12, f"{q_v:.2f}", ha="center", fontsize=7.5)
    axes[3].set_title("CPU Median Latency (ms / 10s clip)")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels)
    axes[3].set_ylim(0, max(max(ep_ms), max(q_ms)) * 1.25)
    axes[3].legend(fontsize=8)
    axes[3].grid(axis="y", alpha=0.3)

    fig.suptitle("Edge Efficiency Benchmarks (10-second Clip, Laptop CPU)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = REPORT_DIR / "05_edge_benchmarks.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_esp32_1s_benchmarks() -> Path | None:
    csv_path = RESULTS_DIR / "esp32_1s_all_machines.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    fp32 = df[df["precision_mode"] == "FP32"].set_index("machine").loc[list(MACHINE_IDS)]
    int8 = df[df["precision_mode"] == "INT8"].set_index("machine").loc[list(MACHINE_IDS)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(MACHINE_IDS))
    w = 0.35

    for ax, col, title, scale in (
        (axes[0], "roc_auc", "ROC-AUC (FP32 vs INT8)", 1.0),
        (axes[1], "accuracy", "Accuracy % (FP32 vs INT8)", 100.0),
        (axes[2], "fpr", "False Positive Rate % (FP32 vs INT8)", 100.0),
    ):
        v1 = fp32[col].values * scale
        v2 = int8[col].values * scale
        ax.bar(x - w / 2, v1, width=w, label="FP32", color="#4c72b0")
        ax.bar(x + w / 2, v2, width=w, label="INT8-Folded", color="#55a868")
        for i, (a, b) in enumerate(zip(v1, v2)):
            fmt = f"{a:.3f}" if scale == 1.0 else f"{a:.1f}%"
            fmt2 = f"{b:.3f}" if scale == 1.0 else f"{b:.1f}%"
            ax.text(i - w / 2, a + (0.02 if scale == 1.0 else 1.5), fmt, ha="center", fontsize=7.5)
            ax.text(i + w / 2, b + (0.02 if scale == 1.0 else 1.5), fmt2, ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(MACHINE_IDS)
        ax.set_title(title)
        ax.set_ylim(0, (1.12 if scale == 1.0 else max(max(v1), max(v2), 10.0) * 1.22))
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("ESP32-S3 TinyESP32CNN (4,874 params, 1.0s Window): FP32 vs INT8", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = REPORT_DIR / "06_esp32_1s_benchmarks.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_model_comparison()
    plot_mimii_roc_and_scores()
    plot_edge_benchmarks()
    plot_esp32_1s_benchmarks()
    print("Generated report graphs:")
    for p in sorted(REPORT_DIR.glob("*.png")):
        print(f"  {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
