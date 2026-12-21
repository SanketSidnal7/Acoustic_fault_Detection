"""Compare mean Mel spectrograms across all four machines (train + validation + test)."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import COMPARISON_DIR, LEGACY_FEATURES_DIR, MACHINE_IDS, PROCESSED_DIR

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

datasets = []
for split in ("train", "validation", "test"):
    feature_path = LEGACY_FEATURES_DIR / f"{split}_features.npz"
    csv_path = PROCESSED_DIR / f"{split}.csv"
    data = np.load(feature_path)
    X = data["X"]
    y = data["y"]
    df = pd.read_csv(csv_path)

    if len(df) != len(X) or len(y) != len(X):
        raise ValueError(f"{split}: row counts do not match!")
    expected_y = (df["label"].values != "normal").astype(np.int64)
    if not np.array_equal(y, expected_y):
        raise ValueError(f"{split}: labels do not match CSV!")

    df["label_number"] = y
    datasets.append((X, df))

X_all = np.concatenate([x for x, _ in datasets], axis=0)
df_all = pd.concat([d for _, d in datasets], ignore_index=True)

averages = {}
print("\nMACHINE RECORDING COUNTS (ALL SPLITS: train + validation + test)")
for machine in MACHINE_IDS:
    for label, label_name in ((0, "Normal"), (1, "Abnormal")):
        mask = (df_all["fan_id"] == machine) & (df_all["label_number"] == label)
        indices = np.where(mask.values)[0]
        if len(indices) == 0:
            raise ValueError(f"No data for {machine} {label_name}")
        averages[(machine, label)] = X_all[indices].mean(axis=0)
        print(f"{machine} | {label_name:8s} | Recordings: {len(indices)}")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for col, machine in enumerate(MACHINE_IDS):
    for row, label in enumerate((0, 1)):
        ax = axes[row, col]
        im = ax.imshow(
            averages[(machine, label)],
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=1,
        )
        ax.set_title(f"{machine} - {'Normal' if label == 0 else 'Abnormal'}")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel frequency bands")

fig.colorbar(im, ax=axes.ravel().tolist(), label="Average normalized log-mel value")
fig.suptitle("Four-Machine Acoustic Feature Comparison (All 5,550 Recordings)")
plt.savefig(COMPARISON_DIR / "all_machine_spectrograms.png", dpi=200, bbox_inches="tight")
plt.close()

reference = averages[("id_00", 0)]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, machine in zip(axes, ("id_02", "id_04", "id_06")):
    difference = averages[(machine, 0)] - reference
    im = ax.imshow(
        difference,
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
        vmin=-0.3,
        vmax=0.3,
    )
    ax.set_title(f"{machine} Normal - id_00 Normal")
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel frequency bands")

fig.colorbar(im, ax=axes.ravel().tolist(), label="Feature difference")
fig.suptitle("Normal Acoustic Differences Between Machines (All Splits)")
plt.savefig(COMPARISON_DIR / "all_normal_machine_differences.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nNORMAL MACHINE FEATURE STATISTICS (ALL SPLITS)")
for machine in MACHINE_IDS:
    values = averages[(machine, 0)]
    print(f"{machine}: Mean={values.mean():.5f}, Std={values.std():.5f}")

print(f"\nSaved plots in {COMPARISON_DIR}")
