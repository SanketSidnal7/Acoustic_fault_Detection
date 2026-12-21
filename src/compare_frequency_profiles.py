"""Compare normal frequency profiles across all four machines (all splits)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import COMPARISON_DIR, LEGACY_FEATURES_DIR, MACHINE_IDS, PROCESSED_DIR

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

X_parts, df_parts = [], []
for split in ("train", "validation", "test"):
    data = np.load(LEGACY_FEATURES_DIR / f"{split}_features.npz")
    df = pd.read_csv(PROCESSED_DIR / f"{split}.csv")
    X = data["X"]
    y = data["y"]
    if len(X) != len(df) or not np.array_equal(y, (df["label"].values != "normal").astype(np.int64)):
        raise ValueError(f"{split} data alignment error")
    df["y"] = y
    X_parts.append(X)
    df_parts.append(df)

X_all = np.concatenate(X_parts, axis=0)
df_all = pd.concat(df_parts, ignore_index=True)

profiles = {}
for machine in MACHINE_IDS:
    mask = (df_all["fan_id"].values == machine) & (df_all["y"].values == 0)
    if not np.any(mask):
        continue
    values = X_all[mask]
    profiles[machine] = {"mean": values.mean(axis=(0, 2)), "std": values.std(axis=(0, 2))}
    print(f"{machine}: Normal recordings = {int(mask.sum())}")

plt.figure(figsize=(12, 6))
for machine, result in profiles.items():
    plt.plot(np.arange(64), result["mean"], marker=".", label=machine)
plt.xlabel("Mel frequency band")
plt.ylabel("Mean normalized feature value")
plt.title("Normal Frequency Profiles Across Machines (All Splits)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(COMPARISON_DIR / "normal_frequency_profiles.png", dpi=200, bbox_inches="tight")
plt.close()

reference = profiles["id_00"]["mean"]
differences = {m: r["mean"] - reference for m, r in profiles.items()}

plt.figure(figsize=(12, 6))
for machine in ("id_02", "id_04", "id_06"):
    plt.plot(np.arange(64), differences[machine], marker=".", label=machine)
plt.axhline(0, linestyle="--")
plt.xlabel("Mel frequency band")
plt.ylabel("Mean feature difference")
plt.title("Frequency Band Differences Relative to id_00 (All Splits)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(COMPARISON_DIR / "frequency_band_differences.png", dpi=200, bbox_inches="tight")
plt.close()

diff = differences["id_06"]
top_bands = np.argsort(np.abs(diff))[::-1][:10]
print("\nTOP 10 id_06 FREQUENCY DIFFERENCES (ALL SPLITS)")
for band in top_bands:
    print(f"Mel band {band}: difference = {diff[band]:+.5f}")
