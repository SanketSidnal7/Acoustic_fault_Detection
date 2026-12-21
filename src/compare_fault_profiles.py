"""Compare normal vs abnormal frequency profiles within each machine (all splits)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import COMPARISON_DIR, LEGACY_FEATURES_DIR, MACHINE_IDS, PROCESSED_DIR

COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

X_parts, df_parts = [], []
for split in ("train", "validation", "test"):
    data = np.load(LEGACY_FEATURES_DIR / f"{split}_features.npz")
    df = pd.read_csv(PROCESSED_DIR / f"{split}.csv")
    df["y"] = data["y"]
    X_parts.append(data["X"])
    df_parts.append(df)

X_all = np.concatenate(X_parts, axis=0)
df_all = pd.concat(df_parts, ignore_index=True)

profiles = {}
for machine in MACHINE_IDS:
    for label, label_name in ((0, "Normal"), (1, "Abnormal")):
        mask = (df_all["fan_id"].values == machine) & (df_all["y"].values == label)
        if not np.any(mask):
            continue
        profiles[(machine, label)] = X_all[mask].mean(axis=(0, 2))
        print(f"{machine} {label_name}: {int(mask.sum())} recordings")

plt.figure(figsize=(14, 7))
for machine in MACHINE_IDS:
    plt.plot(np.arange(64), profiles[(machine, 0)], label=f"{machine} Normal")
    plt.plot(np.arange(64), profiles[(machine, 1)], linestyle="--", label=f"{machine} Abnormal")
plt.xlabel("Mel frequency band")
plt.ylabel("Mean normalized feature value")
plt.title("Normal vs Abnormal Frequency Profiles (All Splits)")
plt.legend(ncol=2)
plt.grid(alpha=0.3)
plt.savefig(COMPARISON_DIR / "normal_vs_abnormal_profiles.png", dpi=200, bbox_inches="tight")
plt.close()

plt.figure(figsize=(14, 7))
for machine in MACHINE_IDS:
    diff = profiles[(machine, 1)] - profiles[(machine, 0)]
    plt.plot(np.arange(64), diff, marker=".", label=machine)
plt.axhline(0, linestyle="--")
plt.xlabel("Mel frequency band")
plt.ylabel("Abnormal minus normal")
plt.title("Fault-related Frequency Differences Within Each Machine (All Splits)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(COMPARISON_DIR / "within_machine_fault_differences.png", dpi=200, bbox_inches="tight")
plt.close()
