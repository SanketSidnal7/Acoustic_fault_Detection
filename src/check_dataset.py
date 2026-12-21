import numpy as np
import pandas as pd
from pathlib import Path

splits = ["train", "validation", "test"]

print("\n========== DATASET DIAGNOSTIC ==========\n")

for split in splits:

    csv_path = Path(f"data/processed/{split}.csv")
    npz_path = Path(
        f"data/processed/features/{split}_features.npz"
    )

    df = pd.read_csv(csv_path)
    data = np.load(npz_path)

    X = data["X"]
    y = data["y"]

    print(f"\n========== {split.upper()} ==========")

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)

    # Check CSV and feature counts
    print("CSV rows:", len(df))
    print("Feature rows:", len(X))

    assert len(df) == len(X), "CSV and feature count mismatch!"

    # Check label mapping
    expected_labels = df["label"].map({
        "normal": 0,
        "abnormal": 1
    })

    assert expected_labels.notna().all(), "Unknown CSV label!"
    assert np.array_equal(
        expected_labels.to_numpy(dtype=np.int64), y
    ), "CSV labels and NPZ labels do not match!"

    print("Label alignment: CORRECT")

    print("\nClass counts:")
    print(df["label"].value_counts())

    print("\nMachine counts:")
    print(df.groupby(["fan_id", "label"]).size())

    # Feature statistics
    print("\nFeature statistics:")
    print("Minimum:", float(X.min()))
    print("Maximum:", float(X.max()))
    print("Mean:", float(X.mean()))
    print("Standard deviation:", float(X.std()))

    print("NaN values:", int(np.isnan(X).sum()))
    print("Infinite values:", int(np.isinf(X).sum()))

    # Statistics by class
    for label, name in [(0, "NORMAL"), (1, "ABNORMAL")]:

        class_features = X[y == label]

        print(f"\n{name} features:")
        print("Count:", len(class_features))
        print("Mean:", float(class_features.mean()))
        print("Std:", float(class_features.std()))

print("\n========== DIAGNOSTIC COMPLETED ==========")