import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(
    ROOT, "data", "processed", "features"
)

OUTPUT_DIR = os.path.join(
    ROOT, "data", "processed", "features_temporal"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

for split in ["train", "validation", "test"]:

    print(f"\nProcessing {split}...")

    input_path = os.path.join(
        INPUT_DIR, f"{split}_features.npz"
    )

    output_path = os.path.join(
        OUTPUT_DIR, f"{split}_features.npz"
    )

    data = np.load(input_path)

    X = data["X"].astype(np.float32)
    y = data["y"]

    print("Original shape:", X.shape)

    # Remove the time-average of each Mel frequency band
    time_mean = np.mean(X, axis=2, keepdims=True)

    X_new = X - time_mean

    # Save separately; original features remain unchanged
    np.savez_compressed(
        output_path,
        X=X_new.astype(np.float32),
        y=y
    )

    print("New shape:", X_new.shape)
    print("Mean:", float(X_new.mean()))
    print("Std:", float(X_new.std()))
    print("Minimum:", float(X_new.min()))
    print("Maximum:", float(X_new.max()))
    print("Saved:", output_path)

print("\nTEMPORAL NORMALIZATION COMPLETED!")