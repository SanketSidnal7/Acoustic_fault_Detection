import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project dataset location
DATA_DIR = Path("data/raw/0_dB_fan/fan")

records = []

# Read all fan IDs and audio files
for fan_dir in DATA_DIR.iterdir():

    if not fan_dir.is_dir():
        continue

    fan_id = fan_dir.name

    for class_dir in fan_dir.iterdir():

        if not class_dir.is_dir():
            continue

        label = class_dir.name

        for audio_file in class_dir.glob("*.wav"):

            records.append({
                "file_path": str(audio_file),
                "fan_id": fan_id,
                "label": label
            })

df = pd.DataFrame(records)

# Separate unseen fan ID for testing
test_df = df[df["fan_id"] == "id_06"].copy()

remaining_df = df[df["fan_id"] != "id_06"].copy()

# Split remaining recordings into training and validation
train_df, val_df = train_test_split(
    remaining_df,
    test_size=0.15,
    random_state=42,
    stratify=remaining_df["label"]
)

# Save dataset manifests
os.makedirs("data/processed", exist_ok=True)

train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/validation.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("\nDATASET SPLIT COMPLETED")

print("\nTraining:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTraining class distribution:")
print(train_df["label"].value_counts())

print("\nValidation class distribution:")
print(val_df["label"].value_counts())

print("\nTesting class distribution:")
print(test_df["label"].value_counts())

print("\nCSV files saved in data/processed/")