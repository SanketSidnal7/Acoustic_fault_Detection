import numpy as np
import pandas as pd
import librosa
from pathlib import Path

# Configuration
SAMPLE_RATE = 16000
DURATION = 10
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64

SPLITS = ["train", "validation", "test"]

OUTPUT_DIR = Path("data/processed/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_mel(audio_path):

    # Load audio at a fixed sampling rate
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=DURATION
    )

    # Ensure every recording has the same length
    target_length = SAMPLE_RATE * DURATION

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )
    else:
        audio = audio[:target_length]

    # Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    # Convert to logarithmic decibel scale
    log_mel = librosa.power_to_db(
        mel,
        ref=np.max,
        top_db=80
    )

    # Normalize values between 0 and 1
    log_mel = (log_mel + 80) / 80

    return log_mel.astype(np.float32)


for split in SPLITS:

    print(f"\nProcessing {split} dataset...")

    csv_path = Path(f"data/processed/{split}.csv")
    df = pd.read_csv(csv_path)

    features = []
    labels = []

    for index, row in df.iterrows():

        feature = extract_mel(row["file_path"])

        features.append(feature)

        # Normal = 0, Abnormal = 1
        label = 0 if row["label"] == "normal" else 1
        labels.append(label)

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(df)}")

    X = np.stack(features)
    y = np.array(labels, dtype=np.int64)

    output_path = OUTPUT_DIR / f"{split}_features.npz"

    np.savez_compressed(
        output_path,
        X=X,
        y=y
    )

    print(f"{split} completed!")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Saved:", output_path)

print("\nALL FEATURE EXTRACTION COMPLETED!")