"""Inspect a single recording's Mel spectrogram using project config constants."""

import argparse
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from src.config import CNN_N_MELS, HOP_LENGTH, N_FFT, RAW_FAN_DIR, SAMPLE_RATE


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Mel spectrogram for a WAV file.")
    parser.add_argument(
        "--audio",
        type=str,
        default=str(RAW_FAN_DIR / "id_00" / "abnormal" / "00000000.wav"),
    )
    parser.add_argument("--save", type=str, default=None, help="Optional output PNG path.")
    args = parser.parse_args()

    audio, sr = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=CNN_N_MELS,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0)

    plt.figure(figsize=(12, 5))
    librosa.display.specshow(
        mel_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel"
    )
    plt.colorbar(format="%+2.0f dB")
    plt.title(f"Mel Spectrogram ({args.audio})")
    plt.tight_layout()
    if args.save:
        plt.savefig(args.save, dpi=200, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
