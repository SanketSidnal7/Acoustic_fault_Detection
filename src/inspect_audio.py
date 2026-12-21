import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

audio_path = (
    "data/raw/0_dB_fan/fan/id_00/"
    "abnormal/00000000.wav"
)

audio, sr = librosa.load(
    audio_path,
    sr=None,
    mono=True
)

duration = len(audio) / sr

print("Sampling Rate:", sr, "Hz")
print("Audio Duration:", duration, "seconds")
print("Audio Samples:", len(audio))
print("Maximum Amplitude:", np.max(np.abs(audio)))

plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    audio,
    sr=sr
)

plt.title("Abnormal Fan Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()
