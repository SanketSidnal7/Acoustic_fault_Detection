# Edge-AI Acoustic Fault Detection (MIMII Fan 0 dB + ESP32-S3)

Complete acoustic fault/anomaly detection system covering Python ML training, honest evaluation, edge quantization, and **ESP32-S3 + INMP441 + SSD1306 OLED + Buzzer** deployment firmware.

---

## What Was Built & Changed

### 1. Modular Python ML & DSP Pipeline (`src/`)
- **`src/config.py`** — Centralized paths, audio constants (`16 kHz`, `10 s`), and model hyperparameters.
- **`src/features.py`** — Fixed absolute-referenced (`ref=1.0`) log-mel spectrogram extraction (`64`-mel and `128`-mel), GPU-accelerated caching, strictly train-only per-band standardization, and 5-frame MIMII context stacking.
- **`src/models.py`** — Shared architectures:
  - `AcousticCNN` (`286,050` params — legacy baseline)
  - `CompactAcousticCNN` (`7,722` params — depthwise-separable + Global Average Pooling)
  - `FrameAutoencoder` (`267,928` params — MIMII unsupervised normal-only baseline)
- **`src/metrics.py`** — Industrial evaluation metrics: **ROC-AUC**, **standardized pAUC@0.1**, Accuracy, Precision, Recall, Macro F1, FPR/FNR, and Confusion Matrix.
- **`src/dataset.py`** — `SpectrogramDataset` with SpecAugment (frequency/time masking), spectral tilt, gain jitter, Gaussian noise, and circular time shift.
- **`src/train_lomo_cnn.py`** — 4-fold Leave-One-Machine-Out (LOMO) cross-validation for `CompactAcousticCNN`.
- **`src/train_mimii_ae.py`** — Unsupervised normal-only `FrameAutoencoder` (`per_machine` and `cross_machine_lomo`).
- **`src/analyze_predictions.py`** — Evaluates any saved `.pth` checkpoint with ROC-AUC, pAUC@0.1, and per-machine breakdowns.
- **`src/export_edge.py`** — `torch.export` (`.pt2`), dynamic INT8 quantization, MAC/MFLOP estimation, and CPU latency benchmarking.
- **`src/predict.py`** — Standalone single-file `.wav` CLI scorer.
- **`src/generate_report.py`** — Generates all 6 evaluation & benchmark PNGs in `results/report/`.
- **`src/compare_*.py` & `src/inspect_spectrogram.py`** — Fixed diagnostic plots to include all `5,550` clips (`train + validation + test`) and aligned FFT constants.

### 2. ESP32-S3 `1.0 s` INT8 Pipeline & Firmware (`firmware/`)
- **`src/esp32_dsp.py`** — Exact C++-matched `1.024 s` (`16,384` samples @ `16 kHz`) Log-Mel extractor (`n_fft=512`, `hop=512`, `32` Mel bands, `50–8000 Hz`, Hann window) + sparse C header exporter (`mel_config.h`).
- **`src/train_esp32_1s.py`** — Trains `TinyESP32CNN` (**4,874 params**) on leak-free file-level `1.0 s` splits, folds BatchNorm into Conv2d, quantizes weights to `int8_t`, verifies FP32 vs INT8 accuracy, and exports `model_weights.h`.
- **`firmware/acoustic_fault_detector/`** — Self-contained ESP32-S3 Arduino firmware (no external TFLite library required):
  - `acoustic_fault_detector.ino` — INMP441 I2S DMA (`GPIO 4/5/6`) → `arduinoFFT` → `32×32` Mel ring buffer → inference every `0.5 s` → 2-window hysteresis → SSD1306 OLED (`GPIO 8/9`) + Buzzer (`GPIO 10`).
  - `tiny_cnn_inference.h` — Fused `Conv2d + ReLU + MaxPool2d` + `GlobalAvgPool` + `Linear` INT8 C++ engine (`~12 KB` static RAM).
  - `mel_config.h` & `model_weights.h` — Auto-generated DSP constants and INT8 weights (`~5 KB` binary footprint).
- **`firmware/01_hardware_test/01_hardware_test.ino`** — Standalone ESP32-S3 hardware check (INMP441 RMS/dBFS + OLED + Buzzer).
- **`firmware/02_serial_audio_capture/02_serial_audio_capture.ino` + `src/record_esp32_serial.py`** — Streams `16 kHz` PCM over USB Serial (`921600` baud) to record real motor/fan `.wav` datasets.
- **`src/hybrid_edge_server.py`** — Optional UDP streaming inference server for ESP32-S3 → Laptop/Raspberry Pi hybrid deployment.

### 3. Tests, Roadmap & CI
- **`tests/test_pipeline.py`** — 7 automated unit & smoke tests (all passing).
- **`.github/workflows/ci.yml`** — GitHub Actions CI running `unittest` on every push/PR.
- **`plan.md`** — Full 7-stage engineering plan from baseline to ESP32-S3 deployment.
- **`.gitignore` & `requirements.txt`** — Excludes `acoustic_env/`, `data/raw/` (`13.55 GB`), and `.npz` caches (`>100 MB`), while keeping all code, results, graphs, and trained models (`~17 MB`) ready to run.

---

## Verified Benchmark Results (MIMII Fan — 0 dB)

### A. 10-Second Offline Models (`id_00`, `id_02`, `id_04`, `id_06`)

| Model / Experiment | Params | Labels Used | Per-Machine / Val AUC | Unseen-Machine (LOMO) AUC | `id_06` AUC | `id_06` pAUC@0.1 | `id_06` Acc |
|---|---|---|---|---|---|---|---|
| Legacy `AcousticCNN` | 286,050 | Supervised | 0.9990 *(val)* | N/A | 0.4092 | 0.4949 | 26.67% |
| Legacy Temporal `AcousticCNN` | 286,050 | Supervised | 0.9575 *(val)* | N/A | 0.2109 | 0.4889 | 18.17% |
| `CompactAcousticCNN` (LOMO) | **7,722** | Supervised | 0.9999–1.0000 *(val)* | 0.4476 ± 0.2156 | 0.1491 | 0.4750 | 23.62% |
| `FrameAutoencoder` (LOMO) | 267,928 | Normal only | — | 0.4969 ± 0.1308 | 0.2744 | 0.5315 | 21.29% |
| **`FrameAutoencoder` (`per_machine`)** | 267,928 | **Normal only** | **0.8777 ± 0.1021** | — | **0.9832** | **0.9164** | **94.15%** |

### B. ESP32-S3 `TinyESP32CNN` (`1.0 s` Window, 4,874 Params, Strict File-Level Split)

| Machine | FP32 ROC-AUC | INT8 ROC-AUC | FP32 Acc | INT8 Acc | INT8 FPR | INT8 FNR |
|---|---|---|---|---|---|---|
| `id_00` | 0.9509 | **0.9512** | 88.30% | 87.72% | 12.27% | 12.33% |
| `id_02` | 0.9978 | **0.9978** | 97.86% | **97.94%** | 1.97% | 2.31% |
| `id_04` | 0.9976 | **0.9976** | 97.95% | **98.07%** | 1.61% | 2.86% |
| `id_06` | 1.0000 | **1.0000** | 99.92% | **99.92%** | **0.00%** | **0.31%** |

### C. Edge Compute & Latency Benchmarks (10 s Clip, Laptop CPU)

| Architecture | Params | Est. MACs (MFLOPs) | FP32 State | `.pt2` FP32 | Dynamic INT8 State | Median CPU Latency |
|---|---|---|---|---|---|---|
| Legacy `AcousticCNN` | 286,050 | 49.15M (98.31) | 1,127.1 KB | 1,249.9 KB | 360.2 KB | 4.53 ms |
| **`CompactAcousticCNN`** | **7,722** | **2.13M (4.26)** | **51.5 KB** | **223.7 KB** | 52.5 KB | **2.71 ms** |
| **`FrameAutoencoder`** | 267,928 | 81.64M (163.27) | 1,075.2 KB | 1,928.2 KB | **309.1 KB** | **2.57 ms** |

### D. Visual Graphs (`results/report/`)
- `01_training_curves.png` — Training/validation loss & generalization gap
- `02_model_comparison_auc.png` — ROC-AUC & pAUC@0.1 across all models
- `03_mimii_ae_roc_and_scores.png` — Per-machine ROC curves & MSE distributions
- `04_confusion_matrices.png` — Confusion matrices (`FrameAutoencoder` vs Legacy `id_06`)
- `05_edge_benchmarks.png` — Parameters, MFLOPs, sizes, and CPU latency
- `06_esp32_1s_benchmarks.png` — `TinyESP32CNN` FP32 vs INT8 across all 4 machines

---

## Quickstart on Any Computer

```powershell
git clone https://github.com/SanketSidnal7/Acoustic_fault_Detection.git
cd Acoustic_fault_Detection

python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run all 7 unit & smoke tests
python -m unittest discover -s tests -v

# Score any .wav file immediately using included checkpoints
python -m src.predict path\to\audio.wav --checkpoint models/mimii_ae/frame_ae_per_machine_id_06.pth --arch frame_ae

# Regenerate report graphs
python -m src.generate_report
```

## Flashing to ESP32-S3
1. Open `firmware/01_hardware_test/01_hardware_test.ino` in Arduino IDE (`ESP32S3 Dev Module`, `USB CDC On Boot: Enabled`) to verify INMP441 (`GPIO 4/5/6`), OLED (`GPIO 8/9`), and Buzzer (`GPIO 10`).
2. Install **arduinoFFT** (v2.x), **Adafruit SSD1306**, and **Adafruit GFX Library**, then flash `firmware/acoustic_fault_detector/acoustic_fault_detector.ino`.
3. To retrain for a physical DC motor/fan, record WAVs via `firmware/02_serial_audio_capture/02_serial_audio_capture.ino` + `python -m src.record_esp32_serial`, then run:
   ```powershell
   python -m src.train_esp32_1s --data-dir data/custom_motor --machine my_motor
   ```
   and re-flash `acoustic_fault_detector.ino`.
