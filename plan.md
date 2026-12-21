# Project Plan: Edge-AI Based Acoustic Fault Detection for Industrial Machines
**Scope:** End-to-end engineering plan from current ML baseline to **ESP32 + INMP441 + OLED + Buzzer** deployment.

---

## 0. Current Repository Baseline (What Is Already Built)

| Component | Current Status | Notes for ESP32 Deployment |
|---|---|---|
| Dataset | MIMII `0_dB_fan` (`5,550` clips, `16 kHz`, `10 s`) | Good for offline benchmarking; need `1–2 s` windows + real test motor recordings for hardware demo |
| `CompactAcousticCNN` | **7,722 params**, `51.5 KB` FP32, `2.13M` MACs | Small enough for ESP32 after INT8 TFLite conversion |
| `FrameAutoencoder` | `267,928` params, **`0.8777` mean per-machine AUC** (`id_06: 0.9832`) | Great accuracy per-machine, but `~1.07 MB` FP32 (`~309 KB` INT8) is tight on classic ESP32 without PSRAM |
| Cross-machine LOMO | `0.4476` AUC (`CompactCNN`), `0.4969` (`FrameAE`) | Zero-shot across *different* physical fans fails; target hardware **must** be calibrated/trained on the actual demo motor/fan |
| Edge Export | `src/export_edge.py` (`.pt2` + Dynamic INT8 Linear) | Needs **INT8 TFLite (`.tflite` → C header `model_data.h`)** for ESP32 TensorFlow Lite Micro |
| Hardware Firmware | Not started yet | **Next major phase** (INMP441 I2S + on-device Mel + TFLite Micro + OLED + Buzzer) |

---

## Stage 1 — Hardware Budget & Feasibility Check (ESP32 Reality Check)

Before writing firmware, lock down the exact ESP32 target and memory budget:

- **Target MCU (Classic ESP32-WROOM-32 vs ESP32-S3):**
  - Classic `ESP32`: ~520 KB SRAM (~300–350 KB usable heap after Wi-Fi/RTOS), 4 MB Flash, no SIMD vector instructions.
  - `ESP32-S3` (recommended if available): 512 KB SRAM + optional 8 MB PSRAM + vector instructions (`ESP-NN` / `esp-tflite-micro` speedup).
- **Audio Window Size Adjustment (`10 s` → `1 s` or `2 s`):**
  - `10 s @ 16 kHz` = `160,000` int16 samples = **320 KB** raw audio buffer (cannot fit in ESP32 SRAM!).
  - **`1 s @ 16 kHz`** = `16,000` int16 samples = **32 KB** (or stream frame-by-frame: `1024`-sample ring buffer = **2 KB**, computing each Mel frame on the fly!).
  - Decision: Use **`1.0 s` windows** (`32` frames × `32` or `40` Mel bands, `n_fft=512` or `1024`, `hop_length=512`) so raw audio + Mel buffer + TFLite tensor arena fit comfortably inside **< 120 KB SRAM**.
- **Fallback Architecture (if TFLite Micro exceeds latency/RAM on classic ESP32):**
  - **Option A (Full On-Device ESP32 — Primary Goal):** `INMP441 → ESP32 (FFT/Mel + INT8 TFLite Micro) → OLED + Buzzer`.
  - **Option B (Hybrid Edge Split — Backup):** `INMP441 → ESP32 (I2S capture + Serial/UDP stream) → Laptop/Raspberry Pi (inference) → ESP32 (OLED + Buzzer)`.

---

## Stage 2 — Hardware Wiring & Pin Configuration

### Components
1. **ESP32 DevKit** (3.3V logic)
2. **INMP441** I2S Digital MEMS Microphone
3. **0.96" SSD1306 OLED** (I2C, 128×64)
4. **Active/Passive Buzzer** (+ NPN transistor / 220 Ω resistor if active buzzer draws >20 mA)
5. **DC Motor / Small Fan** (powered by separate external supply or USB — never power a motor directly from ESP32 3.3V pin)

### Pinout Table (ESP32-S3 Safe GPIOs)

> **Important for ESP32-S3:** Avoid `GPIO 26–32` (reserved for Flash/Octal PSRAM), `GPIO 19/20` (native USB D-/D+), and strapping pins `GPIO 0, 3, 45, 46`. The pins below are safe on ESP32-S3 DevKitC-1 / N8R8 / N16R8 boards.

| Peripheral | Pin | ESP32-S3 GPIO | Notes |
|---|---|---|---|
| **INMP441** | VDD | `3.3V` | Never connect to 5V |
| | GND | `GND` | Common ground |
| | SCK (BCLK) | `GPIO 4` | I2S bit clock |
| | WS (LRCLK) | `GPIO 5` | I2S word select |
| | SD (DOUT) | `GPIO 6` | I2S serial data in |
| | L/R | `GND` | Selects Left channel |
| **SSD1306 OLED** | VCC | `3.3V` | |
| | GND | `GND` | |
| | SDA | `GPIO 8` | I2C SDA (`Wire.begin(8, 9)`) |
| | SCL | `GPIO 9` | I2C SCL (`Wire.begin(8, 9)`) |
| **Buzzer** | `+` / Signal | `GPIO 10` | `digitalWrite` (active) or `ledcWrite` PWM (passive) |
| | `-` | `GND` | |

### Verification Sketch 1 (`firmware/01_hardware_test/`)
- Verify INMP441 prints non-zero PCM samples & RMS dB over Serial (`115200` baud).
- Verify OLED displays `"SYSTEM READY"` and buzzer beeps on boot.

---

## Stage 3 — Collect Real Target-Motor Data & Short-Window Dataset

Because MIMII fans differ acoustically from a benchtop DC motor/fan:
1. **Record Real Hardware Audio (via ESP32 I2S → Serial/SD → WAV, `16 kHz` mono):**
   - **Normal:** 2–5 minutes of healthy motor/fan operation.
   - **Abnormal:** 2–5 minutes with controlled, safe faults (e.g., light tape imbalance on blade, loose mount/screw vibration, light mechanical rub).
2. **Segment into `1.0 s` Windows** (with 50% overlap during training = 0.5 s hop):
   - Split **strictly by recording session / time block** (never mix adjacent overlapping windows between train and test — prevents data leakage).
3. **Train & Validate on Both:**
   - Benchmark architecture on `1 s`-segmented **MIMII `0_dB_fan`** (for standardized academic metrics: Accuracy, Precision, Recall, F1, ROC-AUC, pAUC@0.1, FPR, FNR, Confusion Matrix).
   - Train final deployable weights on **your actual test motor/fan** (or MIMII `id_06` if demonstrating with speaker playback).

---

## Stage 4 — ESP32-Sized Model & Exact Feature Match

**Critical Rule:** The Mel spectrogram math on Python **must match** the C++ implementation on ESP32 (same `sample_rate=16000`, `n_fft=512`, `hop_length=512`, `n_mels=32`, `fmin=50`, `fmax=8000`, `log10` scaling, and fixed `mean`/`std` normalization).

1. **Feature Extractor Parity (`src/dsp_esp32_match.py` + `firmware/mel_spectrogram.h`):**
   - Use Hann window + 512-pt real FFT + 32-band triangular Mel filterbank (precomputed C `const float` sparse weights) + `log10(energy + 1e-6)`.
   - Verify bit-level / `< 1e-4` numerical agreement between Python `numpy` output and ESP32 C++ output on the same test WAV.
2. **Compact Model Architecture (`< 15 KB` INT8):**
   - Option 1: **Tiny `CompactAcousticCNN`** (`n_mels=32, T=32`, ~4K–8K params) for supervised Normal vs. Abnormal classification.
   - Option 2: **Tiny `FrameAutoencoder`** (`3` frames × `32` mels = `96` → `32` → `8` → `32` → `96`, ~7K params) if normal-only training is preferred.

---

## Stage 5 — Full INT8 Quantization & TFLite Micro Export

1. **Convert PyTorch → TensorFlow / Keras → INT8 `.tflite` (or train small Keras CNN directly for cleanest `tf.lite.TFLiteConverter`):**
   - Use **Full Integer Quantization (`int8` weights + `int8` activations)** with a 100–200 clip representative dataset.
2. **Compare FP32 vs INT8 Performance (Required Evaluation Table):**
   - Accuracy, Precision, Recall, F1-score, Confusion Matrix, FPR, FNR, ROC-AUC.
   - Model size (`.tflite` KB), parameter count, MACs.
3. **Generate C Header (`model_data.h`):**
   - Convert `model_int8.tflite` → C byte array (`const unsigned char g_model[]`) using Python or `xxd -i`.

---

## Stage 6 — ESP32 Firmware Integration & Real-Time Deployment

Build the complete Arduino IDE / PlatformIO / ESP-IDF project (`firmware/acoustic_fault_detector/`):

1. **Libraries:** `driver/i2s.h` (ESP32 built-in), `arduinoFFT` (or `esp-dsp`), `Adafruit_SSD1306` + `Adafruit_GFX`, `TensorFlowLite_ESP32` (or `esp-tflite-micro`).
2. **Real-Time Loop:**
   - Capture `512` I2S samples per frame (`32 ms`) → compute FFT + 32 Mel bins → push into `32×32` circular spectrogram buffer.
   - Every `0.5 s` (or `1.0 s`), quantize spectrogram (`float → int8` using TFLite input scale/zero_point), run `interpreter->Invoke()`, dequantize output probability.
   - Apply **temporal smoothing / hysteresis** (e.g., 2 consecutive abnormal windows trigger alert) to avoid transient false positives.
3. **Outputs:**
   - **OLED:** Status (`NORMAL` / `FAULT!`), confidence %, and live bar/score.
   - **Buzzer:** Off when `NORMAL`; intermittent/continuous alarm when `FAULT!`.
   - **Serial Telemetry:** Log inference latency (`ms`), free heap (`KB`), and prediction score.

---

## Stage 7 — Final Hardware Benchmarking & Report

Measure and document directly from the running ESP32:
- **Flash & RAM:** Sketch flash usage (KB / %), static `.bss`/`.data` + TFLite `tensor_arena` RAM (KB).
- **Latency:** Feature extraction time (`ms`) + TFLite Invoke time (`ms`) + total cycle time (`ms`).
- **Power:** USB power meter / multimeter current (`mA` @ `5V` or `3.3V`) during idle vs. continuous inference.
- **Live Demo:** Normal operation → induce fault → OLED updates + buzzer sounds within `1–2 s`.

---

## Immediate Next Step
Start **Stage 1 & Stage 2**: confirm your exact board (`ESP32-WROOM-32` vs `ESP32-S3`) and wire up the INMP441 + OLED + Buzzer to run the hardware verification sketch before converting the model to `.tflite`.
