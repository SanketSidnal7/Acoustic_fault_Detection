# Acoustic Fault Detection (MIMII Fan — 0 dB)

Acoustic fault/anomaly detection benchmark on the **MIMII Fan (0 dB SNR)** dataset (5,550 `.wav` clips across 4 machines: `id_00`, `id_02`, `id_04`, `id_06`), with:

- Shared modular feature extraction, models, metrics, and dataset code under `src/`
- Standard industrial anomaly detection metrics (**ROC-AUC**, **standardized pAUC@0.1**, macro F1, per-machine recalls)
- **4-fold Leave-One-Machine-Out (LOMO)** evaluation for supervised CNNs
- **MIMII-style unsupervised normal-only `FrameAutoencoder`** evaluated both per-machine and cross-machine
- **Real edge deployment artifacts** (`torch.export` `.pt2`, dynamic INT8 quantization, MAC/MFLOP counts, size and CPU latency benchmarks)
- Standalone CLI inference (`src.predict`) and unit tests (`tests/test_pipeline.py`)

---

## Honest Summary of Results

| Model / Experiment | Params | Labels Used in Training | In-Domain / Per-Machine ROC-AUC | Mean LOMO Unseen-Machine ROC-AUC | `id_06` ROC-AUC | `id_06` pAUC@0.1 | `id_06` Acc |
|---|---|---|---|---|---|---|---|
| Legacy `AcousticCNN` (`ref=np.max`, random train/val split) | 286,050 | Supervised (N+A) | 0.9990 *(val, same 3 machines)* | N/A *(only tested `id_06`)* | 0.4092 | 0.4949 | 26.67% |
| Legacy Temporal `AcousticCNN` | 286,050 | Supervised (N+A) | 0.9575 *(val, same 3 machines)* | N/A *(only tested `id_06`)* | 0.2109 | 0.4889 | 18.17% |
| `CompactAcousticCNN` (4-fold LOMO, `ref=1.0`, SpecAugment) | **7,722** | Supervised (N+A) | 0.9999–1.0000 *(val)* | 0.4476 ± 0.2156 *(pAUC 0.5427)* | 0.1491 | 0.4750 | 23.62% |
| MIMII `FrameAutoencoder` (`cross_machine_lomo`) | 267,928 | Unsupervised (Normal only) | — | 0.4969 ± 0.1308 *(pAUC 0.5427)* | 0.2744 | 0.5315 | 21.29% |
| **MIMII `FrameAutoencoder` (`per_machine` — standard MIMII)** | 267,928 | **Unsupervised (Normal only)** | **0.8777 ± 0.1021** *(pAUC 0.7129)* | — | **0.9832** | **0.9164** | **94.15%** |

### Key Takeaway
The legacy **98.56% validation accuracy** was misleading because the validation set came from the same 3 machines used for training (`id_00`, `id_02`, `id_04`). Every zero-shot cross-machine model trained on 3 fan IDs struggles on an unseen 4th fan ID (~0.41–0.50 mean AUC) because each physical fan has distinct stationary harmonic bands (especially `id_06` at Mel bands 5, 11, 17, 18).

Switching to the standard MIMII **unsupervised normal-only** formulation (`FrameAutoencoder` trained exclusively on normal audio of the target machine) yields strong detection without requiring a single abnormal clip during training:

| Machine | Protocol | ROC-AUC | pAUC@0.1 | Accuracy (p95 thr) | Macro F1 | Normal Recall | Abnormal Recall |
|---|---|---|---|---|---|---|---|
| `id_00` | `per_machine` | 0.7105 | 0.5297 | 50.98% | 0.5080 | 0.857 | 0.337 |
| `id_02` | `per_machine` | 0.9279 | 0.7293 | 78.86% | 0.7833 | 0.873 | 0.741 |
| `id_04` | `per_machine` | 0.8891 | 0.6763 | 72.25% | 0.7214 | 0.884 | 0.626 |
| `id_06` | `per_machine` | **0.9832** | **0.9164** | **94.15%** | **0.9346** | 0.857 | 0.989 |

Full metrics are saved in [lomo_summary.csv](results/lomo/lomo_summary.csv) and [mimii_ae_summary.csv](results/mimii_ae/mimii_ae_summary.csv).

---

## Edge Export & CPU Latency Benchmarks

Measured on CPU for a full 10-second clip (`[1, 1, 64, 313]` for CNNs; `[309, 640]` context frames for `FrameAutoencoder`), 15 warmup + 60 timed runs via `src.export_edge`:

| Architecture | Params | Est. MACs (MFLOPs) | FP32 State (KB) | ExportedProgram `.pt2` (KB) | Dynamic INT8 State (KB) | CPU Median Latency (EP FP32 / INT8) |
|---|---|---|---|---|---|---|
| Legacy `AcousticCNN` | 286,050 | 49.15M (98.31) | 1,127.1 | 1,249.9 | 360.2 | 4.53 ms / 3.95 ms |
| **`CompactAcousticCNN`** | **7,722** | **2.13M (4.26)** | **51.5** | **223.7** | 52.5 | **2.71 ms / 2.78 ms** |
| **`FrameAutoencoder`** | 267,928 | 81.64M (163.27) | 1,075.2 | 1,928.2 | **309.1** | **2.57 ms / 4.54 ms** |

*Note: PyTorch dynamic INT8 quantization quantizes `nn.Linear` layers only; `nn.Conv2d` layers remain FP32. Full INT8 conv quantization (static PTQ/QAT) requires calibration data, and `torch.ao.quantization` is deprecated in newer PyTorch in favor of `torchao`.*

---

## Dataset Specifications

- Source: `data/raw/0_dB_fan/fan/` (MIMII Fan, 0 dB SNR only)
- Total: **5,550** mono WAV files at 16 kHz, 10 s each:
  - `id_00`: 1,011 normal / 407 abnormal
  - `id_02`: 1,016 normal / 359 abnormal
  - `id_04`: 1,033 normal / 348 abnormal
  - `id_06`: 1,015 normal / 361 abnormal

## Environment

Tested with Python `3.12.10`, `torch 2.16.0+cu132`, `torchaudio 2.11.1+cu132`, NVIDIA RTX 3050 6GB Laptop GPU. See `requirements.txt`.

## Project Structure

```text
src/
  config.py                      # Central constants & paths
  features.py                    # Absolute log-mel (ref=1.0) extraction, caching, context frames
  models.py                      # AcousticCNN (legacy), CompactAcousticCNN, FrameAutoencoder
  metrics.py                     # ROC-AUC, pAUC@0.1, accuracy, F1, confusion matrix
  dataset.py                     # SpectrogramDataset + SpecAugment / tilt / gain / shift
  train_lomo_cnn.py              # 4-fold LOMO CV for CompactAcousticCNN
  train_mimii_ae.py              # Unsupervised normal-only FrameAutoencoder (per-machine & LOMO)
  analyze_predictions.py         # Checkpoint evaluation with ROC-AUC & pAUC
  export_edge.py                 # torch.export (.pt2), dynamic INT8, MACs & CPU latency
  predict.py                     # Single-file WAV CLI scorer
  compare_*.py                   # Diagnostic plots using ALL 5,550 clips
  inspect_spectrogram.py         # Config-aligned spectrogram visualizer
tests/
  test_pipeline.py               # Unit + smoke tests (stdlib unittest)
```

## Quickstart on Any Computer

```powershell
# 1. Clone the repository
git clone https://github.com/SanketSidnal7/Acoustic_fault_Detection.git
cd Acoustic_fault_Detection

# 2. Create a virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3. Run unit & smoke tests
python -m unittest discover -s tests -v

# 4. Run fault detection immediately using the included trained models
python -m src.predict path\to\fan_audio.wav --checkpoint models/mimii_ae/frame_ae_per_machine_id_06.pth --arch frame_ae
```

### Retraining from Scratch (Optional)
The raw audio dataset (`data/raw/0_dB_fan`, ~13.5 GB) and `.npz` feature caches (~850 MB) exceed GitHub's file/repo size limits and are excluded via `.gitignore`. To retrain from scratch:
1. Download the **MIMII Dataset (`0_dB_fan`)** from Zenodo (`https://zenodo.org/records/3384388`) and extract it to `data/raw/0_dB_fan/fan/`.
2. Run:
```powershell
python -m src.train_lomo_cnn --epochs 25 --patience 7
python -m src.train_mimii_ae --epochs 15 --batch-size 512
python -m src.export_edge --checkpoint models/mimii_ae/frame_ae_per_machine_id_06.pth --arch frame_ae
python -m src.generate_report
```

## Remaining Limitations

- Only `0_dB_fan` is evaluated (not `-6 dB`, `+6 dB`, or other MIMII machine classes such as pump, slider, valve).
- Zero-shot generalization across unseen physical fan IDs remains weak (~0.45–0.50 mean AUC); strong performance currently requires normal-only calibration data from the target machine.
- Benchmarks measure CPU latency on a laptop CPU, not a microcontroller or embedded SBC.
- Dynamic INT8 quantization covers `nn.Linear` only; migrating to `torchao` PT2E static quantization would enable full INT8 CNN deployment.
