"""Central configuration and paths for the Acoustic Fault Detection project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_FAN_DIR = DATA_DIR / "raw" / "0_dB_fan" / "fan"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = PROCESSED_DIR / "cache"
LEGACY_FEATURES_DIR = PROCESSED_DIR / "features"
LEGACY_TEMPORAL_FEATURES_DIR = PROCESSED_DIR / "features_temporal"

MODELS_DIR = PROJECT_ROOT / "models"
EDGE_MODELS_DIR = MODELS_DIR / "edge"
RESULTS_DIR = PROJECT_ROOT / "results"
LOMO_RESULTS_DIR = RESULTS_DIR / "lomo"
AE_RESULTS_DIR = RESULTS_DIR / "mimii_ae"
COMPARISON_DIR = RESULTS_DIR / "machine_comparison"

MACHINE_IDS = ("id_00", "id_02", "id_04", "id_06")
SEED = 42

# Audio & spectral defaults
SAMPLE_RATE = 16000
DURATION = 10
TARGET_NUM_SAMPLES = SAMPLE_RATE * DURATION
N_FFT = 1024
HOP_LENGTH = 512

# CNN feature defaults
CNN_N_MELS = 64
CNN_TOP_DB = 80.0

# MIMII Autoencoder feature defaults (matching DCASE/MIMII baseline)
AE_N_MELS = 128
AE_FRAMES = 5
AE_POWER = 2.0
AE_F_MIN = 0.0
AE_F_MAX = SAMPLE_RATE / 2.0
