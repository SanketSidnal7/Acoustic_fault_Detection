"""Automated unit and smoke tests for the Acoustic Fault Detection pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import RAW_FAN_DIR
from src.dataset import SpectrogramDataset
from src.features import build_frame_context, build_frame_matrix, compute_channel_stats, standardize_spectrograms
from src.metrics import compute_binary_metrics
from src.models import AcousticCNN, CompactAcousticCNN, FrameAutoencoder, count_parameters


class TestPipeline(unittest.TestCase):
    def test_model_shapes_and_param_counts(self) -> None:
        legacy = AcousticCNN()
        compact = CompactAcousticCNN()
        ae = FrameAutoencoder(input_dim=640, hidden_dim=128, latent_dim=8)

        x_cnn = torch.randn(2, 1, 64, 313)
        self.assertEqual(legacy(x_cnn).shape, (2, 2))
        self.assertEqual(compact(x_cnn).shape, (2, 2))
        # Compact CNN should be dramatically smaller than legacy CNN (286,050 params)
        self.assertEqual(count_parameters(legacy), 286050)
        self.assertLess(count_parameters(compact), 30000)

        x_ae = torch.randn(16, 640)
        self.assertEqual(ae(x_ae).shape, (16, 640))

    def test_frame_context_matches_matrix(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.standard_normal((3, 128, 20)).astype(np.float32)
        mat = build_frame_matrix(X, frames=5)
        self.assertEqual(mat.shape, (3 * 16, 128 * 5))
        single = build_frame_context(X[1], frames=5)
        self.assertEqual(single.shape, (16, 640))
        np.testing.assert_allclose(mat[16:32], single, rtol=1e-6, atol=1e-6)

    def test_channel_standardization(self) -> None:
        rng = np.random.default_rng(1)
        X_train = rng.normal(loc=-20.0, scale=5.0, size=(10, 64, 50)).astype(np.float32)
        mean, std = compute_channel_stats(X_train)
        self.assertEqual(mean.shape, (1, 64, 1))
        self.assertEqual(std.shape, (1, 64, 1))
        X_norm = standardize_spectrograms(X_train, mean, std)
        self.assertAlmostEqual(float(X_norm.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(X_norm.std()), 1.0, places=4)

    def test_dataset_augmentation_preserves_shape_and_finiteness(self) -> None:
        X = np.zeros((4, 64, 100), dtype=np.float32)
        y = np.array([0, 1, 0, 1], dtype=np.int64)
        ds = SpectrogramDataset(X, y, augment=True)
        spec, label = ds[0]
        self.assertEqual(tuple(spec.shape), (1, 64, 100))
        self.assertTrue(torch.isfinite(spec).all())
        self.assertIn(int(label.item()), (0, 1))

    def test_binary_metrics_ranking_and_inversion(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1])
        perfect = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
        inverted = 1.0 - perfect
        m_perf = compute_binary_metrics(y, perfect, threshold=0.5)
        m_inv = compute_binary_metrics(y, inverted, threshold=0.5)
        self.assertAlmostEqual(m_perf["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(m_perf["pauc_10"], 1.0, places=6)
        self.assertAlmostEqual(m_perf["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(m_inv["roc_auc"], 0.0, places=6)
        self.assertAlmostEqual(m_inv["accuracy"], 0.0, places=6)

    def test_esp32_1s_dsp_and_bn_folding(self) -> None:
        from src.esp32_dsp import ESP_N_FRAMES, ESP_N_MELS, ESP_WINDOW_SAMPLES, extract_esp32_log_mel
        from src.train_esp32_1s import TinyESP32CNN, build_folded_int8_model

        audio = np.random.default_rng(7).normal(0.0, 0.05, size=ESP_WINDOW_SAMPLES).astype(np.float32)
        mel = extract_esp32_log_mel(audio)
        self.assertEqual(mel.shape, (ESP_N_MELS, ESP_N_FRAMES))
        self.assertTrue(np.isfinite(mel).all())

        model = TinyESP32CNN().eval()
        self.assertLess(count_parameters(model), 6000)
        x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            out_fp32 = model(x)
            _, folded = build_folded_int8_model(model)
            out_int8 = folded(x)
        self.assertEqual(out_fp32.shape, (1, 2))
        self.assertEqual(out_int8.shape, (1, 2))

    def test_predict_smoke_if_raw_data_present(self) -> None:
        sample = RAW_FAN_DIR / "id_00" / "normal" / "00000000.wav"
        ckpt = Path("models/mimii_ae/frame_ae_per_machine_id_00.pth")
        if sample.exists() and ckpt.exists():
            from src.predict import predict_file

            res = predict_file(sample, ckpt, arch="frame_ae")
            self.assertIn(res["prediction"], ("normal", "abnormal"))
            self.assertTrue(np.isfinite(res["score"]))


if __name__ == "__main__":
    unittest.main()
