"""PyTorch datasets and domain-generalization audio spectrogram augmentations."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SpectrogramDataset(Dataset):
    """Dataset wrapping standardized [N, F, T] log-mel spectrograms with augmentation."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        freq_mask_param: int = 8,
        time_mask_param: int = 24,
        noise_std: float = 0.05,
        gain_jitter_std: float = 0.2,
        tilt_std: float = 0.15,
    ) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.noise_std = noise_std
        self.gain_jitter_std = gain_jitter_std
        self.tilt_std = tilt_std

    def __len__(self) -> int:
        return self.X.shape[0]

    def _apply_augment(self, spec: torch.Tensor) -> torch.Tensor:
        # spec shape: [F, T]
        spec = spec.clone()
        num_freq, num_time = spec.shape

        # Random broadband offset (gain/loudness invariance)
        if self.gain_jitter_std > 0:
            spec = spec + torch.randn(1).item() * self.gain_jitter_std

        # Random linear spectral tilt (reduces dependence on machine EQ differences)
        if self.tilt_std > 0:
            slope = torch.randn(1).item() * self.tilt_std
            tilt = torch.linspace(-1.0, 1.0, num_freq, dtype=spec.dtype).unsqueeze(1)
            spec = spec + slope * tilt

        # Additive Gaussian sensor/background noise
        if self.noise_std > 0:
            spec = spec + torch.randn_like(spec) * self.noise_std

        # SpecAugment: 2 frequency masks
        if self.freq_mask_param > 0:
            for _ in range(2):
                f_len = int(torch.randint(0, self.freq_mask_param + 1, (1,)).item())
                if f_len > 0 and f_len < num_freq:
                    f0 = int(torch.randint(0, num_freq - f_len + 1, (1,)).item())
                    spec[f0 : f0 + f_len, :] = 0.0

        # SpecAugment: 2 time masks
        if self.time_mask_param > 0:
            for _ in range(2):
                t_len = int(torch.randint(0, self.time_mask_param + 1, (1,)).item())
                if t_len > 0 and t_len < num_time:
                    t0 = int(torch.randint(0, num_time - t_len + 1, (1,)).item())
                    spec[:, t0 : t0 + t_len] = 0.0

        # Circular time shift (stationarity invariance)
        shift = int(torch.randint(0, num_time, (1,)).item())
        spec = torch.roll(spec, shifts=shift, dims=1)

        return spec

    def __getitem__(self, idx: int):
        spec = self.X[idx]
        if self.augment:
            spec = self._apply_augment(spec)
        return spec.unsqueeze(0), self.y[idx]
