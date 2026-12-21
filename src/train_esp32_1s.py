"""Train a tiny 1-second ESP32-S3 CNN, quantize (BN-folded INT8), and export C headers.

Evaluates on leak-free file-level splits (adjacent 1s windows from the same WAV
file NEVER cross between train, validation, and test).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.config import MODELS_DIR, PROJECT_ROOT, RAW_FAN_DIR, RESULTS_DIR, SEED
from src.esp32_dsp import (
    ESP_N_FRAMES,
    ESP_N_MELS,
    ESP_SAMPLE_RATE,
    export_mel_config_header,
    segment_wav_to_1s_windows,
)
from src.metrics import compute_binary_metrics, format_metrics
from src.models import count_parameters

FIRMWARE_DIR = PROJECT_ROOT / "firmware" / "acoustic_fault_detector"


class TinyESP32CNN(nn.Module):
    """Ultra-compact CNN sized for ESP32-S3 SRAM/Flash (~4.9K params, <10 KB INT8)."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(16)
        self.conv3 = nn.Conv2d(16, 24, kernel_size=3, padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(24)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(24, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.bn1(self.conv1(x))))  # [B, 8, 16, 16]
        x = self.pool(self.relu(self.bn2(self.conv2(x))))  # [B, 16, 8, 8]
        x = self.relu(self.bn3(self.conv3(x)))             # [B, 24, 8, 8]
        x = self.gap(x).flatten(1)                         # [B, 24]
        x = self.fc(self.drop(x))                          # [B, 2]
        return x


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d into Conv2d weights & bias exactly for inference."""
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy() if conv.bias is not None else np.zeros(conv.out_channels, dtype=np.float32)

    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    eps = bn.eps

    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale.reshape(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def quantize_symmetric_int8(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Symmetric per-tensor INT8 quantization."""
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def build_folded_int8_model(model: TinyESP32CNN) -> Tuple[dict, nn.Module]:
    """Create a BN-folded, INT8-weight-quantized PyTorch mirror for exact accuracy verification."""
    c1_w, c1_b = fold_conv_bn(model.conv1, model.bn1)
    c2_w, c2_b = fold_conv_bn(model.conv2, model.bn2)
    c3_w, c3_b = fold_conv_bn(model.conv3, model.bn3)
    fc_w = model.fc.weight.detach().cpu().numpy().astype(np.float32)
    fc_b = model.fc.bias.detach().cpu().numpy().astype(np.float32)

    layers_raw = [
        ("CONV1", c1_w, c1_b),
        ("CONV2", c2_w, c2_b),
        ("CONV3", c3_w, c3_b),
        ("FC", fc_w, fc_b),
    ]

    quant_bundle = {}
    for name, w, b in layers_raw:
        q_w, w_scale = quantize_symmetric_int8(w)
        quant_bundle[name] = {
            "q_w": q_w,
            "w_scale": w_scale,
            "b": b,
            "w_deq": q_w.astype(np.float32) * w_scale,
        }

    class FoldedEvalCNN(nn.Module):
        def __init__(self, qb: dict) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(1, 8, 3, padding=1)
            self.c2 = nn.Conv2d(8, 16, 3, padding=1)
            self.c3 = nn.Conv2d(16, 24, 3, padding=1)
            self.fc = nn.Linear(24, 2)
            for mod, key in ((self.c1, "CONV1"), (self.c2, "CONV2"), (self.c3, "CONV3"), (self.fc, "FC")):
                mod.weight.data.copy_(torch.from_numpy(qb[key]["w_deq"]))
                mod.bias.data.copy_(torch.from_numpy(qb[key]["b"]))
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool2d(2)
            self.gap = nn.AdaptiveAvgPool2d((1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool(self.relu(self.c1(x)))
            x = self.pool(self.relu(self.c2(x)))
            x = self.relu(self.c3(x))
            x = self.gap(x).flatten(1)
            return self.fc(x)

    return quant_bundle, FoldedEvalCNN(quant_bundle)


def export_model_weights_header(out_path: Path, quant_bundle: dict, params: int) -> None:
    """Write BN-folded INT8 weights & float biases to C header for ESP32-S3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#pragma once",
        "// Auto-generated by src/train_esp32_1s.py — BN-folded INT8 weights.",
        "#include <stdint.h>",
        "",
        f"#define TINY_CNN_PARAMS {params}",
        "",
    ]
    total_bytes = 0
    for name, info in quant_bundle.items():
        q_w = info["q_w"].reshape(-1)
        b = info["b"].reshape(-1)
        total_bytes += q_w.nbytes + b.nbytes
        lines.append(f"static const float {name}_W_SCALE = {info['w_scale']:.9f}f;")
        lines.append(f"static const int8_t {name}_W[{len(q_w)}] = {{")
        for i in range(0, len(q_w), 16):
            lines.append("  " + ", ".join(str(int(v)) for v in q_w[i : i + 16]) + ",")
        lines.append("};")
        lines.append(f"static const float {name}_B[{len(b)}] = {{")
        lines.append("  " + ", ".join(f"{float(v):.8f}f" for v in b))
        lines.append("};")
        lines.append("")

    lines.append(f"// Total model weight+bias footprint: {total_bytes} bytes ({total_bytes / 1024:.2f} KB)")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def load_machine_files(machine_dir: Path) -> Tuple[List[Path], List[int]]:
    files, labels = [], []
    for label_name, y in (("normal", 0), ("abnormal", 1)):
        for p in sorted((machine_dir / label_name).glob("*.wav")):
            files.append(p)
            labels.append(y)
    return files, labels


def extract_windows_for_files(files: List[Path], labels: List[int], hop_windows: int) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for path, y in zip(files, labels):
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != ESP_SAMPLE_RATE:
            raise ValueError(f"Expected {ESP_SAMPLE_RATE} Hz, got {sr} in {path}")
        wins = segment_wav_to_1s_windows(mono, hop_windows=hop_windows)
        if len(wins) > 0:
            xs.append(wins)
            ys.append(np.full(len(wins), y, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export 1-second TinyESP32CNN.")
    parser.add_argument("--machine", type=str, default="id_06", help="Target machine folder under data/raw/0_dB_fan/fan/")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional custom folder with normal/ and abnormal/ WAVs.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_dir = Path(args.data_dir) if args.data_dir else (RAW_FAN_DIR / args.machine)
    files, labels = load_machine_files(target_dir)
    print(f"Loaded {len(files)} WAV files from {target_dir} (normal={labels.count(0)}, abnormal={labels.count(1)})")

    # Strict file-level split (no overlapping windows across splits!)
    train_files, test_files, train_y_f, test_y_f = train_test_split(
        files, labels, test_size=0.2, random_state=args.seed, stratify=labels
    )
    train_files, val_files, train_y_f, val_y_f = train_test_split(
        train_files, train_y_f, test_size=0.15, random_state=args.seed, stratify=train_y_f
    )

    X_train_raw, y_train = extract_windows_for_files(train_files, train_y_f, hop_windows=2)
    X_val_raw, y_val = extract_windows_for_files(val_files, val_y_f, hop_windows=1)
    X_test_raw, y_test = extract_windows_for_files(test_files, test_y_f, hop_windows=1)

    mean = X_train_raw.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = np.maximum(X_train_raw.std(axis=(0, 2), keepdims=True), 1e-6).astype(np.float32)

    X_train = ((X_train_raw - mean) / std).astype(np.float32)
    X_val = ((X_val_raw - mean) / std).astype(np.float32)
    X_test = ((X_test_raw - mean) / std).astype(np.float32)

    print(f"1s windows: train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).unsqueeze(1), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).unsqueeze(1), torch.from_numpy(y_val)),
        batch_size=args.batch_size * 2,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).unsqueeze(1), torch.from_numpy(y_test)),
        batch_size=args.batch_size * 2,
        shuffle=False,
    )

    model = TinyESP32CNN().to(device)
    params = count_parameters(model)
    counts = np.bincount(y_train, minlength=2)
    weights = torch.tensor(len(y_train) / (2.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                v_loss += criterion(model(bx), by).item() * bx.size(0)
        v_loss /= len(X_val)
        if v_loss < best_loss:
            best_loss = v_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"  Epoch [{epoch:02d}/{args.epochs}] val_loss={v_loss:.4f} (best={best_loss:.4f}@{best_epoch})")

    model.load_state_dict(best_state)
    model_cpu = model.cpu().eval()

    def eval_mod(m: nn.Module) -> Tuple[np.ndarray, Dict[str, object]]:
        m.eval()
        probs = []
        with torch.no_grad():
            for bx, _ in test_loader:
                probs.append(torch.softmax(m(bx), dim=1)[:, 1].numpy())
        scores = np.concatenate(probs)
        return scores, compute_binary_metrics(y_test, scores, threshold=0.5)

    fp32_scores, fp32_metrics = eval_mod(model_cpu)
    quant_bundle, int8_eval_model = build_folded_int8_model(model_cpu)
    int8_scores, int8_metrics = eval_mod(int8_eval_model)

    print()
    print(format_metrics(fp32_metrics, title=f"=== TinyESP32CNN FP32 ({args.machine}, {params:,} params) ==="))
    print(format_metrics(int8_metrics, title=f"=== TinyESP32CNN INT8-Folded ({args.machine}) ==="))
    max_prob_diff = float(np.max(np.abs(fp32_scores - int8_scores)))
    print(f"  Max |FP32_prob - INT8_prob| = {max_prob_diff:.5f}")

    esp_model_dir = MODELS_DIR / "esp32"
    esp_model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = esp_model_dir / f"tiny_esp32_1s_{args.machine}.pth"
    torch.save(
        {
            "arch": "tiny_esp32_1s",
            "machine": args.machine,
            "params": params,
            "model_state_dict": best_state,
            "norm_mean": torch.from_numpy(mean),
            "norm_std": torch.from_numpy(std),
            "fp32_metrics": fp32_metrics,
            "int8_metrics": int8_metrics,
        },
        ckpt_path,
    )

    export_mel_config_header(FIRMWARE_DIR / "mel_config.h", mean, std)
    export_model_weights_header(FIRMWARE_DIR / "model_weights.h", quant_bundle, params)

    eval_out = RESULTS_DIR / "esp32_1s_eval.json"
    eval_out.write_text(
        json.dumps(
            {
                "machine": args.machine,
                "params": params,
                "input_shape": [1, 1, ESP_N_MELS, ESP_N_FRAMES],
                "best_epoch": best_epoch,
                "fp32_metrics": fp32_metrics,
                "int8_metrics": int8_metrics,
                "max_prob_diff_fp32_vs_int8": max_prob_diff,
                "exported_headers": [
                    str(FIRMWARE_DIR / "mel_config.h"),
                    str(FIRMWARE_DIR / "model_weights.h"),
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Exported C headers in: {FIRMWARE_DIR}")
    print(f"Saved metrics: {eval_out}")


if __name__ == "__main__":
    main()
