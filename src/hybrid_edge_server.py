"""Hybrid Edge Backup Server (Option B in plan.md).

Listens on UDP for raw 16 kHz int16 PCM packets (or 1.024s windows) from an
ESP32-S3/Raspberry Pi sensor node, runs TinyESP32CNN locally, and replies with
'NORMAL <prob>' or 'FAULT <prob>'.
"""

from __future__ import annotations

import argparse
import socket
import time
from pathlib import Path

import numpy as np
import torch

from src.esp32_dsp import ESP_WINDOW_SAMPLES, extract_esp32_log_mel
from src.train_esp32_1s import TinyESP32CNN


def main() -> None:
    parser = argparse.ArgumentParser(description="UDP hybrid edge inference server.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--checkpoint", type=str, default="models/esp32/tiny_esp32_1s_id_06.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=True)
    model = TinyESP32CNN()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    mean = ckpt["norm_mean"].numpy()
    std = ckpt["norm_std"].numpy()

    expected_bytes = ESP_WINDOW_SAMPLES * 2
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"Hybrid Edge Server listening on UDP {args.host}:{args.port} (expects {expected_bytes} bytes/window)")

    ring = bytearray()
    while True:
        data, addr = sock.recvfrom(65535)
        ring.extend(data)
        while len(ring) >= expected_bytes:
            window_bytes = bytes(ring[:expected_bytes])
            del ring[: expected_bytes // 2]  # 50% overlap (0.512 s hop)

            t0 = time.perf_counter()
            pcm = np.frombuffer(window_bytes, dtype="<i2").astype(np.float32) / 32768.0
            mel = extract_esp32_log_mel(pcm)
            norm = ((mel[None, :, :] - mean) / std).astype(np.float32)
            with torch.no_grad():
                prob = float(torch.softmax(model(torch.from_numpy(norm).unsqueeze(1)), dim=1)[0, 1].item())
            ms = (time.perf_counter() - t0) * 1000.0
            label = "FAULT" if prob >= args.threshold else "NORMAL"
            reply = f"{label} {prob:.4f}".encode("utf-8")
            sock.sendto(reply, addr)
            print(f"[{addr[0]}:{addr[1]}] {label} prob={prob:.4f} ({ms:.2f} ms)")


if __name__ == "__main__":
    main()
