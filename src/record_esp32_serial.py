"""Save 16 kHz mono WAV recordings streamed from ESP32-S3 (02_serial_audio_capture.ino).

Requires: pip install pyserial
Example:
    python -m src.record_esp32_serial --port COM5 --out-dir data/custom_motor/normal --clips 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Record WAV clips from ESP32-S3 USB Serial.")
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g. COM5 or /dev/ttyACM0).")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--out-dir", type=str, required=True, help="Output folder (e.g. data/custom_motor/normal).")
    parser.add_argument("--clips", type=int, default=20, help="Number of clips to record.")
    parser.add_argument("--seconds", type=int, default=10, help="Duration of each WAV clip.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    try:
        import serial  # type: ignore
    except ImportError as exc:
        raise SystemExit("pyserial is required for serial capture: pip install pyserial") from exc

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bytes_per_clip = args.sample_rate * args.seconds * 2  # int16

    print(f"Opening {args.port} @ {args.baud} baud -> saving {args.clips} x {args.seconds}s WAVs to {out_dir}")
    with serial.Serial(args.port, args.baud, timeout=5) as ser:
        ser.reset_input_buffer()
        for idx in range(args.clips):
            buf = bytearray()
            while len(buf) < bytes_per_clip:
                chunk = ser.read(bytes_per_clip - len(buf))
                if not chunk:
                    raise TimeoutError("Timed out waiting for PCM data from ESP32-S3.")
                buf.extend(chunk)

            pcm = np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0
            out_path = out_dir / f"clip_{idx:04d}.wav"
            sf.write(str(out_path), pcm, args.sample_rate, subtype="PCM_16")
            print(f"  Saved {out_path} (RMS={np.sqrt(np.mean(pcm**2)):.4f})")


if __name__ == "__main__":
    main()
