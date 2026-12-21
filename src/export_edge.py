"""Export a compact model to PyTorch ExportedProgram (.pt2) + dynamic INT8 quantized artifacts and benchmark CPU latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import CNN_N_MELS, EDGE_MODELS_DIR, RESULTS_DIR
from src.models import AcousticCNN, CompactAcousticCNN, FrameAutoencoder, count_parameters


def estimate_conv_linear_macs(model: nn.Module, dummy_input: torch.Tensor) -> int:
    """Estimate total MACs for Conv2d and Linear layers via forward hooks."""
    total_macs = 0
    handles = []

    def conv_hook(module: nn.Conv2d, inp, out):
        nonlocal total_macs
        # out: [B, C_out, H_out, W_out]
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        c_in_per_group = module.in_channels // module.groups
        total_macs += c_out * h_out * w_out * c_in_per_group * k_h * k_w

    def linear_hook(module: nn.Linear, inp, out):
        nonlocal total_macs
        # For 2D inputs [N, F] (e.g., frame autoencoder with N context frames per clip),
        # count MACs across all frames in the clip; for higher-rank outputs, multiply all leading dims.
        num_vectors = int(np.prod(out.shape[:-1]))
        total_macs += num_vectors * module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        model(dummy_input)

    for h in handles:
        h.remove()
    return int(total_macs)


def benchmark_cpu_latency(model: nn.Module, dummy_input: torch.Tensor, warmup: int = 15, runs: int = 60, set_eval: bool = True) -> dict:
    if set_eval:
        model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy_input)
        timings_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(dummy_input)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": runs,
    }


def export_and_benchmark(checkpoint_path: Path, arch: str, runs: int = 60) -> dict:
    EDGE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if arch == "compact_cnn":
        model = CompactAcousticCNN(dropout=ckpt.get("dropout", 0.25))
        dummy = torch.randn(1, 1, ckpt.get("n_mels", CNN_N_MELS), 313)
    elif arch == "legacy_cnn":
        model = AcousticCNN()
        dummy = torch.randn(1, 1, 64, 313)
    elif arch == "frame_ae":
        model = FrameAutoencoder(
            input_dim=ckpt["input_dim"], hidden_dim=ckpt["hidden_dim"], latent_dim=ckpt["latent_dim"]
        )
        # Benchmark full 10s clip: 309 context frames x 640
        dummy = torch.randn(309, ckpt["input_dim"])
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    params = count_parameters(model, trainable_only=False)
    macs = estimate_conv_linear_macs(model, dummy)
    fp32_bench = benchmark_cpu_latency(model, dummy, runs=runs)

    # Export modern PyTorch ExportedProgram (.pt2)
    ep_fp32_path = EDGE_MODELS_DIR / f"{arch}_fp32.pt2"
    exported = torch.export.export(model, (dummy,))
    torch.export.save(exported, str(ep_fp32_path))
    loaded_ep = torch.export.load(str(ep_fp32_path))
    ep_module = loaded_ep.module()
    ep_bench = benchmark_cpu_latency(ep_module, dummy, runs=runs, set_eval=False)

    # Verify numerical agreement between eager FP32 and ExportedProgram FP32
    with torch.no_grad():
        eager_out = model(dummy)
        ep_out = ep_module(dummy)
        max_abs_diff_ep = float((eager_out - ep_out).abs().max().item())

    # Dynamic INT8 quantization (quantizes Linear layers; note CNN Conv2d stays FP32 in dynamic mode)
    q_model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    int8_state_path = EDGE_MODELS_DIR / f"{arch}_dynamic_int8_state.pth"
    torch.save(q_model.state_dict(), int8_state_path)
    int8_bench = benchmark_cpu_latency(q_model, dummy, runs=runs)
    with torch.no_grad():
        q_out = q_model(dummy)
        max_abs_diff_q = float((eager_out - q_out).abs().max().item())

    # Raw state_dict size for fair comparison
    fp32_state_path = EDGE_MODELS_DIR / f"{arch}_fp32_state.pth"
    torch.save(model.state_dict(), fp32_state_path)

    report = {
        "arch": arch,
        "source_checkpoint": str(checkpoint_path),
        "input_shape": list(dummy.shape),
        "parameters": params,
        "estimated_macs": macs,
        "estimated_mflops": round(2.0 * macs / 1e6, 3),
        "sizes_kb": {
            "fp32_state_dict_kb": round(fp32_state_path.stat().st_size / 1024.0, 2),
            "exported_program_fp32_kb": round(ep_fp32_path.stat().st_size / 1024.0, 2),
            "dynamic_int8_state_dict_kb": round(int8_state_path.stat().st_size / 1024.0, 2),
        },
        "max_abs_diff": {
            "exported_program_fp32_vs_eager": max_abs_diff_ep,
            "dynamic_int8_vs_eager": max_abs_diff_q,
        },
        "cpu_latency_ms_per_clip": {
            "eager_fp32": fp32_bench,
            "exported_program_fp32": ep_bench,
            "dynamic_int8_linear": int8_bench,
        },
        "notes": (
            "Exported via torch.export (.pt2) for PyTorch 2.x deployment. "
            "Dynamic INT8 quantizes nn.Linear layers only; nn.Conv2d layers remain FP32. "
            "Full INT8 conv quantization (static PTQ/QAT) requires calibration data."
        ),
        "artifacts": {
            "exported_program_fp32": str(ep_fp32_path),
            "dynamic_int8_state_dict": str(int8_state_path),
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark edge artifacts.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--arch", type=str, required=True, choices=("compact_cnn", "legacy_cnn", "frame_ae"))
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args()

    report = export_and_benchmark(Path(args.checkpoint), args.arch, runs=args.runs)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"edge_benchmark_{args.arch}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== EDGE EXPORT & BENCHMARK: {args.arch} ===")
    print(f"  Parameters           : {report['parameters']:,}")
    print(f"  Estimated MACs       : {report['estimated_macs']:,} ({report['estimated_mflops']:.2f} MFLOPs)")
    print(f"  FP32 state size      : {report['sizes_kb']['fp32_state_dict_kb']:.1f} KB")
    print(f"  ExportedProgram FP32 : {report['sizes_kb']['exported_program_fp32_kb']:.1f} KB | median={report['cpu_latency_ms_per_clip']['exported_program_fp32']['median_ms']:.2f} ms (p95={report['cpu_latency_ms_per_clip']['exported_program_fp32']['p95_ms']:.2f} ms)")
    print(f"  Dynamic INT8 state   : {report['sizes_kb']['dynamic_int8_state_dict_kb']:.1f} KB | median={report['cpu_latency_ms_per_clip']['dynamic_int8_linear']['median_ms']:.2f} ms (p95={report['cpu_latency_ms_per_clip']['dynamic_int8_linear']['p95_ms']:.2f} ms)")
    print(f"  Max |diff| EP / INT8 : {report['max_abs_diff']['exported_program_fp32_vs_eager']:.2e} / {report['max_abs_diff']['dynamic_int8_vs_eager']:.2e}")
    print(f"  Saved report         : {out_path}")


if __name__ == "__main__":
    main()
