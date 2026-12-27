"""Reproducible experimental benchmarks comparing FRQI and NEQR encodings."""

from __future__ import annotations

import math
from typing import List

import numpy as np
import pandas as pd

from .frqi import encode_frqi, frqi_qubit_count, measure_frqi, reconstruct_frqi_exact
from .image_utils import compute_metrics, generate_sample_image
from .neqr import encode_neqr, measure_neqr, neqr_qubit_count, reconstruct_neqr_exact


def qubit_scaling_table(sizes: List[int] | None = None, neqr_bits: int = 8) -> pd.DataFrame:
    """Return theoretical qubit requirements for FRQI vs NEQR across image sizes."""
    if sizes is None:
        sizes = [2, 4, 8, 16, 32, 64, 128, 256]
    rows = []
    for s in sizes:
        n_pos = 2 * int(round(math.log2(s)))
        classical_bits = s * s * neqr_bits
        frqi_q = frqi_qubit_count(s)
        neqr_q = neqr_qubit_count(s, neqr_bits)
        rows.append(
            {
                "image_size": f"{s}×{s}",
                "pixels": s * s,
                "position_qubits": n_pos,
                "classical_bits": classical_bits,
                "frqi_qubits": frqi_q,
                "neqr_qubits": neqr_q,
                "compression_vs_classical_neqr": round(classical_bits / neqr_q, 2),
            }
        )
    return pd.DataFrame(rows)


def run_shot_noise_benchmark(
    sample_name: str = "Concentric rings",
    size: int = 8,
    shot_counts: List[int] | None = None,
    neqr_bits: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark FRQI and NEQR reconstruction quality across measurement shot counts."""
    if shot_counts is None:
        shot_counts = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]

    img = generate_sample_image(sample_name, size)
    frqi_state = encode_frqi(img, record_gates=True)
    neqr_state = encode_neqr(img, bit_depth=neqr_bits, record_gates=True)

    rows = []
    for i, shots in enumerate(shot_counts):
        frqi_rec, f_stats = measure_frqi(frqi_state, shots=shots, seed=seed + i)
        f_metrics = compute_metrics(img, frqi_rec)
        rows.append(
            {
                "model": "FRQI",
                "shots": shots,
                "qubits": frqi_state.n_qubits,
                "gates": frqi_state.gate_count,
                "mse": round(f_metrics["mse"], 4),
                "mae": round(f_metrics["mae"], 4),
                "psnr_db": round(f_metrics["psnr"], 2) if math.isfinite(f_metrics["psnr"]) else float("inf"),
                "ssim": round(f_metrics["ssim"], 4),
                "unobserved_pixels": int(f_stats["unobserved_pixels"]),
            }
        )

        neqr_rec, n_stats = measure_neqr(neqr_state, shots=shots, seed=seed + i)
        n_metrics = compute_metrics(img, neqr_rec)
        rows.append(
            {
                "model": "NEQR",
                "shots": shots,
                "qubits": neqr_state.n_qubits,
                "gates": neqr_state.gate_count,
                "mse": round(n_metrics["mse"], 4),
                "mae": round(n_metrics["mae"], 4),
                "psnr_db": round(n_metrics["psnr"], 2) if math.isfinite(n_metrics["psnr"]) else float("inf"),
                "ssim": round(n_metrics["ssim"], 4),
                "unobserved_pixels": int(n_stats["unobserved_pixels"]),
            }
        )
    return pd.DataFrame(rows)


def run_exact_comparison(size: int = 8, neqr_bits: int = 8) -> pd.DataFrame:
    """Compare exact (infinite-shot) FRQI and NEQR encoding across built-in samples."""
    rows = []
    for name in ["Cross", "Diagonal gradient", "Checkerboard", "Concentric rings", "Asymmetric L"]:
        img = generate_sample_image(name, size)
        fs = encode_frqi(img, record_gates=True)
        ns = encode_neqr(img, bit_depth=neqr_bits, record_gates=True)
        f_m = compute_metrics(img, reconstruct_frqi_exact(fs))
        n_m = compute_metrics(img, reconstruct_neqr_exact(ns))
        rows.append(
            {
                "sample": name,
                "size": f"{size}×{size}",
                "frqi_qubits": fs.n_qubits,
                "frqi_gates": fs.gate_count,
                "frqi_exact_mse": round(f_m["mse"], 4),
                "neqr_qubits": ns.n_qubits,
                "neqr_gates": ns.gate_count,
                "neqr_exact_mse": round(n_m["mse"], 4),
            }
        )
    return pd.DataFrame(rows)
