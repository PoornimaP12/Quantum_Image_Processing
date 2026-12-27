"""Generate sample images, quantum circuit diagrams, and benchmark plots."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.circuit_viz import render_frqi_circuit, render_neqr_circuit
from src.experiments import qubit_scaling_table, run_exact_comparison, run_shot_noise_benchmark
from src.frqi import encode_frqi, measure_frqi
from src.image_utils import generate_sample_image, save_sample_images
from src.neqr import encode_neqr, measure_neqr, reconstruct_neqr_exact
from src.quantum_ops import (
    hybrid_sobel_edges,
    neqr_color_negation,
    neqr_horizontal_flip,
    neqr_threshold,
    neqr_transpose,
)


def make_encoding_comparison_plot(out_path: Path) -> None:
    """Side-by-side visual comparison of original, FRQI (shots), and NEQR (shots)."""
    img = generate_sample_image("Concentric rings", 8)
    fs = encode_frqi(img)
    ns = encode_neqr(img, bit_depth=8)

    shots_list = [512, 4096]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.2), facecolor="#ffffff")
    fig.suptitle("FRQI vs NEQR reconstruction under finite measurement shots (8×8)", fontsize=12.5, fontweight="bold", y=0.98)

    for row_idx, shots in enumerate(shots_list):
        f_rec, _ = measure_frqi(fs, shots=shots, seed=42 + row_idx)
        n_rec, _ = measure_neqr(ns, shots=shots, seed=42 + row_idx)
        f_mse = float(np.mean((img.astype(float) - f_rec.astype(float)) ** 2))
        n_mse = float(np.mean((img.astype(float) - n_rec.astype(float)) ** 2))

        panels = [
            (img, f"Original 8×8\n(8-bit grayscale)"),
            (f_rec, f"FRQI ({shots:,} shots)\nMSE = {f_mse:.1f} | {fs.n_qubits} qubits"),
            (n_rec, f"NEQR ({shots:,} shots)\nMSE = {n_mse:.1f} | {ns.n_qubits} qubits"),
        ]
        for col_idx, (arr, title) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(title, fontsize=9.5, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def make_shot_noise_plot(df, out_path: Path) -> None:
    """Plot MSE convergence and PSNR vs measurement shots for FRQI and NEQR."""
    frqi_df = df[df["model"] == "FRQI"]
    neqr_df = df[df["model"] == "NEQR"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), facecolor="#ffffff")
    fig.suptitle("Measurement shot-noise convergence: FRQI vs NEQR (8×8 Concentric rings)", fontsize=12, fontweight="bold", y=0.99)

    ax1.plot(frqi_df["shots"], frqi_df["mse"], marker="o", linewidth=2.2, color="#681da8", label="FRQI (7 qubits)")
    ax1.plot(neqr_df["shots"], neqr_df["mse"], marker="s", linewidth=2.2, color="#0b57d0", label="NEQR (14 qubits)")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Measurement shots (log scale)", fontsize=9.5)
    ax1.set_ylabel("Mean Squared Error (MSE)", fontsize=9.5)
    ax1.set_title("Reconstruction MSE (lower is better)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.plot(frqi_df["shots"], frqi_df["ssim"], marker="o", linewidth=2.2, color="#681da8", label="FRQI (7 qubits)")
    ax2.plot(neqr_df["shots"], neqr_df["ssim"], marker="s", linewidth=2.2, color="#0b57d0", label="NEQR (14 qubits)")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("Measurement shots (log scale)", fontsize=9.5)
    ax2.set_ylabel("SSIM", fontsize=9.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Structural Similarity (higher is better)", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def make_qubit_scaling_plot(scaling_df, out_path: Path) -> None:
    """Plot exponential classical bit growth vs logarithmic qubit growth."""
    fig, ax = plt.subplots(figsize=(8.6, 4.2), facecolor="#ffffff")
    x = np.arange(len(scaling_df))
    ax.plot(x, scaling_df["classical_bits"], marker="^", linewidth=2.2, color="#c5221f", label="Classical storage (bits)")
    ax.plot(x, scaling_df["neqr_qubits"], marker="s", linewidth=2.2, color="#0b57d0", label="NEQR (2n + 8 qubits)")
    ax.plot(x, scaling_df["frqi_qubits"], marker="o", linewidth=2.2, color="#681da8", label="FRQI (2n + 1 qubits)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(scaling_df["image_size"])
    ax.set_xlabel("Square image resolution", fontsize=9.5)
    ax.set_ylabel("Required bits / qubits (log scale)", fontsize=9.5)
    ax.set_title("Quantum vs classical image storage scaling", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def make_operations_demo_plot(out_path: Path) -> None:
    """Visual summary of quantum image processing operations on an 8×8 Asymmetric L."""
    img = generate_sample_image("Asymmetric L", 8)
    ns = encode_neqr(img, bit_depth=8)
    panels = [
        (img, "Original"),
        (reconstruct_neqr_exact(neqr_color_negation(ns)), "Color negation\n(X on color)"),
        (reconstruct_neqr_exact(neqr_horizontal_flip(ns)), "Horizontal flip\n(X on X-qubits)"),
        (reconstruct_neqr_exact(neqr_transpose(ns)), "Transpose\n(SWAP Y ↔ X)"),
        (reconstruct_neqr_exact(neqr_threshold(ns, 128)), "Threshold (τ=128)\n(Oracle projection)"),
        (hybrid_sobel_edges(reconstruct_neqr_exact(ns)), "Edge magnitude\n(Hybrid Sobel)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 6.0), facecolor="#ffffff")
    fig.suptitle("Quantum image operations on 8×8 NEQR statevector", fontsize=12.5, fontweight="bold", y=0.98)
    for ax, (arr, title) in zip(axes.ravel(), panels):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    assets_dir = ROOT / "assets"
    save_sample_images(assets_dir / "sample_images")

    img_2x2 = generate_sample_image("Diagonal gradient", 2)
    frqi_fig = render_frqi_circuit(img_2x2, max_pixels=4, save_path=assets_dir / "circuits" / "frqi_circuit_2x2.png")
    plt.close(frqi_fig)

    neqr_fig = render_neqr_circuit(img_2x2, bit_depth=4, max_pixels=4, save_path=assets_dir / "circuits" / "neqr_circuit_2x2.png")
    plt.close(neqr_fig)

    scaling_df = qubit_scaling_table()
    scaling_df.to_csv(assets_dir / "results" / "qubit_scaling.csv", index=False)

    bench_df = run_shot_noise_benchmark()
    bench_df.to_csv(assets_dir / "results" / "benchmark_results.csv", index=False)

    exact_df = run_exact_comparison()
    exact_df.to_csv(assets_dir / "results" / "exact_comparison.csv", index=False)

    make_encoding_comparison_plot(assets_dir / "results" / "encoding_comparison.png")
    make_shot_noise_plot(bench_df, assets_dir / "results" / "shot_noise_convergence.png")
    make_qubit_scaling_plot(scaling_df, assets_dir / "results" / "qubit_scaling.png")
    make_operations_demo_plot(assets_dir / "results" / "quantum_operations_demo.png")

    print("Generated assets successfully.")
    print("\n=== Qubit Scaling ===")
    print(scaling_df.to_string(index=False))
    print("\n=== Shot Noise Benchmark ===")
    print(bench_df.to_string(index=False))
    print("\n=== Exact Comparison (8x8) ===")
    print(exact_df.to_string(index=False))


if __name__ == "__main__":
    main()
