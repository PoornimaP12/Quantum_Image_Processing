"""Publication-quality quantum circuit diagram renderer using Matplotlib.

Renders FRQI and NEQR circuits directly from the exact image encoding
without requiring external LaTeX (``pylatexenc``) or Graphviz installations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np

from .frqi import pixels_to_angles


COLORS = {
    "bg": "#ffffff",
    "wire": "#3c4858",
    "h_fill": "#dce9fb",
    "h_edge": "#0b57d0",
    "ry_fill": "#efe3fb",
    "ry_edge": "#681da8",
    "x_fill": "#e6f4ea",
    "x_edge": "#137333",
    "meas_fill": "#fef3dc",
    "meas_edge": "#b06000",
    "ctrl_filled": "#1b2430",
    "ctrl_open": "#ffffff",
    "text": "#1b2430",
    "muted": "#5f6368",
    "barrier": "#b8c2d1",
}


def _draw_gate_box(ax, x: float, y: float, label: str, fill: str, edge: str, w: float = 0.72, h: float = 0.52, fontsize: float = 8.5):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=COLORS["text"], zorder=5)


def _draw_control_dot(ax, x: float, y: float, bit: str):
    fc = COLORS["ctrl_filled"] if bit == "1" else COLORS["ctrl_open"]
    dot = Circle((x, y), radius=0.085, facecolor=fc, edgecolor=COLORS["ctrl_filled"], linewidth=1.3, zorder=5)
    ax.add_patch(dot)


def _draw_target_xor(ax, x: float, y: float):
    ring = Circle((x, y), radius=0.17, facecolor="#ffffff", edgecolor=COLORS["x_edge"], linewidth=1.5, zorder=5)
    ax.add_patch(ring)
    ax.plot([x - 0.17, x + 0.17], [y, y], color=COLORS["x_edge"], linewidth=1.4, zorder=6)
    ax.plot([x, x], [y - 0.17, y + 0.17], color=COLORS["x_edge"], linewidth=1.4, zorder=6)


def _draw_measure(ax, x: float, y: float):
    rect = Rectangle((x - 0.28, y - 0.24), 0.56, 0.48, facecolor=COLORS["meas_fill"], edgecolor=COLORS["meas_edge"], linewidth=1.2, zorder=4)
    ax.add_patch(rect)
    th = np.linspace(0.15 * np.pi, 0.85 * np.pi, 30)
    ax.plot(x + 0.16 * np.cos(th), y - 0.12 + 0.18 * np.sin(th), color=COLORS["meas_edge"], linewidth=1.1, zorder=5)
    ax.annotate("", xy=(x + 0.15, y + 0.13), xytext=(x, y - 0.12), arrowprops=dict(arrowstyle="->", color=COLORS["meas_edge"], lw=1.2), zorder=5)


def render_frqi_circuit(
    image: np.ndarray,
    max_pixels: int = 8,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Render an FRQI circuit diagram for a square grayscale image.

    For images with more than ``max_pixels`` pixels, renders the first
    ``max_pixels`` non-zero controlled rotation blocks and notes truncation.
    """
    size = image.shape[0]
    n_axis = int(round(math.log2(size)))
    n_pos = 2 * n_axis
    n_qubits = n_pos + 1

    labels: List[str] = []
    for i in range(n_axis):
        labels.append(f"$y_{{{n_axis - 1 - i}}}$ |0⟩")
    for i in range(n_axis):
        labels.append(f"$x_{{{n_axis - 1 - i}}}$ |0⟩")
    labels.append("c |0⟩")

    angles = pixels_to_angles(image).ravel()
    entries = [(idx, float(th)) for idx, th in enumerate(angles) if th > 0]
    truncated = len(entries) > max_pixels
    shown = entries[:max_pixels]

    n_cols = 3 + len(shown) + (1 if truncated else 0) + 1
    fig_w = max(8.5, 1.35 * n_cols + 1.8)
    fig_h = max(3.6, 0.82 * n_qubits + 1.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    # Wire vertical positions (top qubit = y_msb, bottom = color qubit).
    ys = [n_qubits - 1 - q for q in range(n_qubits)]
    x_start, x_end = 0.2, n_cols + 0.6

    for q, y in enumerate(ys):
        ax.plot([x_start, x_end], [y, y], color=COLORS["wire"], linewidth=1.2, zorder=1)
        ax.text(x_start - 0.12, y, labels[q], ha="right", va="center", fontsize=9.5, color=COLORS["text"])

    # Column 1: Hadamard layer on position qubits.
    col = 1.0
    for q in range(n_pos):
        _draw_gate_box(ax, col, ys[q], "H", COLORS["h_fill"], COLORS["h_edge"], w=0.58, h=0.52)

    # Barrier after superposition.
    bx = col + 0.65
    ax.plot([bx, bx], [ys[-1] - 0.42, ys[0] + 0.42], linestyle="--", color=COLORS["barrier"], linewidth=1.2, zorder=2)

    # Controlled Ry blocks.
    col = 2.35
    color_y = ys[n_pos]
    for idx, theta in shown:
        pattern = format(idx, f"0{n_pos}b")
        ax.plot([col, col], [ys[0], color_y], color=COLORS["ctrl_filled"], linewidth=1.2, zorder=3)
        for q, bit in enumerate(pattern):
            _draw_control_dot(ax, col, ys[q], bit)
        _draw_gate_box(
            ax,
            col,
            color_y,
            f"Ry\n{2 * theta:.2f}",
            COLORS["ry_fill"],
            COLORS["ry_edge"],
            w=0.88,
            h=0.56,
            fontsize=7.3,
        )
        ax.text(col, ys[0] + 0.46, f"|{pattern}⟩", ha="center", va="bottom", fontsize=7.2, color=COLORS["muted"])
        col += 1.25

    if truncated:
        ax.text(col, (ys[0] + ys[-1]) / 2, f"⋯\n(+{len(entries) - max_pixels}\npixels)", ha="center", va="center", fontsize=9, color=COLORS["muted"])
        col += 1.1

    # Measurement layer.
    bx2 = col - 0.45
    ax.plot([bx2, bx2], [ys[-1] - 0.42, ys[0] + 0.42], linestyle="--", color=COLORS["barrier"], linewidth=1.2, zorder=2)
    meas_x = col + 0.2
    for q in range(n_qubits):
        _draw_measure(ax, meas_x, ys[q])

    ax.set_xlim(x_start - 1.35, meas_x + 0.7)
    ax.set_ylim(ys[-1] - 0.85, ys[0] + 1.05)
    ax.axis("off")

    subtitle = f"{size}×{size} image  |  {n_qubits} qubits ({n_pos} position + 1 color)  |  ● = control |1⟩, ○ = control |0⟩"
    fig.suptitle("FRQI quantum image encoding circuit", fontsize=12.5, fontweight="bold", color=COLORS["text"], y=0.97)
    ax.text((x_start + meas_x) / 2, ys[-1] - 0.68, subtitle, ha="center", va="center", fontsize=8.3, color=COLORS["muted"])
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=COLORS["bg"])
    return fig


def render_neqr_circuit(
    image: np.ndarray,
    bit_depth: int = 4,
    max_pixels: int = 4,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Render a NEQR circuit diagram for a square grayscale image."""
    size = image.shape[0]
    n_axis = int(round(math.log2(size)))
    n_pos = 2 * n_axis
    n_qubits = n_pos + bit_depth
    max_level = (1 << bit_depth) - 1
    q_pixels = np.round((image.astype(np.float64) / 255.0) * max_level).astype(int).ravel()

    labels: List[str] = []
    for i in range(n_axis):
        labels.append(f"$y_{{{n_axis - 1 - i}}}$ |0⟩")
    for i in range(n_axis):
        labels.append(f"$x_{{{n_axis - 1 - i}}}$ |0⟩")
    for b in range(bit_depth):
        labels.append(f"$c_{{{b}}}$ |0⟩")

    entries = [(idx, int(val)) for idx, val in enumerate(q_pixels) if val > 0]
    truncated = len(entries) > max_pixels
    shown = entries[:max_pixels]

    n_cols = 2 + len(shown) + (1 if truncated else 0) + 1
    fig_w = max(9.0, 1.65 * n_cols + 2.0)
    fig_h = max(4.2, 0.68 * n_qubits + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    ys = [n_qubits - 1 - q for q in range(n_qubits)]
    x_start = 0.2

    # Precompute right edge before drawing wires.
    col_positions = []
    cur = 2.25
    for idx, val in shown:
        col_positions.append((cur, idx, val))
        cur += 1.45
    trunc_x = cur if truncated else None
    if truncated:
        cur += 1.05
    meas_x = cur + 0.35
    x_end = meas_x + 0.55

    for q, y in enumerate(ys):
        ax.plot([x_start, x_end], [y, y], color=COLORS["wire"], linewidth=1.15, zorder=1)
        ax.text(x_start - 0.12, y, labels[q], ha="right", va="center", fontsize=9.0, color=COLORS["text"])

    # Hadamard layer on position qubits.
    for q in range(n_pos):
        _draw_gate_box(ax, 1.0, ys[q], "H", COLORS["h_fill"], COLORS["h_edge"], w=0.56, h=0.46)

    ax.plot([1.58, 1.58], [ys[-1] - 0.38, ys[0] + 0.38], linestyle="--", color=COLORS["barrier"], linewidth=1.15, zorder=2)

    # Pixel MCX blocks.
    for cx, idx, val in col_positions:
        pattern = format(idx, f"0{n_pos}b")
        c_bits = format(val, f"0{bit_depth}b")
        set_bits = [b for b in range(bit_depth) if (val >> b) & 1]
        if not set_bits:
            continue
        sub_step = 0.24 if len(set_bits) > 1 else 0.0
        start_x = cx - 0.5 * sub_step * (len(set_bits) - 1)
        for k, b in enumerate(set_bits):
            gx = start_x + k * sub_step
            target_y = ys[n_pos + b]
            ax.plot([gx, gx], [ys[0], target_y], color=COLORS["ctrl_filled"], linewidth=1.05, zorder=3)
            for q, bit in enumerate(pattern):
                _draw_control_dot(ax, gx, ys[q], bit)
            _draw_target_xor(ax, gx, target_y)
        ax.text(cx, ys[0] + 0.42, f"|{pattern}⟩ → {val} ({c_bits})", ha="center", va="bottom", fontsize=7.0, color=COLORS["muted"])

    if truncated and trunc_x is not None:
        ax.text(trunc_x, (ys[0] + ys[-1]) / 2, f"⋯\n(+{len(entries) - max_pixels}\npixels)", ha="center", va="center", fontsize=8.8, color=COLORS["muted"])

    bx2 = meas_x - 0.55
    ax.plot([bx2, bx2], [ys[-1] - 0.38, ys[0] + 0.38], linestyle="--", color=COLORS["barrier"], linewidth=1.15, zorder=2)
    for q in range(n_qubits):
        _draw_measure(ax, meas_x, ys[q])

    ax.set_xlim(x_start - 1.35, x_end + 0.2)
    ax.set_ylim(ys[-1] - 0.85, ys[0] + 1.0)
    ax.axis("off")

    subtitle = f"{size}×{size} image ({bit_depth}-bit depth)  |  {n_qubits} qubits ({n_pos} position + {bit_depth} color)  |  ● = |1⟩, ○ = |0⟩, ⊕ = CNOT/MCX target"
    fig.suptitle("NEQR quantum image encoding circuit", fontsize=12.5, fontweight="bold", color=COLORS["text"], y=0.97)
    ax.text((x_start + meas_x) / 2, ys[-1] - 0.65, subtitle, ha="center", va="center", fontsize=8.2, color=COLORS["muted"])
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor=COLORS["bg"])
    return fig
