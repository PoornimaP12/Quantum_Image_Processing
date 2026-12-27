"""Interactive Streamlit workbench for Quantum Image Processing (FRQI & NEQR)."""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys
from typing import Dict

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.circuit_viz import render_frqi_circuit, render_neqr_circuit
from src.experiments import qubit_scaling_table, run_shot_noise_benchmark
from src.frqi import encode_frqi, measure_frqi, reconstruct_frqi_exact
from src.image_utils import (
    SAMPLE_GENERATORS,
    compute_metrics,
    generate_sample_image,
    load_grayscale_image,
)
from src.neqr import encode_neqr, measure_neqr, reconstruct_neqr_exact
from src.qiskit_bridge import is_qiskit_available
from src.quantum_ops import (
    frqi_brightness_shift,
    frqi_color_negation,
    frqi_horizontal_flip,
    frqi_transpose,
    frqi_vertical_flip,
    hybrid_sobel_edges,
    neqr_color_negation,
    neqr_horizontal_flip,
    neqr_modular_brightness_shift,
    neqr_threshold,
    neqr_transpose,
    neqr_vertical_flip,
)

st.set_page_config(
    page_title="Quantum Image Processing",
    page_icon=":material/blur_on:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helpers & cached computations
# ---------------------------------------------------------------------------

def _to_display_bytes(arr: np.ndarray, display_size: int = 280) -> bytes:
    """Upscale a small grayscale array with nearest-neighbor for crisp display."""
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    img = img.resize((display_size, display_size), resample=Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _format_psnr(val: float) -> str:
    return "∞ dB (exact)" if math.isinf(val) else f"{val:.2f} dB"


@st.cache_data(max_entries=32)
def _simulate_encodings(
    image_bytes: bytes,
    size: int,
    neqr_bits: int,
    shots: int,
    seed: int,
) -> Dict:
    img = np.frombuffer(image_bytes, dtype=np.uint8).reshape(size, size)

    frqi_state = encode_frqi(img, record_gates=True)
    frqi_exact = reconstruct_frqi_exact(frqi_state)
    frqi_meas, frqi_stats = measure_frqi(frqi_state, shots=shots, seed=seed)

    neqr_state = encode_neqr(img, bit_depth=neqr_bits, record_gates=True)
    neqr_exact = reconstruct_neqr_exact(neqr_state)
    neqr_meas, neqr_stats = measure_neqr(neqr_state, shots=shots, seed=seed)

    return {
        "frqi_qubits": frqi_state.n_qubits,
        "frqi_gates": frqi_state.gate_count,
        "frqi_norm": frqi_state.norm,
        "frqi_exact": frqi_exact,
        "frqi_meas": frqi_meas,
        "frqi_stats": frqi_stats,
        "frqi_exact_metrics": compute_metrics(img, frqi_exact),
        "frqi_meas_metrics": compute_metrics(img, frqi_meas),
        "neqr_qubits": neqr_state.n_qubits,
        "neqr_gates": neqr_state.gate_count,
        "neqr_norm": neqr_state.norm,
        "neqr_exact": neqr_exact,
        "neqr_meas": neqr_meas,
        "neqr_stats": neqr_stats,
        "neqr_exact_metrics": compute_metrics(img, neqr_exact),
        "neqr_meas_metrics": compute_metrics(img, neqr_meas),
    }


@st.cache_data(max_entries=16)
def _cached_benchmark(sample_name: str, size: int, neqr_bits: int, seed: int) -> pd.DataFrame:
    shots = [128, 256, 512, 1024, 2048, 4096, 8192]
    return run_shot_noise_benchmark(
        sample_name=sample_name,
        size=size,
        shot_counts=shots,
        neqr_bits=neqr_bits,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Sidebar controls (navigation/global configuration only)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("Configuration", anchor=False)
    source_mode = st.segmented_control(
        "Image source",
        options=["Built-in sample", "Upload image"],
        default="Built-in sample",
        key="source_mode",
    )

    image_size = st.segmented_control(
        "Quantum image size",
        options=[2, 4, 8, 16],
        default=8,
        format_func=lambda s: f"{s}×{s}",
        key="image_size",
    )
    if image_size is None:
        image_size = 8

    uploaded_file = None
    sample_name = "Concentric rings"
    if source_mode == "Upload image":
        uploaded_file = st.file_uploader(
            "Upload PNG/JPEG image",
            type=["png", "jpg", "jpeg", "bmp"],
            key="uploader",
        )
    else:
        sample_name = st.selectbox(
            "Sample pattern",
            options=list(SAMPLE_GENERATORS.keys()),
            index=3,
            key="sample_name",
        )

    neqr_bits = st.segmented_control(
        "NEQR color depth (q bits)",
        options=[2, 4, 6, 8],
        default=8,
        format_func=lambda b: f"{b}-bit",
        key="neqr_bits",
    )
    if neqr_bits is None:
        neqr_bits = 8

    shots = st.select_slider(
        "Measurement shots",
        options=[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        value=2048,
        key="shots",
    )

    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1, key="seed")

    st.caption(
        f"Simulator: exact NumPy statevector | "
        f"Qiskit bridge: {'available' if is_qiskit_available() else 'optional (not installed)'}"
    )


# ---------------------------------------------------------------------------
# Load active image
# ---------------------------------------------------------------------------

if source_mode == "Upload image" and uploaded_file is not None:
    try:
        active_image = load_grayscale_image(uploaded_file, size=image_size)
        active_label = f"Uploaded ({uploaded_file.name})"
    except Exception as exc:
        st.error(f"Could not load uploaded image: {exc}", icon=":material/error:")
        st.stop()
else:
    active_image = generate_sample_image(sample_name, size=image_size)
    active_label = sample_name

# Protect statevector memory for 16x16 with 8-bit NEQR (2^16 amplitudes = fine; 16x16 = 8 pos qubits + 8 color = 16 qubits).
sim = _simulate_encodings(active_image.tobytes(), image_size, neqr_bits, shots, int(seed))


# ---------------------------------------------------------------------------
# Header & top-level KPIs
# ---------------------------------------------------------------------------

st.title("Quantum image processing", anchor=False)
st.caption(
    "Interactive exact statevector simulator for FRQI and NEQR image representations, "
    "unitary transformations, circuit diagrams, and measurement shot-noise analysis."
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    with st.container(border=True):
        st.metric("Image resolution", f"{image_size}×{image_size}", f"{image_size * image_size} pixels")
with kpi2:
    with st.container(border=True):
        st.metric("FRQI qubits", f"{sim['frqi_qubits']}", f"{sim['frqi_gates']} gates")
with kpi3:
    with st.container(border=True):
        st.metric("NEQR qubits", f"{sim['neqr_qubits']}", f"{sim['neqr_gates']} gates")
with kpi4:
    with st.container(border=True):
        classical_bits = image_size * image_size * 8
        st.metric("Classical 8-bit size", f"{classical_bits} bits", f"{shots:,} shots")


# ---------------------------------------------------------------------------
# Main workspace tabs
# ---------------------------------------------------------------------------

tab_encode, tab_ops, tab_circuit, tab_bench, tab_theory = st.tabs(
    [
        ":material/compare: Encoding studio",
        ":material/tune: Quantum operations",
        ":material/schema: Circuit diagrams",
        ":material/analytics: Benchmarks & scaling",
        ":material/menu_book: Theory & math",
    ]
)

with tab_encode:
    col_orig, col_frqi, col_neqr = st.columns(3)

    with col_orig:
        with st.container(border=True):
            st.subheader("Original grayscale", anchor=False)
            st.image(_to_display_bytes(active_image), width="stretch")
            st.caption(
                f"{active_label} — range [{int(active_image.min())}, {int(active_image.max())}], "
                f"mean {active_image.mean():.1f}"
            )

    with col_frqi:
        with st.container(border=True):
            st.subheader("FRQI reconstruction", anchor=False)
            st.image(_to_display_bytes(sim["frqi_meas"]), width="stretch")
            fm = sim["frqi_meas_metrics"]
            st.badge(
                f"MSE {fm['mse']:.2f} | PSNR {_format_psnr(fm['psnr'])}",
                color="violet",
                icon=":material/waves:",
            )
            st.caption(
                f"SSIM: {fm['ssim']:.4f} | Unobserved pixels: {int(sim['frqi_stats']['unobserved_pixels'])} | "
                f"State norm: {sim['frqi_norm']:.6f}"
            )

    with col_neqr:
        with st.container(border=True):
            st.subheader("NEQR reconstruction", anchor=False)
            st.image(_to_display_bytes(sim["neqr_meas"]), width="stretch")
            nm = sim["neqr_meas_metrics"]
            st.badge(
                f"MSE {nm['mse']:.2f} | PSNR {_format_psnr(nm['psnr'])}",
                color="blue",
                icon=":material/grid_on:",
            )
            st.caption(
                f"SSIM: {nm['ssim']:.4f} | Unobserved pixels: {int(sim['neqr_stats']['unobserved_pixels'])} | "
                f"State norm: {sim['neqr_norm']:.6f}"
            )

    with st.expander("Exact infinite-shot comparison table", icon=":material/table_chart:"):
        metrics_df = pd.DataFrame(
            [
                {
                    "Model": "FRQI",
                    "Mode": "Exact (∞ shots)",
                    "Qubits": sim["frqi_qubits"],
                    "MSE": round(sim["frqi_exact_metrics"]["mse"], 4),
                    "MAE": round(sim["frqi_exact_metrics"]["mae"], 4),
                    "PSNR": _format_psnr(sim["frqi_exact_metrics"]["psnr"]),
                    "SSIM": round(sim["frqi_exact_metrics"]["ssim"], 4),
                },
                {
                    "Model": "FRQI",
                    "Mode": f"Measured ({shots:,} shots)",
                    "Qubits": sim["frqi_qubits"],
                    "MSE": round(sim["frqi_meas_metrics"]["mse"], 4),
                    "MAE": round(sim["frqi_meas_metrics"]["mae"], 4),
                    "PSNR": _format_psnr(sim["frqi_meas_metrics"]["psnr"]),
                    "SSIM": round(sim["frqi_meas_metrics"]["ssim"], 4),
                },
                {
                    "Model": "NEQR",
                    "Mode": f"Exact (∞ shots, {neqr_bits}-bit)",
                    "Qubits": sim["neqr_qubits"],
                    "MSE": round(sim["neqr_exact_metrics"]["mse"], 4),
                    "MAE": round(sim["neqr_exact_metrics"]["mae"], 4),
                    "PSNR": _format_psnr(sim["neqr_exact_metrics"]["psnr"]),
                    "SSIM": round(sim["neqr_exact_metrics"]["ssim"], 4),
                },
                {
                    "Model": "NEQR",
                    "Mode": f"Measured ({shots:,} shots)",
                    "Qubits": sim["neqr_qubits"],
                    "MSE": round(sim["neqr_meas_metrics"]["mse"], 4),
                    "MAE": round(sim["neqr_meas_metrics"]["mae"], 4),
                    "PSNR": _format_psnr(sim["neqr_meas_metrics"]["psnr"]),
                    "SSIM": round(sim["neqr_meas_metrics"]["ssim"], 4),
                },
            ]
        )
        st.dataframe(metrics_df, hide_index=True, width="stretch")


with tab_ops:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        op_model = st.segmented_control(
            "Target representation",
            options=["NEQR", "FRQI"],
            default="NEQR",
            key="op_model",
        )
        operation = st.selectbox(
            "Quantum operation",
            options=[
                "Color negation (X gate)",
                "Horizontal flip (X on X-qubits)",
                "Vertical flip (X on Y-qubits)",
                "Transpose (SWAP Y ↔ X)",
                "Brightness shift",
                "Binary threshold (NEQR oracle)",
                "Edge detection (hybrid Sobel)",
            ],
            key="operation",
        )

    delta_val = 0
    thresh_val = 128
    if operation == "Brightness shift":
        delta_val = st.slider("Intensity shift", -128, 128, 48, step=4, key="delta_val")
    elif operation == "Binary threshold (NEQR oracle)":
        thresh_val = st.slider("Threshold τ", 0, 255, 128, step=1, key="thresh_val")

    op_note = ""
    if op_model == "FRQI" and operation != "Binary threshold (NEQR oracle)":
        state = encode_frqi(active_image)
        if operation == "Color negation (X gate)":
            out_state = frqi_color_negation(state)
            out_img = reconstruct_frqi_exact(out_state)
            op_note = "Unitary Pauli-X on color qubit: swaps cos(θ)|0⟩ and sin(θ)|1⟩ amplitudes."
        elif operation == "Horizontal flip (X on X-qubits)":
            out_state = frqi_horizontal_flip(state)
            out_img = reconstruct_frqi_exact(out_state)
            op_note = "Unitary Pauli-X across all column qubits x."
        elif operation == "Vertical flip (X on Y-qubits)":
            out_state = frqi_vertical_flip(state)
            out_img = reconstruct_frqi_exact(out_state)
            op_note = "Unitary Pauli-X across all row qubits y."
        elif operation == "Transpose (SWAP Y ↔ X)":
            out_state = frqi_transpose(state)
            out_img = reconstruct_frqi_exact(out_state)
            op_note = "Unitary SWAP gates exchanging each row qubit y_k with column qubit x_k."
        elif operation == "Brightness shift":
            out_state = frqi_brightness_shift(state, float(delta_val))
            out_img = reconstruct_frqi_exact(out_state)
            op_note = f"Color-qubit rotation R_y(2Δθ) clamped to [0, π/2] (Δintensity = {delta_val:+d})."
        else:
            out_state = state
            out_img = hybrid_sobel_edges(reconstruct_frqi_exact(state))
            op_note = "Hybrid quantum-classical post-processing: Sobel gradient magnitude on decoded image."
        norm_val = out_state.norm
        gates_used = out_state.gate_count
    else:
        state = encode_neqr(active_image, bit_depth=neqr_bits)
        if operation == "Color negation (X gate)":
            out_state = neqr_color_negation(state)
            out_img = reconstruct_neqr_exact(out_state)
            op_note = "Unitary X⊗q on color qubits: C → (2^q − 1) − C."
        elif operation == "Horizontal flip (X on X-qubits)":
            out_state = neqr_horizontal_flip(state)
            out_img = reconstruct_neqr_exact(out_state)
            op_note = "Unitary Pauli-X across all column qubits x."
        elif operation == "Vertical flip (X on Y-qubits)":
            out_state = neqr_vertical_flip(state)
            out_img = reconstruct_neqr_exact(out_state)
            op_note = "Unitary Pauli-X across all row qubits y."
        elif operation == "Transpose (SWAP Y ↔ X)":
            out_state = neqr_transpose(state)
            out_img = reconstruct_neqr_exact(out_state)
            op_note = "Unitary SWAP gates exchanging each row qubit y_k with column qubit x_k."
        elif operation == "Brightness shift":
            out_state = neqr_modular_brightness_shift(state, int(delta_val))
            out_img = reconstruct_neqr_exact(out_state)
            op_note = f"Unitary modular adder on NEQR color register: C → (C + d) mod 2^{neqr_bits}."
        elif operation == "Binary threshold (NEQR oracle)":
            out_state = neqr_threshold(state, int(thresh_val))
            out_img = reconstruct_neqr_exact(out_state)
            op_note = f"Oracle-assisted threshold projection at τ = {thresh_val} (pixels ≥ τ → max)."
        else:
            out_state = state
            out_img = hybrid_sobel_edges(reconstruct_neqr_exact(state))
            op_note = "Hybrid quantum-classical post-processing: Sobel gradient magnitude on decoded image."
        norm_val = out_state.norm
        gates_used = out_state.gate_count

    c_before, c_after = st.columns(2)
    with c_before:
        with st.container(border=True):
            st.subheader("Before operation", anchor=False)
            st.image(_to_display_bytes(active_image), width="stretch")
    with c_after:
        with st.container(border=True):
            st.subheader(f"After: {operation}", anchor=False)
            st.image(_to_display_bytes(out_img), width="stretch")
    st.caption(f"{op_note}  |  Statevector norm: {norm_val:.6f}  |  Cumulative gate count: {gates_used}")


with tab_circuit:
    c_sel, c_max = st.columns([2, 1])
    with c_sel:
        circuit_model = st.segmented_control(
            "Circuit representation",
            options=["FRQI circuit", "NEQR circuit"],
            default="FRQI circuit",
            key="circuit_model",
        )
    with c_max:
        max_px = st.slider("Max pixels displayed", 2, 8, 4, key="max_px")

    if circuit_model == "FRQI circuit":
        fig = render_frqi_circuit(active_image, max_pixels=max_px)
    else:
        fig = render_neqr_circuit(active_image, bit_depth=min(neqr_bits, 4), max_pixels=max_px)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.caption(
        "Tip: Switch image size to 2×2 or 4×4 in the sidebar to inspect individual pixel control patterns "
        "without truncation. Closed dot ● controls on |1⟩; open dot ○ controls on |0⟩ (wrapped in X gates in hardware)."
    )


with tab_bench:
    st.subheader("Theoretical qubit scaling vs classical bits", anchor=False)
    scaling_df = qubit_scaling_table(neqr_bits=neqr_bits)

    chart_data = scaling_df.melt(
        id_vars=["image_size", "pixels"],
        value_vars=["classical_bits", "neqr_qubits", "frqi_qubits"],
        var_name="Representation",
        value_name="Units",
    )
    label_map = {
        "classical_bits": "Classical bits",
        "neqr_qubits": f"NEQR qubits (2n + {neqr_bits})",
        "frqi_qubits": "FRQI qubits (2n + 1)",
    }
    chart_data["Representation"] = chart_data["Representation"].map(label_map)

    scale_chart = (
        alt.Chart(chart_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("image_size:N", sort=list(scaling_df["image_size"]), title="Image resolution"),
            y=alt.Y("Units:Q", scale=alt.Scale(type="log"), title="Bits / qubits (log scale)"),
            color=alt.Color("Representation:N"),
            tooltip=["image_size", "Representation", "Units"],
        )
        .properties(height=300)
    )
    st.altair_chart(scale_chart, width="stretch")
    st.dataframe(scaling_df, hide_index=True, width="stretch")

    st.subheader("Shot-noise convergence experiment", anchor=False)
    if image_size <= 8:
        bench_df = _cached_benchmark(sample_name, image_size, neqr_bits, int(seed))
        mse_chart = (
            alt.Chart(bench_df)
            .mark_line(point=True)
            .encode(
                x=alt.X("shots:Q", scale=alt.Scale(type="log", base=2), title="Measurement shots (log2 scale)"),
                y=alt.Y("mse:Q", title="Mean squared error (lower is better)"),
                color=alt.Color("model:N", title="Encoding"),
                tooltip=["model", "shots", "mse", "ssim", "unobserved_pixels"],
            )
            .properties(height=280)
        )
        st.altair_chart(mse_chart, width="stretch")
        st.dataframe(bench_df, hide_index=True, width="stretch")
    else:
        st.caption("Select image size 2×2, 4×4, or 8×8 to run the live multi-shot convergence benchmark.")


with tab_theory:
    st.subheader("FRQI — Flexible Representation of Quantum Images", anchor=False)
    st.markdown(
        "Introduced by Le, Dong & Hirota (2011), FRQI stores a 2ⁿ × 2ⁿ grayscale image in **2n + 1 qubits** "
        "(2n position qubits and 1 color qubit using continuous amplitude encoding):"
    )
    st.latex(r"|I(\theta)\rangle = \frac{1}{2^n} \sum_{i=0}^{2^{2n}-1} \left(\cos\theta_i |0\rangle + \sin\theta_i |1\rangle\right) \otimes |i\rangle, \quad \theta_i = \frac{\pi}{2}\cdot\frac{p_i}{255} \in \left[0, \frac{\pi}{2}\right]")

    st.subheader("NEQR — Novel Enhanced Quantum Representation", anchor=False)
    st.markdown(
        "Introduced by Zhang, Lu, Gao & Wang (2013), NEQR replaces continuous angle encoding with "
        "**q orthogonal intensity qubits**, requiring **2n + q qubits** total:"
    )
    st.latex(r"|I\rangle = \frac{1}{2^n} \sum_{Y=0}^{2^n-1} \sum_{X=0}^{2^n-1} \bigotimes_{k=0}^{q-1} |C_{YX}^k\rangle \otimes |YX\rangle, \quad C_{YX} \in [0, 2^q - 1]")

    st.subheader("Practical comparison & limitations", anchor=False)
    compare_df = pd.DataFrame(
        [
            {"Property": "Qubits (2ⁿ × 2ⁿ, 8-bit)", "FRQI": "2n + 1", "NEQR": "2n + 8"},
            {"Property": "Color encoding", "FRQI": "Probability amplitude (analog angle)", "NEQR": "Computational basis (digital binary)"},
            {"Property": "Image recovery", "FRQI": "Probabilistic (requires many shots)", "NEQR": "Exact once every pixel is observed"},
            {"Property": "Arithmetic ops (shift, add)", "FRQI": "Hard (angle rotations)", "NEQR": "Direct binary logic circuits"},
            {"Property": "Simulation limit", "FRQI": "2^(2n+1) statevector memory", "NEQR": "2^(2n+q) statevector memory"},
        ]
    )
    st.dataframe(compare_df, hide_index=True, width="stretch")
    st.caption(
        "Note: While quantum encodings compress qubit count logarithmically, state preparation still requires "
        "O(N²) multi-controlled gates in the worst case and full image readout requires repeated measurements "
        "(a known bottleneck in practical quantum image processing)."
    )
