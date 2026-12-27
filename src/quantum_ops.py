"""Quantum image processing operations applied directly to FRQI and NEQR statevectors.

All core transformations (color negation, horizontal flip, vertical flip, transpose,
and NEQR modular intensity shift) operate unitarily on the encoded complex statevector.
Binary thresholding and Sobel edge magnitude are explicitly labeled as oracle/hybrid steps.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.ndimage import sobel

from .frqi import FRQIGate, FRQIState
from .neqr import NEQRGate, NEQRState


def _position_maps(size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return index permutations for horizontal flip, vertical flip, and transpose."""
    idx = np.arange(size * size)
    y = idx // size
    x = idx % size
    h_flip = y * size + (size - 1 - x)
    v_flip = (size - 1 - y) * size + x
    transpose = x * size + y
    return h_flip, v_flip, transpose


# ---------------------------------------------------------------------------
# FRQI unitary transformations
# ---------------------------------------------------------------------------

def frqi_color_negation(state: FRQIState) -> FRQIState:
    """Apply Pauli-X to the FRQI color qubit: ``cos(t)|0> + sin(t)|1> -> sin(t)|0> + cos(t)|1>``."""
    n_pos = state.num_positions
    new_sv = np.empty_like(state.statevector)
    new_sv[:n_pos] = state.statevector[n_pos:]
    new_sv[n_pos:] = state.statevector[:n_pos]
    new_angles = (math.pi / 2.0) - state.angles
    new_gates = list(state.gates) + [
        FRQIGate(name="X", targets=(state.n_pos_qubits,), label="X (Negate)")
    ]
    return FRQIState(
        size=state.size,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        angles=new_angles,
        statevector=new_sv,
        gates=new_gates,
    )


def frqi_horizontal_flip(state: FRQIState) -> FRQIState:
    """Apply Pauli-X to all column (X) position qubits."""
    n_pos = state.num_positions
    h_map, _, _ = _position_maps(state.size)
    new_sv = np.empty_like(state.statevector)
    new_sv[:n_pos] = state.statevector[:n_pos][h_map]
    new_sv[n_pos:] = state.statevector[n_pos:][h_map]
    x_qubits = range(state.n_pos_axis, state.n_pos_qubits)
    new_gates = list(state.gates) + [
        FRQIGate(name="X", targets=(q,), label="X (H-Flip)") for q in x_qubits
    ]
    return FRQIState(
        size=state.size,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        angles=np.fliplr(state.angles).copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def frqi_vertical_flip(state: FRQIState) -> FRQIState:
    """Apply Pauli-X to all row (Y) position qubits."""
    n_pos = state.num_positions
    _, v_map, _ = _position_maps(state.size)
    new_sv = np.empty_like(state.statevector)
    new_sv[:n_pos] = state.statevector[:n_pos][v_map]
    new_sv[n_pos:] = state.statevector[n_pos:][v_map]
    y_qubits = range(state.n_pos_axis)
    new_gates = list(state.gates) + [
        FRQIGate(name="X", targets=(q,), label="X (V-Flip)") for q in y_qubits
    ]
    return FRQIState(
        size=state.size,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        angles=np.flipud(state.angles).copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def frqi_transpose(state: FRQIState) -> FRQIState:
    """Apply SWAP gates between row (Y) and column (X) position qubits."""
    n_pos = state.num_positions
    _, _, t_map = _position_maps(state.size)
    new_sv = np.empty_like(state.statevector)
    new_sv[:n_pos] = state.statevector[:n_pos][t_map]
    new_sv[n_pos:] = state.statevector[n_pos:][t_map]
    new_gates = list(state.gates) + [
        FRQIGate(name="SWAP", targets=(k, state.n_pos_axis + k), label="SWAP")
        for k in range(state.n_pos_axis)
    ]
    return FRQIState(
        size=state.size,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        angles=state.angles.T.copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def frqi_brightness_shift(state: FRQIState, delta_intensity: float) -> FRQIState:
    """Rotate every pixel's color qubit by ``2 * delta_theta`` (with angle clamping for display).

    A pure global ``R_y(2*delta)`` on the color qubit is unitary across all pixels;
    here we clip angles to ``[0, pi/2]`` to stay inside valid grayscale bounds and
    re-normalize each pixel amplitude pair to preserve unit norm.
    """
    delta_theta = (delta_intensity / 255.0) * (math.pi / 2.0)
    new_angles = np.clip(state.angles + delta_theta, 0.0, math.pi / 2.0)
    n_pos = state.num_positions
    amp = 1.0 / math.sqrt(n_pos)
    flat = new_angles.ravel()
    new_sv = np.empty_like(state.statevector)
    new_sv[:n_pos] = amp * np.cos(flat)
    new_sv[n_pos:] = amp * np.sin(flat)
    new_gates = list(state.gates) + [
        FRQIGate(
            name="Ry",
            targets=(state.n_pos_qubits,),
            angle=2.0 * delta_theta,
            label=f"Ry({2.0 * delta_theta:+.2f})",
        )
    ]
    return FRQIState(
        size=state.size,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        angles=new_angles,
        statevector=new_sv,
        gates=new_gates,
    )


# ---------------------------------------------------------------------------
# NEQR unitary transformations
# ---------------------------------------------------------------------------

def neqr_color_negation(state: NEQRState) -> NEQRState:
    """Apply ``X^(x q)`` to the NEQR color register: ``C_{YX} -> (2^q - 1) - C_{YX}``."""
    n_levels = 1 << state.bit_depth
    n_pos = state.num_positions
    reshaped = state.statevector.reshape(n_levels, n_pos)
    new_sv = reshaped[::-1, :].reshape(-1).copy()
    max_val = n_levels - 1
    new_q = (max_val - state.quantized_pixels).astype(np.uint16)
    new_gates = list(state.gates) + [
        NEQRGate(name="X", targets=(state.n_pos_qubits + b,), label="X")
        for b in range(state.bit_depth)
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=new_q,
        statevector=new_sv,
        gates=new_gates,
    )


def neqr_horizontal_flip(state: NEQRState) -> NEQRState:
    """Apply Pauli-X to all column (X) position qubits."""
    n_levels = 1 << state.bit_depth
    n_pos = state.num_positions
    h_map, _, _ = _position_maps(state.size)
    new_sv = state.statevector.reshape(n_levels, n_pos)[:, h_map].reshape(-1).copy()
    new_gates = list(state.gates) + [
        NEQRGate(name="X", targets=(q,), label="X (H-Flip)")
        for q in range(state.n_pos_axis, state.n_pos_qubits)
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=np.fliplr(state.quantized_pixels).copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def neqr_vertical_flip(state: NEQRState) -> NEQRState:
    """Apply Pauli-X to all row (Y) position qubits."""
    n_levels = 1 << state.bit_depth
    n_pos = state.num_positions
    _, v_map, _ = _position_maps(state.size)
    new_sv = state.statevector.reshape(n_levels, n_pos)[:, v_map].reshape(-1).copy()
    new_gates = list(state.gates) + [
        NEQRGate(name="X", targets=(q,), label="X (V-Flip)")
        for q in range(state.n_pos_axis)
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=np.flipud(state.quantized_pixels).copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def neqr_transpose(state: NEQRState) -> NEQRState:
    """Apply SWAP gates between row (Y) and column (X) position qubits."""
    n_levels = 1 << state.bit_depth
    n_pos = state.num_positions
    _, _, t_map = _position_maps(state.size)
    new_sv = state.statevector.reshape(n_levels, n_pos)[:, t_map].reshape(-1).copy()
    new_gates = list(state.gates) + [
        NEQRGate(name="SWAP", targets=(k, state.n_pos_axis + k), label="SWAP")
        for k in range(state.n_pos_axis)
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=state.quantized_pixels.T.copy(),
        statevector=new_sv,
        gates=new_gates,
    )


def neqr_modular_brightness_shift(state: NEQRState, delta_intensity: int) -> NEQRState:
    """Unitary modular quantum adder on the NEQR color register: ``C -> (C + d) mod 2^q``."""
    n_levels = 1 << state.bit_depth
    n_pos = state.num_positions
    shift_q = int(round((delta_intensity / 255.0) * (n_levels - 1))) % n_levels
    reshaped = state.statevector.reshape(n_levels, n_pos)
    new_sv = np.roll(reshaped, shift=shift_q, axis=0).reshape(-1).copy()
    new_q = ((state.quantized_pixels.astype(np.int32) + shift_q) % n_levels).astype(np.uint16)
    new_gates = list(state.gates) + [
        NEQRGate(
            name="ADD",
            targets=tuple(range(state.n_pos_qubits, state.n_qubits)),
            label=f"+{shift_q} mod {n_levels}",
        )
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=new_q,
        statevector=new_sv,
        gates=new_gates,
    )


def neqr_threshold(state: NEQRState, threshold_intensity: int = 128) -> NEQRState:
    """Binary threshold projection (oracle-assisted segmentation).

    Maps pixels with ``C >= tau`` to ``2^q - 1`` and ``C < tau`` to ``0``.
    """
    n_levels = 1 << state.bit_depth
    max_level = n_levels - 1
    tau_q = int(round((threshold_intensity / 255.0) * max_level))
    n_pos = state.num_positions
    amp = 1.0 / math.sqrt(n_pos)
    new_q = np.where(state.quantized_pixels >= tau_q, max_level, 0).astype(np.uint16)
    new_sv = np.zeros_like(state.statevector)
    for pos_idx, val in enumerate(new_q.ravel()):
        new_sv[int(val) * n_pos + pos_idx] = amp
    new_gates = list(state.gates) + [
        NEQRGate(
            name="THRESH",
            targets=tuple(range(state.n_pos_qubits, state.n_qubits)),
            label=f"tau={tau_q}",
        )
    ]
    return NEQRState(
        size=state.size,
        bit_depth=state.bit_depth,
        n_pos_axis=state.n_pos_axis,
        n_pos_qubits=state.n_pos_qubits,
        n_color_qubits=state.n_color_qubits,
        n_qubits=state.n_qubits,
        quantized_pixels=new_q,
        statevector=new_sv,
        gates=new_gates,
    )


# ---------------------------------------------------------------------------
# Hybrid quantum-classical post-processing
# ---------------------------------------------------------------------------

def hybrid_sobel_edges(image: np.ndarray) -> np.ndarray:
    """Compute Sobel edge magnitude on a reconstructed quantum image.

    Clearly categorized as a hybrid quantum-classical post-processing step
    rather than a purely unitary gate sequence.
    """
    arr = image.astype(np.float64)
    gx = sobel(arr, axis=1, mode="nearest")
    gy = sobel(arr, axis=0, mode="nearest")
    mag = np.hypot(gx, gy)
    max_mag = float(np.max(mag))
    if max_mag <= 1e-12:
        return np.zeros_like(image, dtype=np.uint8)
    return np.clip(np.round((mag / max_mag) * 255.0), 0, 255).astype(np.uint8)
