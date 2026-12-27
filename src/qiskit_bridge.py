"""Optional Qiskit circuit builders for FRQI and NEQR encodings.

The core application runs out of the box using the exact NumPy statevector
simulator in ``src/frqi.py`` and ``src/neqr.py``. If ``qiskit`` is installed,
this module exports genuine ``qiskit.QuantumCircuit`` objects matching the
same qubit layout and angles.
"""

from __future__ import annotations

import math

import numpy as np

from .frqi import pixels_to_angles
from .image_utils import is_power_of_two

try:
    from qiskit import QuantumCircuit
    QISKIT_AVAILABLE = True
except ImportError:
    QuantumCircuit = None  # type: ignore[assignment]
    QISKIT_AVAILABLE = False


def is_qiskit_available() -> bool:
    """Return True if ``qiskit`` is importable in the active environment."""
    return QISKIT_AVAILABLE


def build_frqi_qiskit_circuit(image: np.ndarray):
    """Build a Qiskit ``QuantumCircuit`` implementing FRQI for a ``2^n x 2^n`` image."""
    if not QISKIT_AVAILABLE:
        raise ImportError(
            "Qiskit is not installed. Install optional dependencies with: "
            "pip install qiskit qiskit-aer"
        )
    if image.ndim != 2 or image.shape[0] != image.shape[1] or not is_power_of_two(image.shape[0]):
        raise ValueError("Image must be square with power-of-two side length.")

    size = image.shape[0]
    n_axis = int(round(math.log2(size)))
    n_pos = 2 * n_axis
    color_q = n_pos

    qc = QuantumCircuit(n_pos + 1, n_pos + 1, name="FRQI")
    for q in range(n_pos):
        qc.h(q)

    angles = pixels_to_angles(image).ravel()
    for pos_idx, theta in enumerate(angles):
        if theta == 0.0:
            continue
        pattern = format(pos_idx, f"0{n_pos}b")
        for q, bit in enumerate(pattern):
            if bit == "0":
                qc.x(q)
        qc.mcry(2.0 * float(theta), list(range(n_pos)), color_q)
        for q, bit in enumerate(pattern):
            if bit == "0":
                qc.x(q)

    qc.measure(range(n_pos + 1), range(n_pos + 1))
    return qc


def build_neqr_qiskit_circuit(image: np.ndarray, bit_depth: int = 8):
    """Build a Qiskit ``QuantumCircuit`` implementing NEQR for a ``2^n x 2^n`` image."""
    if not QISKIT_AVAILABLE:
        raise ImportError(
            "Qiskit is not installed. Install optional dependencies with: "
            "pip install qiskit qiskit-aer"
        )
    if image.ndim != 2 or image.shape[0] != image.shape[1] or not is_power_of_two(image.shape[0]):
        raise ValueError("Image must be square with power-of-two side length.")

    size = image.shape[0]
    n_axis = int(round(math.log2(size)))
    n_pos = 2 * n_axis
    max_level = (1 << bit_depth) - 1
    q_pixels = np.round((image.astype(np.float64) / 255.0) * max_level).astype(int).ravel()

    qc = QuantumCircuit(n_pos + bit_depth, n_pos + bit_depth, name="NEQR")
    for q in range(n_pos):
        qc.h(q)

    for pos_idx, val in enumerate(q_pixels):
        if val == 0:
            continue
        pattern = format(pos_idx, f"0{n_pos}b")
        for q, bit in enumerate(pattern):
            if bit == "0":
                qc.x(q)
        for b in range(bit_depth):
            if (val >> b) & 1:
                qc.mcx(list(range(n_pos)), n_pos + b)
        for q, bit in enumerate(pattern):
            if bit == "0":
                qc.x(q)

    qc.measure(range(n_pos + bit_depth), range(n_pos + bit_depth))
    return qc
