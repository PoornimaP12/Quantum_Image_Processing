"""Exact statevector simulation of NEQR (Novel Enhanced Quantum Representation).

Reference:
    Zhang, Y., Lu, K., Gao, Y., & Wang, M. (2013).
    "NEQR: a novel enhanced quantum representation of digital images."
    Quantum Information Processing, 12(8), 2833-2860.

Mathematical definition for a 2^n x 2^n image with q-bit grayscale depth:
    |I> = (1 / 2^n) * sum_{Y=0}^{2^n-1} sum_{X=0}^{2^n-1} |C_{YX}> (x) |YX>
where |C_{YX}> = |c^{q-1} ... c^0> encodes the exact integer intensity in [0, 2^q - 1].

Statevector memory layout:
    Length = 2^(2n + q).
    Basis index = c * (2^(2n)) + i, where c in [0, 2^q - 1] is the intensity
    register and i = y * 2^n + x is the flattened position index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .image_utils import is_power_of_two


@dataclass
class NEQRGate:
    """Symbolic representation of a gate in a NEQR circuit."""

    name: str
    targets: Tuple[int, ...]
    controls: Tuple[int, ...] = ()
    control_pattern: Optional[str] = None
    label: str = ""


@dataclass
class NEQRState:
    """Container holding an exact NEQR quantum image statevector and metadata."""

    size: int
    bit_depth: int
    n_pos_axis: int
    n_pos_qubits: int
    n_color_qubits: int
    n_qubits: int
    quantized_pixels: np.ndarray   # shape (size, size), values in [0, 2^q - 1]
    statevector: np.ndarray        # complex128, shape (2^(2n+q),)
    gates: List[NEQRGate]

    @property
    def num_positions(self) -> int:
        return self.size * self.size

    @property
    def max_intensity(self) -> int:
        return (1 << self.bit_depth) - 1

    @property
    def gate_count(self) -> int:
        return len(self.gates)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.statevector))

    def probabilities(self) -> np.ndarray:
        """Return measurement probability array of shape ``(2^(2n+q),)``."""
        return np.abs(self.statevector) ** 2


def encode_neqr(
    image: np.ndarray,
    bit_depth: int = 8,
    record_gates: bool = True,
) -> NEQRState:
    """Encode a square grayscale image (2^n x 2^n) into an exact NEQR statevector.

    Parameters
    ----------
    image:
        Square 2D array of intensities in ``[0, 255]``.
    bit_depth:
        Number of color qubits ``q`` (default 8 for standard 0..255 grayscale).
    record_gates:
        When True, records the symbolic circuit gates (H on position qubits and MCX gates).
    """
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"NEQR expects a square 2D image, got shape {image.shape}.")
    size = image.shape[0]
    if not is_power_of_two(size):
        raise ValueError(f"NEQR image dimension must be a power of two, got {size}.")
    if not (1 <= bit_depth <= 8):
        raise ValueError(f"NEQR bit depth must be in [1, 8], got {bit_depth}.")

    n_axis = int(round(math.log2(size)))
    n_pos_qubits = 2 * n_axis
    n_color_qubits = bit_depth
    n_qubits = n_pos_qubits + n_color_qubits
    num_positions = size * size
    max_level = (1 << bit_depth) - 1

    if bit_depth == 8:
        q_pixels = np.clip(np.round(image), 0, 255).astype(np.uint16)
    else:
        q_pixels = np.round((image.astype(np.float64) / 255.0) * max_level).astype(np.uint16)

    # Guard against accidental huge allocations (e.g. > 2^22 amplitudes ~ 64 MB).
    if n_qubits > 22:
        raise ValueError(
            f"Full statevector simulation needs {n_qubits} qubits (2^{n_qubits} amplitudes). "
            "Use a smaller image size or bit depth for exact simulation."
        )

    # Step 1: Initialize |0>^(2n+q) and apply H^(x 2n) on position qubits.
    total_dim = 1 << n_qubits
    statevector = np.zeros(total_dim, dtype=np.complex128)
    amp = 1.0 / math.sqrt(num_positions)

    gates: List[NEQRGate] = []
    if record_gates:
        for q in range(n_pos_qubits):
            gates.append(NEQRGate(name="H", targets=(q,), label="H"))

    # Step 2: Apply multi-controlled X gates for every set bit of pixel C_{YX}.
    flat_pixels = q_pixels.ravel()
    for pos_idx, val in enumerate(flat_pixels):
        color_int = int(val)
        statevector[color_int * num_positions + pos_idx] = amp
        if record_gates:
            pattern = format(pos_idx, f"0{n_pos_qubits}b") if n_pos_qubits > 0 else ""
            for bit in range(bit_depth):
                if (color_int >> bit) & 1:
                    gates.append(
                        NEQRGate(
                            name="MCX",
                            targets=(n_pos_qubits + bit,),
                            controls=tuple(range(n_pos_qubits)),
                            control_pattern=pattern,
                            label=f"X_c{bit}",
                        )
                    )

    return NEQRState(
        size=size,
        bit_depth=bit_depth,
        n_pos_axis=n_axis,
        n_pos_qubits=n_pos_qubits,
        n_color_qubits=n_color_qubits,
        n_qubits=n_qubits,
        quantized_pixels=q_pixels,
        statevector=statevector,
        gates=gates,
    )


def _scale_to_uint8(values: np.ndarray, bit_depth: int) -> np.ndarray:
    """Scale q-bit integer pixel values to 8-bit ``[0, 255]`` display range."""
    max_level = (1 << bit_depth) - 1
    if max_level == 255:
        return np.clip(values, 0, 255).astype(np.uint8)
    return np.clip(np.round((values.astype(np.float64) / max_level) * 255.0), 0, 255).astype(np.uint8)


def reconstruct_neqr_exact(state: NEQRState) -> np.ndarray:
    """Decode the exact deterministic image from NEQR basis amplitudes."""
    n_pos = state.num_positions
    probs = state.probabilities().reshape(1 << state.bit_depth, n_pos)
    color_idx = np.argmax(probs, axis=0).reshape(state.size, state.size)
    return _scale_to_uint8(color_idx, state.bit_depth)


def measure_neqr(
    state: NEQRState,
    shots: int = 1024,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Simulate projective computational-basis measurements on a NEQR state.

    Because NEQR encodes intensities in orthogonal basis states, once a pixel
    position is measured even once, its quantized intensity is recovered exactly.
    """
    if shots <= 0:
        raise ValueError("shots must be a positive integer.")

    rng = np.random.default_rng(seed)
    n_pos = state.num_positions
    # Sample directly from the non-zero amplitudes (equivalent to full multinomial, much faster).
    nonzero_indices = np.flatnonzero(np.abs(state.statevector) > 1e-15)
    probs = np.abs(state.statevector[nonzero_indices]) ** 2
    probs = probs / np.sum(probs)

    counts = rng.multinomial(shots, probs)
    reconstructed_q = np.zeros(n_pos, dtype=np.uint16)
    observed_mask = np.zeros(n_pos, dtype=bool)
    best_count = np.zeros(n_pos, dtype=np.int64)

    for basis_idx, cnt in zip(nonzero_indices, counts):
        if cnt > 0:
            pos_idx = int(basis_idx % n_pos)
            color_val = int(basis_idx // n_pos)
            if cnt > best_count[pos_idx]:
                best_count[pos_idx] = cnt
                reconstructed_q[pos_idx] = color_val
                observed_mask[pos_idx] = True

    unobserved = int(np.sum(~observed_mask))
    reconstructed = _scale_to_uint8(reconstructed_q.reshape(state.size, state.size), state.bit_depth)

    stats = {
        "shots": float(shots),
        "unobserved_pixels": float(unobserved),
        "observed_ratio": float((n_pos - unobserved) / n_pos),
        "avg_shots_per_pixel": float(shots / n_pos),
    }
    return reconstructed, stats


def neqr_qubit_count(image_size: int, bit_depth: int = 8) -> int:
    """Return total NEQR qubits required for an ``image_size x image_size`` image."""
    n = int(round(math.log2(image_size)))
    return 2 * n + bit_depth
