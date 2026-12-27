"""Exact statevector simulation of FRQI (Flexible Representation of Quantum Images).

Reference:
    Le, P. Q., Dong, F., & Hirota, K. (2011).
    "A flexible representation of quantum images for polynomial preparation,
    image compression, and processing operations." Quantum Information Processing, 10, 63-84.

Mathematical definition for a 2^n x 2^n grayscale image:
    |I(theta)> = (1 / 2^n) * sum_{i=0}^{2^{2n}-1} (cos(theta_i)|0> + sin(theta_i)|1>) (x) |i>
where theta_i = (pi / 2) * (pixel_i / 255) in [0, pi / 2].

Statevector memory layout:
    Length = 2^(2n + 1).
    Basis index = c * (2^(2n)) + i, where c in {0, 1} is the color qubit
    and i = y * 2^n + x is the flattened position index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .image_utils import is_power_of_two


@dataclass
class FRQIGate:
    """Symbolic representation of a gate in an FRQI circuit."""

    name: str
    targets: Tuple[int, ...]
    controls: Tuple[int, ...] = ()
    control_pattern: Optional[str] = None
    angle: Optional[float] = None
    label: str = ""


@dataclass
class FRQIState:
    """Container holding an exact FRQI quantum image statevector and metadata."""

    size: int
    n_pos_axis: int
    n_pos_qubits: int
    n_color_qubits: int
    n_qubits: int
    angles: np.ndarray          # shape (size, size) in [0, pi/2]
    statevector: np.ndarray     # complex128, shape (2^(2n+1),)
    gates: List[FRQIGate]

    @property
    def num_positions(self) -> int:
        return self.size * self.size

    @property
    def gate_count(self) -> int:
        return len(self.gates)

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.statevector))

    def probabilities(self) -> np.ndarray:
        """Return measurement probability array of shape ``(2^(2n+1),)``."""
        return np.abs(self.statevector) ** 2

    def pixel_probabilities(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(P(c=0, i), P(c=1, i))`` reshaped to ``(size, size)``."""
        probs = self.probabilities()
        n_pos = self.num_positions
        p0 = probs[:n_pos].reshape(self.size, self.size)
        p1 = probs[n_pos:].reshape(self.size, self.size)
        return p0, p1


def pixels_to_angles(image: np.ndarray) -> np.ndarray:
    """Map uint8 pixel intensities in ``[0, 255]`` to FRQI angles in ``[0, pi/2]``."""
    return (image.astype(np.float64) / 255.0) * (math.pi / 2.0)


def angles_to_pixels(angles: np.ndarray) -> np.ndarray:
    """Map FRQI angles in ``[0, pi/2]`` back to pixel intensities in ``[0, 255]``."""
    clipped = np.clip(angles, 0.0, math.pi / 2.0)
    return np.clip(np.round((clipped / (math.pi / 2.0)) * 255.0), 0, 255).astype(np.uint8)


def _apply_ry_to_position(statevector: np.ndarray, pos_index: int, num_positions: int, ry_angle: float) -> None:
    """Apply multi-controlled R_y(ry_angle) targeting the color qubit for position ``pos_index``."""
    c = math.cos(ry_angle / 2.0)
    s = math.sin(ry_angle / 2.0)
    a0 = statevector[pos_index]
    a1 = statevector[num_positions + pos_index]
    statevector[pos_index] = c * a0 - s * a1
    statevector[num_positions + pos_index] = s * a0 + c * a1


def encode_frqi(image: np.ndarray, record_gates: bool = True) -> FRQIState:
    """Encode a square grayscale image (2^n x 2^n) into an exact FRQI statevector."""
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"FRQI expects a square 2D image, got shape {image.shape}.")
    size = image.shape[0]
    if not is_power_of_two(size):
        raise ValueError(f"FRQI image dimension must be a power of two, got {size}.")

    n_axis = int(round(math.log2(size)))
    n_pos_qubits = 2 * n_axis
    n_color_qubits = 1
    n_qubits = n_pos_qubits + n_color_qubits
    num_positions = size * size

    angles = pixels_to_angles(image)
    flat_angles = angles.ravel()

    # Step 1: Initialize |0>^(2n+1) and apply H^(x 2n) on position qubits.
    statevector = np.zeros(2 * num_positions, dtype=np.complex128)
    statevector[:num_positions] = 1.0 / math.sqrt(num_positions)

    gates: List[FRQIGate] = []
    if record_gates:
        for q in range(n_pos_qubits):
            gates.append(FRQIGate(name="H", targets=(q,), label="H"))

    # Step 2: Apply multi-controlled R_y(2 * theta_i) targeting color qubit n_pos_qubits.
    color_q = n_pos_qubits
    for idx, theta in enumerate(flat_angles):
        if theta != 0.0:
            _apply_ry_to_position(statevector, idx, num_positions, 2.0 * float(theta))
            if record_gates:
                pattern = format(idx, f"0{n_pos_qubits}b") if n_pos_qubits > 0 else ""
                gates.append(
                    FRQIGate(
                        name="MCRy",
                        targets=(color_q,),
                        controls=tuple(range(n_pos_qubits)),
                        control_pattern=pattern,
                        angle=2.0 * float(theta),
                        label=f"Ry({2.0 * float(theta):.2f})",
                    )
                )

    return FRQIState(
        size=size,
        n_pos_axis=n_axis,
        n_pos_qubits=n_pos_qubits,
        n_color_qubits=n_color_qubits,
        n_qubits=n_qubits,
        angles=angles,
        statevector=statevector,
        gates=gates,
    )


def reconstruct_frqi_exact(state: FRQIState) -> np.ndarray:
    """Decode the exact theoretical image from FRQI amplitudes (infinite shots limit)."""
    p0, p1 = state.pixel_probabilities()
    total = p0 + p1
    ratio = np.where(total > 0, np.clip(p1 / np.maximum(total, 1e-15), 0.0, 1.0), 0.0)
    angles = np.arcsin(np.sqrt(ratio))
    return angles_to_pixels(angles)


def measure_frqi(
    state: FRQIState,
    shots: int = 4096,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Simulate projective computational-basis measurements on an FRQI state.

    Returns
    -------
    reconstructed: np.ndarray
        Reconstructed ``uint8`` image of shape ``(size, size)``.
    stats: dict
        Sampling diagnostics (unobserved pixels, total shots, average shots per pixel).
    """
    if shots <= 0:
        raise ValueError("shots must be a positive integer.")

    rng = np.random.default_rng(seed)
    probs = state.probabilities()
    probs = probs / np.sum(probs)

    counts = rng.multinomial(shots, probs)
    n_pos = state.num_positions
    n0 = counts[:n_pos]
    n1 = counts[n_pos:]
    pixel_totals = n0 + n1

    unobserved = int(np.sum(pixel_totals == 0))
    ratio = np.where(pixel_totals > 0, n1 / np.maximum(pixel_totals, 1), 0.0)
    est_angles = np.arcsin(np.sqrt(np.clip(ratio, 0.0, 1.0)))
    reconstructed = angles_to_pixels(est_angles.reshape(state.size, state.size))

    stats = {
        "shots": float(shots),
        "unobserved_pixels": float(unobserved),
        "observed_ratio": float((n_pos - unobserved) / n_pos),
        "avg_shots_per_pixel": float(shots / n_pos),
    }
    return reconstructed, stats


def frqi_qubit_count(image_size: int) -> int:
    """Return total FRQI qubits required for an ``image_size x image_size`` image."""
    n = int(round(math.log2(image_size)))
    return 2 * n + 1
