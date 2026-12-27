"""Unit tests verifying exactness of FRQI, NEQR, quantum operations, and metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.frqi import (
    angles_to_pixels,
    encode_frqi,
    frqi_qubit_count,
    measure_frqi,
    pixels_to_angles,
    reconstruct_frqi_exact,
)
from src.image_utils import compute_metrics, compute_psnr, generate_sample_image, quantize_image
from src.neqr import (
    encode_neqr,
    measure_neqr,
    neqr_qubit_count,
    reconstruct_neqr_exact,
)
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


def test_angle_roundtrip():
    img = np.arange(0, 256, dtype=np.uint8).reshape(16, 16)
    rec = angles_to_pixels(pixels_to_angles(img))
    assert np.array_equal(img, rec)


def test_frqi_exact_roundtrip_and_norm():
    img = generate_sample_image("Concentric rings", 8)
    state = encode_frqi(img)
    assert state.n_qubits == frqi_qubit_count(8) == 7
    assert math.isclose(state.norm, 1.0, abs_tol=1e-12)
    rec = reconstruct_frqi_exact(state)
    assert np.array_equal(img, rec)


def test_frqi_measurement_converges():
    img = generate_sample_image("Checkerboard", 4)
    state = encode_frqi(img)
    rec_low, _ = measure_frqi(state, shots=128, seed=1)
    rec_high, stats_high = measure_frqi(state, shots=16384, seed=1)
    mse_low = compute_metrics(img, rec_low)["mse"]
    mse_high = compute_metrics(img, rec_high)["mse"]
    assert stats_high["unobserved_pixels"] == 0
    assert mse_high < 10.0
    assert mse_high <= mse_low


def test_neqr_exact_roundtrip_and_norm():
    img = generate_sample_image("Asymmetric L", 8)
    state = encode_neqr(img, bit_depth=8)
    assert state.n_qubits == neqr_qubit_count(8, 8) == 14
    assert math.isclose(state.norm, 1.0, abs_tol=1e-12)
    rec = reconstruct_neqr_exact(state)
    assert np.array_equal(img, rec)
    assert math.isinf(compute_psnr(img, rec))


def test_neqr_quantized_bit_depth():
    img = generate_sample_image("Diagonal gradient", 4)
    state = encode_neqr(img, bit_depth=4)
    assert state.n_qubits == 8
    assert np.array_equal(reconstruct_neqr_exact(state), quantize_image(img, 4))


def test_neqr_lossless_measurement_once_observed():
    img = generate_sample_image("Cross", 4)
    state = encode_neqr(img, bit_depth=8)
    rec, stats = measure_neqr(state, shots=4096, seed=7)
    assert stats["unobserved_pixels"] == 0
    assert np.array_equal(img, rec)


def test_frqi_unitary_operations():
    img = generate_sample_image("Asymmetric L", 4)
    state = encode_frqi(img)

    neg = frqi_color_negation(state)
    assert math.isclose(neg.norm, 1.0, abs_tol=1e-12)
    assert np.array_equal(reconstruct_frqi_exact(neg), 255 - img)

    hflip = frqi_horizontal_flip(state)
    assert math.isclose(hflip.norm, 1.0, abs_tol=1e-12)
    assert np.array_equal(reconstruct_frqi_exact(hflip), np.fliplr(img))

    vflip = frqi_vertical_flip(state)
    assert math.isclose(vflip.norm, 1.0, abs_tol=1e-12)
    assert np.array_equal(reconstruct_frqi_exact(vflip), np.flipud(img))

    trans = frqi_transpose(state)
    assert math.isclose(trans.norm, 1.0, abs_tol=1e-12)
    assert np.array_equal(reconstruct_frqi_exact(trans), img.T)

    bright = frqi_brightness_shift(state, 32)
    assert math.isclose(bright.norm, 1.0, abs_tol=1e-12)
    assert float(np.mean(reconstruct_frqi_exact(bright))) > float(np.mean(img))


def test_neqr_operations():
    img = generate_sample_image("Asymmetric L", 4)
    state = encode_neqr(img, bit_depth=8)

    assert np.array_equal(reconstruct_neqr_exact(neqr_color_negation(state)), 255 - img)
    assert np.array_equal(reconstruct_neqr_exact(neqr_horizontal_flip(state)), np.fliplr(img))
    assert np.array_equal(reconstruct_neqr_exact(neqr_vertical_flip(state)), np.flipud(img))
    assert np.array_equal(reconstruct_neqr_exact(neqr_transpose(state)), img.T)

    shifted = neqr_modular_brightness_shift(state, 20)
    assert math.isclose(shifted.norm, 1.0, abs_tol=1e-12)
    expected = ((img.astype(np.int32) + 20) % 256).astype(np.uint8)
    assert np.array_equal(reconstruct_neqr_exact(shifted), expected)

    thresh = neqr_threshold(state, 128)
    assert math.isclose(thresh.norm, 1.0, abs_tol=1e-12)
    assert set(np.unique(reconstruct_neqr_exact(thresh))).issubset({0, 255})


def test_hybrid_sobel_edges():
    img = generate_sample_image("Cross", 8)
    edges = hybrid_sobel_edges(img)
    assert edges.shape == img.shape
    assert edges.dtype == np.uint8
    assert edges.max() == 255


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        encode_frqi(np.zeros((3, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        encode_neqr(np.zeros((4, 4), dtype=np.uint8), bit_depth=9)
