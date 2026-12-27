# Quantum Image Processing (FRQI & NEQR)

An interactive quantum image processing workbench built with **Python**, **NumPy/SciPy**, **Matplotlib**, and **Streamlit**. It provides exact complex statevector simulation of **FRQI** (Flexible Representation of Quantum Images) and **NEQR** (Novel Enhanced Quantum Representation), unitary quantum image transformations, publication-quality circuit diagram rendering, measurement shot-noise benchmarking, and an optional **Qiskit** circuit builder bridge.

![FRQI vs NEQR reconstruction under finite measurement shots](assets/results/encoding_comparison.png)

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Quantum Computing Concepts Used](#quantum-computing-concepts-used)
- [FRQI and NEQR Explanations](#frqi-and-neqr-explanations)
- [Architecture](#architecture)
- [Installation Instructions](#installation-instructions)
- [Execution Instructions](#execution-instructions)
- [Visual Demonstrations & Circuit Diagrams](#visual-demonstrations--circuit-diagrams)
- [Experimental Results](#experimental-results)
- [Limitations](#limitations)
- [References](#references)

## Project Overview

This repository demonstrates how digital grayscale images can be encoded into quantum states, transformed using quantum logic gates applied directly to the complex statevector, measured under finite shot budgets, and evaluated quantitatively against the original image using **MSE**, **MAE**, **PSNR**, and **SSIM**.

Key capabilities:

- **Exact statevector encoders** for both FRQI (`2n + 1` qubits) and NEQR (`2n + q` qubits, selectable `q ∈ {2, 4, 6, 8}` bit depth).
- **Projective measurement simulation** using multinomial sampling from Born-rule probabilities to quantify shot noise and unobserved pixels.
- **Quantum image operations** applied directly on statevectors: color negation (`X`), horizontal flip (`X` on column qubits), vertical flip (`X` on row qubits), transpose (`SWAP`), brightness shift, NEQR binary threshold projection, and a clearly labeled hybrid Sobel edge filter.
- **Built-in circuit renderer** producing FRQI and NEQR gate diagrams without external LaTeX dependencies.
- **Interactive Streamlit dashboard** for exploring encodings, operations, circuit diagrams, qubit scaling, and live shot-noise convergence experiments.
- **Optional Qiskit bridge** (`src/qiskit_bridge.py`) to export genuine `qiskit.QuantumCircuit` objects when `qiskit` is installed.

## Problem Statement

Classical digital images represent a `2^n × 2^n` grayscale matrix with `q`-bit depth using `q · 2^{2n}` bits, growing exponentially with `n`. Quantum image representation schemes seek to compress storage to `O(n)` qubits by leveraging superposition over pixel coordinates, enabling parallel unitary manipulation of the entire image.

However, different quantum encodings make fundamentally different trade-offs across:

1. **Qubit count** (analog amplitude vs. digital basis storage),
2. **Gate complexity** during state preparation,
3. **Readout fidelity** under finite projective measurements, and
4. **Ease of implementing arithmetic and logical image transformations**.

This project implements both **FRQI** and **NEQR** side by side under identical inputs and measurement budgets to make those trade-offs concrete, reproducible, and interactive.

## Quantum Computing Concepts Used

| Concept | Role in this project |
| --- | --- |
| **Superposition (`H^{\otimes 2n}`)** | Prepares a uniform superposition over all `2^{2n}` pixel positions `(y, x)` simultaneously. |
| **Amplitude encoding (`R_y`)** | Encodes continuous grayscale intensity as rotation angle `θ_i ∈ [0, π/2]` in FRQI. |
| **Computational basis encoding** | Encodes exact `q`-bit binary pixel values in orthogonal kets `|C_{YX}⟩` in NEQR. |
| **Multi-controlled gates (`MCR_y`, `MCX`)** | Conditions each pixel's color gate on its exact binary position pattern `|y x⟩` (using open/closed control conventions). |
| **Unitary transformations** | Pauli-`X` (negation, coordinate flips), `SWAP` (image transpose), modular addition on the NEQR color register, preserving `‖|ψ⟩‖₂ = 1`. |
| **Born rule & projective measurement** | Samples basis states with probability `|α_k|²`, simulating finite-shot readout noise and unobserved pixel effects. |

## FRQI and NEQR Explanations

### FRQI — Flexible Representation of Quantum Images

Introduced by Le, Dong & Hirota (2011), FRQI stores a `2^n × 2^n` grayscale image using **`2n + 1` qubits** (`2n` position qubits + `1` color qubit):

$$|I(\theta)\rangle = \frac{1}{2^n} \sum_{i=0}^{2^{2n}-1} \left(\cos\theta_i |0\rangle + \sin\theta_i |1\rangle\right) \otimes |i\rangle$$

where $\theta_i = \frac{\pi}{2} \cdot \frac{p_i}{255} \in [0, \pi/2]$ for 8-bit pixel intensity $p_i$.

- **Preparation:** Apply `H` to all `2n` position qubits, then apply a multi-controlled `R_y(2θ_i)` gate targeting the color qubit for each non-zero pixel `i`.
- **Readout:** Measuring position `i` yields color `|1⟩` with conditional probability $\sin^2(\theta_i)$, so reconstructing pixel intensities requires estimating $\hat{\theta}_i = \arcsin\sqrt{n_{1,i} / (n_{0,i} + n_{1,i})}$ across many repeated shots.

### NEQR — Novel Enhanced Quantum Representation

Introduced by Zhang, Lu, Gao & Wang (2013), NEQR replaces the single analog color qubit with **`q` digital intensity qubits**, requiring **`2n + q` qubits** total:

$$|I\rangle = \frac{1}{2^n} \sum_{Y=0}^{2^n-1} \sum_{X=0}^{2^n-1} \bigotimes_{k=0}^{q-1} |C_{YX}^k\rangle \otimes |YX\rangle, \quad C_{YX} \in [0, 2^q - 1]$$

- **Preparation:** Apply `H` to all `2n` position qubits, then apply multi-controlled `X` (`MCX`) gates to every color qubit `k` where bit `C_{YX}^k = 1`.
- **Readout:** Because intensity values reside in **orthogonal computational basis states**, once a pixel coordinate `|YX⟩` is measured at least once, its quantized intensity is recovered **deterministically and losslessly** (`MSE = 0`, `PSNR = ∞ dB`).

### Side-by-Side Comparison

| Property | FRQI | NEQR |
| --- | --- | --- |
| Qubits (`2^n × 2^n`, 8-bit) | `2n + 1` | `2n + 8` |
| Color encoding | Probability amplitude (continuous angle) | Computational basis (discrete binary) |
| Exact recovery via measurement | Probabilistic (error decreases with shots) | Exact once every pixel is observed |
| Color negation | Single `X` gate on color qubit | `X^{\otimes q}` on color register |
| Coordinate flips / transpose | `X` / `SWAP` on position qubits | `X` / `SWAP` on position qubits |
| Arithmetic operations (shift, add) | Difficult (angle rotations) | Direct binary logic / modular adders |

## Architecture

```text
Quantum_Image_Processing/
├── app.py                          # Interactive Streamlit workbench (5 tabs)
├── requirements.txt                # Runtime & testing dependencies
├── .gitignore                      # Excludes venvs, caches, secrets, large dumps
├── .streamlit/
│   └── config.toml                 # Cohesive light theme configuration
├── src/
│   ├── __init__.py
│   ├── image_utils.py              # Image I/O, resizing, quantization, MSE/MAE/PSNR/SSIM, samples
│   ├── frqi.py                     # Exact FRQI statevector encoder, decoder & shot sampler
│   ├── neqr.py                     # Exact NEQR statevector encoder, decoder & shot sampler
│   ├── quantum_ops.py              # Statevector unitary ops + threshold oracle + hybrid Sobel
│   ├── qiskit_bridge.py            # Optional Qiskit QuantumCircuit builders for FRQI & NEQR
│   ├── circuit_viz.py              # Matplotlib quantum circuit diagram renderer
│   └── experiments.py              # Qubit scaling & shot-noise benchmark runners
├── scripts/
│   └── generate_assets.py          # Reproducible generator for samples, circuits & plots
├── tests/
│   └── test_quantum_image.py       # Unit tests for math exactness & unitary invariants
└── assets/
    ├── sample_images/              # Built-in license-free synthetic PNG images
    ├── circuits/                   # Rendered FRQI & NEQR circuit diagrams
    └── results/                    # Benchmark CSVs and comparison figures
```

```mermaid
flowchart LR
    A["Input Image<br/>(Sample or Upload)"] --> B["Preprocessing<br/>(Grayscale, 2^n × 2^n)"]
    B --> C["FRQI Encoder<br/>(2n + 1 qubits)"]
    B --> D["NEQR Encoder<br/>(2n + q qubits)"]
    C --> E["Unitary Ops<br/>(X, SWAP, Ry)"]
    D --> F["Unitary Ops / Oracle<br/>(X, SWAP, Mod-Add, Threshold)"]
    E --> G["Projective Shot Sampling<br/>& Reconstruction"]
    F --> G
    G --> H["Metrics (MSE, MAE, PSNR, SSIM)<br/>& Streamlit Visualization"]
```

## Installation Instructions

1. **Clone the repository:**

   ```bash
   git clone https://github.com/PoornimaP12/Quantum_Image_Processing.git
   cd Quantum_Image_Processing
   ```

2. **Create and activate a Python virtual environment (Python 3.10+ recommended):**

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   *(Optional)* To also construct `qiskit.QuantumCircuit` objects via `src/qiskit_bridge.py`:

   ```bash
   pip install qiskit qiskit-aer
   ```

## Execution Instructions

### Launch the Streamlit web app

```bash
streamlit run app.py
```

The interactive workbench opens in your browser with five tabs:

1. **Encoding studio** — Compare original, FRQI, and NEQR reconstructions side by side with live MSE/MAE/PSNR/SSIM metrics.
2. **Quantum operations** — Apply negation, flips, transpose, brightness shift, binary threshold, and hybrid Sobel edge detection directly to the quantum statevector.
3. **Circuit diagrams** — Render FRQI and NEQR circuit diagrams for your active image.
4. **Benchmarks & scaling** — Explore logarithmic qubit scaling and run shot-noise convergence experiments.
5. **Theory & math** — Reference equations and comparison summary.

### Run unit tests

```bash
pytest -v
```

### Regenerate sample images, circuit diagrams, and benchmark assets

```bash
python scripts/generate_assets.py
```

## Visual Demonstrations & Circuit Diagrams

### FRQI Encoding Circuit (2×2 Diagonal Gradient)

![FRQI quantum image encoding circuit](assets/circuits/frqi_circuit_2x2.png)

### NEQR Encoding Circuit (2×2 Diagonal Gradient, 4-bit depth)

![NEQR quantum image encoding circuit](assets/circuits/neqr_circuit_2x2.png)

### Quantum Image Operations (8×8 Asymmetric L, NEQR Statevector)

![Quantum image operations demo](assets/results/quantum_operations_demo.png)

## Experimental Results

All benchmarks below are reproducible via `python scripts/generate_assets.py` (CSV outputs saved under `assets/results/`).

### 1. Theoretical Qubit Scaling vs Classical Storage (8-bit Grayscale)

![Quantum vs classical image storage scaling](assets/results/qubit_scaling.png)

| Image size | Pixels | Position qubits (`2n`) | Classical bits | FRQI qubits (`2n+1`) | NEQR qubits (`2n+8`) | Classical / NEQR ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×2 | 4 | 2 | 32 | 3 | 10 | 3.20× |
| 4×4 | 16 | 4 | 128 | 5 | 12 | 10.67× |
| 8×8 | 64 | 6 | 512 | 7 | 14 | 36.57× |
| 16×16 | 256 | 8 | 2,048 | 9 | 16 | 128.00× |
| 32×32 | 1,024 | 10 | 8,192 | 11 | 18 | 455.11× |
| 64×64 | 4,096 | 12 | 32,768 | 13 | 20 | 1,638.40× |
| 128×128 | 16,384 | 14 | 131,072 | 15 | 22 | 5,957.82× |
| 256×256 | 65,536 | 16 | 524,288 | 17 | 24 | 21,845.33× |

### 2. Shot-Noise Convergence (8×8 Concentric Rings, 8-bit Depth)

![Measurement shot-noise convergence](assets/results/shot_noise_convergence.png)

| Shots | FRQI MSE (7q) | FRQI PSNR (dB) | FRQI SSIM | NEQR MSE (14q) | NEQR PSNR (dB) | NEQR SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 5,075.77 | 11.08 | 0.7689 | 3,087.36 | 13.23 | 0.8404 |
| 256 | 1,648.08 | 15.96 | 0.9157 | 915.16 | 18.52 | 0.9448 |
| 512 | 779.72 | 19.21 | 0.9575 | **0.00** | **∞** | **1.0000** |
| 1,024 | 408.33 | 22.02 | 0.9758 | **0.00** | **∞** | **1.0000** |
| 2,048 | 191.20 | 25.32 | 0.9884 | **0.00** | **∞** | **1.0000** |
| 4,096 | 122.70 | 27.24 | 0.9924 | **0.00** | **∞** | **1.0000** |
| 8,192 | 62.58 | 30.17 | 0.9960 | **0.00** | **∞** | **1.0000** |
| 16,384 | 29.95 | 33.37 | 0.9981 | **0.00** | **∞** | **1.0000** |

**Key takeaway:** Once every pixel coordinate has been observed at least once (starting at 512 shots for this 64-pixel image), **NEQR achieves exact lossless recovery (`MSE = 0`, `PSNR = ∞ dB`)**, whereas **FRQI** improves gradually as measurement error decreases roughly inversely with shot count.

### 3. Exact (Infinite-Shot) Round-Trip Verification (8×8 Samples)

| Sample | FRQI qubits | FRQI gates | FRQI exact MSE | NEQR qubits | NEQR gates | NEQR exact MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross | 7 | 70 | 0.0000 | 14 | 218 | 0.0000 |
| Diagonal gradient | 7 | 69 | 0.0000 | 14 | 238 | 0.0000 |
| Checkerboard | 7 | 70 | 0.0000 | 14 | 294 | 0.0000 |
| Concentric rings | 7 | 70 | 0.0000 | 14 | 294 | 0.0000 |
| Asymmetric L | 7 | 70 | 0.0000 | 14 | 270 | 0.0000 |

*(Gate counts reflect abstract H + MCRy / MCX blocks prior to hardware decomposition into native basis gates.)*

## Limitations

- **Classical simulation memory:** Exact statevector simulation stores `2^{2n+1}` complex amplitudes for FRQI and `2^{2n+q}` for NEQR. While qubit count grows logarithmically, simulating high-resolution images classically grows exponentially in memory and CPU time (interactive mode caps resolution at `16×16`).
- **State preparation cost:** Loading an arbitrary classical image into FRQI or NEQR still requires `O(2^{2n})` multi-controlled gates in the worst case, eroding potential speedups unless the image is generated natively by a quantum subroutine.
- **Measurement readout bottleneck:** Extracting a full `2^n × 2^n` classical image requires measuring every pixel position (at least `Ω(2^{2n} log 2^{2n})` shots by the coupon-collector bound for NEQR, and far more for accurate continuous amplitudes in FRQI).
- **Noise-free simulation:** Current simulation uses ideal noiseless statevectors and projective sampling; physical NISQ devices introduce gate errors, readout errors, and decoherence—especially severe for deep decomposed multi-controlled gates.
- **Hybrid edge detection:** The Sobel edge filter in this repository is explicitly implemented as classical post-processing on the reconstructed quantum image rather than a fully unitary quantum edge-detection circuit (such as QSobel/QHED).

## References

1. Le, P. Q., Dong, F., & Hirota, K. (2011). *A flexible representation of quantum images for polynomial preparation, image compression, and processing operations.* Quantum Information Processing, 10, 63–84.
2. Zhang, Y., Lu, K., Gao, Y., & Wang, M. (2013). *NEQR: a novel enhanced quantum representation of digital images.* Quantum Information Processing, 12(8), 2833–2860.
