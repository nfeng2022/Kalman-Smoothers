# Unscented Kalman Filter & RTS Smoother for Structural Dynamics

[![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/Core-NumPy%20%2B%20Matplotlib-0F766E)](#installation--quick-start)
[![Methods](https://img.shields.io/badge/Bayesian%20Smoothing-UKF%20%7C%20UKS%20(RTS)-1E3A5F)](#mathematical-formulation)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

A clean, from-scratch Python implementation of the **Unscented Kalman Filter (UKF)** and **Rauch-Tung-Striebel Unscented Kalman Smoother (UKS)** applied to **stochastic structural dynamics** — reconstructing full displacement, velocity, and acceleration time histories (with $`\pm 2\sigma`$ posterior uncertainty bands) of a damped single-degree-of-freedom (SDOF) oscillator from **noisy accelerometer-only measurements**.

*(Looking for Linear KF and Extended KF benchmarks? See the companion repository [Kalman-Filters](https://github.com/nfeng2022/Kalman-Filters).)*

---

## Table of Contents

1. [Mathematical Formulation](#mathematical-formulation)
   - [Stochastic SDOF Structural System & Newmark-β State Space](#stochastic-sdof-structural-system--newmark-β-state-space)
   - [Unscented Transform, Forward UKF & Backward RTS Smoother](#unscented-transform-forward-ukf--backward-rts-smoother)
2. [Benchmark Results: UKF vs. UKS](#benchmark-results-ukf-vs-uks)
3. [Installation & Quick Start](#installation--quick-start)
4. [Repository Structure](#repository-structure)
5. [License](#license)

---

## Mathematical Formulation

### Stochastic SDOF Structural System & Newmark-β State Space

Consider a damped SDOF oscillator over $`t \in [0, 5]\,\mathrm{s}`$ ($`\Delta t = 0.02\,\mathrm{s}`$, $`N_t = 250`$):

$$
m\ddot{u}(t) + c\dot{u}(t) + Eu(t) = f(t), \qquad m = 13.5,\;\; T_n = 0.5\,\mathrm{s},\;\; \xi = 0.02 \implies E = 2131.8,\;\; c = 6.8
$$

subjected to a **random harmonic excitation** $`f(t) = a\sin(10t + \pi/4)`$ with uncertain amplitude $`a \sim \mathcal{N}(10,\, 0.04)`$. Discretizing with the unconditionally stable **average-acceleration Newmark-β** scheme ($`\gamma = 1/2, \beta = 1/4`$) yields the discrete state-space transition for $`\mathbf{x}_k = [u_k,\, v_k,\, a_k]^\top`$:

$$
g(\mathbf{x}_{k-1}, f_k) = \frac{f_k - E u_{k-1} - (c + E\Delta t)v_{k-1} - \left(\frac{1}{2}c\Delta t + \frac{1}{4}E\Delta t^2\right)a_{k-1}}{m + \frac{1}{2}c\Delta t + \frac{1}{4}E\Delta t^2}
$$

$$
\mathbf{x}_k = \begin{bmatrix} u_{k-1} + \Delta t\, v_{k-1} + \frac{1}{4}\Delta t^2 (a_{k-1} + g) \\ v_{k-1} + \frac{1}{2}\Delta t (a_{k-1} + g) \\ g \end{bmatrix}, \qquad y_k = a_k + e_k,\;\; e_k \sim \mathcal{N}(0, r)
$$

### Unscented Transform, Forward UKF & Backward RTS Smoother

1. **Sigma-Point Unscented Transform (`ut_cubature_rule`)**: Generates $`2n + 1`$ deterministically weighted sigma points $`\mathcal{X}^{(i)} = \mathbf{m} \pm \sqrt{n + \lambda}\,\mathbf{L}_{:,i}`$ (with $`\mathbf{P} = \mathbf{L}\mathbf{L}^\top`$) to propagate mean, covariance, and cross-covariance $`\mathbf{C}_k`$ without requiring analytical Jacobians.
2. **Forward Pass (`ut_kalman_filter`)**: Recursively computes causal filtered posteriors $`p(\mathbf{x}_k \mid y_{0:k}) = \mathcal{N}(\mathbf{m}_{k \mid k}, \mathbf{P}_{k \mid k})`$ from accelerometer observations $`y_k`$.
3. **Backward RTS Pass (`ut_kalman_smoother`)**: Incorporates all future observations $`y_{k+1:N_t}`$ to compute exact smoothed posteriors $`p(\mathbf{x}_k \mid y_{0:N_t}) = \mathcal{N}(\mathbf{m}_{k \mid N_t}, \mathbf{P}_{k \mid N_t})`$:

   ```math
   \mathbf{G}_k = \mathbf{C}_k \mathbf{P}_{k+1 \mid k}^{-1}, \qquad \mathbf{m}_{k \mid N_t} = \mathbf{m}_{k \mid k} + \mathbf{G}_k(\mathbf{m}_{k+1 \mid N_t} - \mathbf{m}_{k+1 \mid k}), \qquad \mathbf{P}_{k \mid N_t} = \mathbf{P}_{k \mid k} + \mathbf{G}_k(\mathbf{P}_{k+1 \mid N_t} - \mathbf{P}_{k+1 \mid k})\mathbf{G}_k^\top
   ```

---

## Benchmark Results: UKF vs. UKS

Using **noisy acceleration-only measurements** ($`r = 3.0`$), the backward RTS Unscented Smoother cuts estimation RMSE by **38%–61%** across every physical state while strictly shrinking posterior variance ($`\mathrm{diag}(\mathbf{P}_{k \mid N_t}) \le \mathrm{diag}(\mathbf{P}_{k \mid k})`$):

| Structural State | Forward UKF RMSE | Backward UKS (RTS) RMSE | RMSE Reduction |
| :--- | :---: | :---: | :---: |
| **Displacement** $`u(t)`$ | `0.00161` | **`0.00100`** | **`−38.2%`** |
| **Velocity** $`v(t) = \dot{u}(t)`$ | `0.03175` | **`0.01241`** | **`−60.9%`** |
| **Acceleration** $`a(t) = \ddot{u}(t)`$ | `0.25962` | **`0.15729`** | **`−39.4%`** |

![Unscented Kalman Filter vs RTS Smoother SDOF Dynamics Comparison](docs/uks_sdof_summary.png)

---

## Installation & Quick Start

```bash
git clone https://github.com/nfeng2022/Kalman-Smoothers.git
cd Kalman-Smoothers

pip install -r requirements.txt

# Run the SDOF UKF + UKS benchmark
python main_script.py

# Run verification tests (sigma-point weights, UKS < UKF RMSE & variance monotonicity)
pytest -v tests/
```

---

## Repository Structure

```text
Kalman-Smoothers/
├── kalman_smoother.py            # Unscented Transform, Forward UKF & Backward RTS UKS class
├── main_script.py                # SDOF stochastic dynamics benchmark driver
├── docs/
│   ├── uks_sdof_summary.png      # Side-by-side UKF vs. UKS comparison with ±2σ envelopes
│   └── generate_summary_plot.py  # Reproducible figure generator
├── tests/
│   └── test_kalman_smoother.py   # Pytest verification suite
├── results/                      # Individual filtered & smoothed state plots
├── problem_statement/            # Original problem statement references
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).
