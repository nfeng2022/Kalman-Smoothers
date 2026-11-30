"""From-scratch Unscented Kalman Filter (UKF) and RTS Smoother (UKS).

Implements sigma-point Unscented Transform (UT) Bayesian filtering and
Rauch-Tung-Striebel (RTS) backward smoothing for a stochastically forced
single-degree-of-freedom (SDOF) damped structural oscillator discretized via
average-acceleration Newmark-beta time integration.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


class ut_kalman_smoother:
    """Unscented Kalman Filter (UKF) & Rauch-Tung-Striebel Smoother (UKS) for SDOF dynamics."""

    def __init__(self, Nt, dt, r, x0_true, P0, ny):
        self.Nt = Nt
        self.r = float(r)                         # Measurement noise variance (std = sqrt(r))
        self.x0_true = np.asarray(x0_true, dtype=float)
        self.mu0 = self.x0_true.copy()
        self.P0 = np.asarray(P0, dtype=float)
        self.dt = float(dt)
        self.ny = int(ny)

    def ut_cubature_rule(self, n, m, P, alpha=0.5, beta=2, k0=3):
        """Generate 2n + 1 scaled Unscented Transform sigma points and weights."""
        kappa = k0 - n
        lam = alpha**2 * (n + kappa) - n
        sig_pt = [m]
        wm = [lam / (n + lam)]
        wc = [lam / (n + lam) + 1.0 - alpha**2 + beta]
        P_sym = 0.5 * (P + P.T) + 1e-12 * np.eye(n)
        L = np.linalg.cholesky(P_sym)
        scale = np.sqrt(n + lam)
        w_off = 1.0 / (2.0 * (n + lam))
        for i in range(n):
            sig_pt.append(m + scale * L[:, i])
            wm.append(w_off)
            wc.append(w_off)
            sig_pt.append(m - scale * L[:, i])
            wm.append(w_off)
            wc.append(w_off)
        return (sig_pt, wm, wc)

    def forward_model(self, x):
        """Average-acceleration Newmark-beta transition for damped SDOF oscillator."""
        dt = self.dt
        m, c, E = 13.5, 6.8, 2131.8
        g = (
            x[3] - E * x[0] - (c + E * dt) * x[1] - (0.5 * c * dt + 0.25 * E * dt**2) * x[2]
        ) / (m + 0.5 * dt * c + 0.25 * E * dt**2)
        y = np.zeros(3, dtype=float)
        y[0] = x[0] + dt * x[1] + 0.25 * dt**2 * (x[2] + g)
        y[1] = x[1] + 0.5 * dt * (x[2] + g)
        y[2] = g
        return y

    def measure_model(self, x):
        """Accelerometer observation model: measures noisy acceleration a_k = x[2]."""
        return x[2]

    def ut_mu_cov(self, mu0, P0, y_fun, ny):
        """Propagate mean, output covariance, and cross-covariance through `y_fun` via UT."""
        n = mu0.shape[0]
        mu0_vec = np.reshape(mu0, (n, 1))
        sig_pt, wm, wc = self.ut_cubature_rule(n, mu0[:, 0], P0, alpha=0.5, beta=2, k0=3)

        mu_ut = np.zeros(ny, dtype=float)
        ys = []
        for i in range(2 * n + 1):
            yi = y_fun(sig_pt[i])
            ys.append(yi)
            mu_ut = mu_ut + wm[i] * yi
        mu_ut_vec = np.reshape(mu_ut, (ny, 1))

        cov1_ut = np.zeros((ny, ny), dtype=float)
        cov2_ut = np.zeros((n, ny), dtype=float)
        for i in range(2 * n + 1):
            dx = np.reshape(sig_pt[i], (n, 1)) - mu0_vec
            if ny != 1:
                dy = np.reshape(ys[i], (ny, 1)) - mu_ut_vec
                cov1_ut += wc[i] * (dy @ dy.T)
                cov2_ut += wc[i] * (dx @ dy.T)
            else:
                dy = float(ys[i] - mu_ut[0])
                cov1_ut += wc[i] * (dy * dy)
                cov2_ut += wc[i] * (dx * dy)
        return (mu_ut_vec, cov1_ut, cov2_ut)

    def ut_kalman_filter(self, truth_data, seed: int | None = None):
        """Run forward Unscented Kalman Filtering (UKF) from noisy acceleration measurements."""
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        Nt, dt, r, ny = self.Nt, self.dt, self.r, self.ny
        std_r = np.sqrt(r)
        mu0 = np.reshape(self.mu0, (-1, 1))
        P0 = self.P0

        measure_ydata = np.zeros(Nt + 1)
        measure_ydata[0] = self.x0_true[2] + rng.normal(0.0, std_r)
        for i in range(Nt):
            measure_ydata[i + 1] = truth_data[2, i + 1] + rng.normal(0.0, std_r)

        mu_ut, cov1_ut, cov2_ut = self.ut_mu_cov(mu0, P0, self.measure_model, ny)
        S0 = cov1_ut + r
        K0 = cov2_ut / S0
        m_k0 = mu0 + K0 * (measure_ydata[0] - mu_ut)
        P_k0 = P0 - (K0 @ S0) @ K0.T
        P_k0 = 0.5 * (P_k0 + P_k0.T)

        mu_Nt = [m_k0[:, 0]]
        P_Nt = [P_k0]

        for i in range(Nt):
            t_next = (i + 1) * dt
            m_f = 10.0 * np.sin(10.0 * t_next + 0.25 * np.pi)
            var_f = max(0.04 * np.sin(10.0 * t_next + 0.25 * np.pi) ** 2, 1e-10)

            m_aug = np.vstack((m_k0, np.array([[m_f]])))
            P_aug = np.zeros((P_k0.shape[0] + 1, P_k0.shape[1] + 1))
            P_aug[:-1, :-1] = P_k0
            P_aug[-1, -1] = var_f

            m_km, P_km, _ = self.ut_mu_cov(m_aug, P_aug, self.forward_model, m_k0.shape[0])

            mu_y, S_y, C_xy = self.ut_mu_cov(m_km, P_km, self.measure_model, ny)
            S_y = S_y + r
            K_k = C_xy / S_y
            m_k1 = m_km + K_k * (measure_ydata[i + 1] - mu_y)
            P_k1 = P_km - (K_k @ S_y) @ K_k.T
            P_k1 = 0.5 * (P_k1 + P_k1.T)

            mu_Nt.append(m_k1[:, 0])
            P_Nt.append(P_k1)
            m_k0, P_k0 = m_k1, P_k1

        return (measure_ydata, np.array(mu_Nt).T, mu_Nt, P_Nt)

    def ut_kalman_smoother(self, mu_Nt, P_Nt):
        """Run backward Rauch-Tung-Striebel Unscented Kalman Smoothing (UKS)."""
        Nt, dt = self.Nt, self.dt
        mu_Nt_s = [mu_Nt[-1]]
        P_Nt_s = [P_Nt[-1]]

        for i in range(Nt, 0, -1):
            t_cur = i * dt
            m_f = 10.0 * np.sin(10.0 * t_cur + 0.25 * np.pi)
            var_f = max(0.04 * np.sin(10.0 * t_cur + 0.25 * np.pi) ** 2, 1e-10)

            mu0 = np.reshape(mu_Nt[i - 1], (-1, 1))
            m_aug = np.vstack((mu0, np.array([[m_f]])))
            P_aug = np.zeros((P_Nt[i - 1].shape[0] + 1, P_Nt[i - 1].shape[1] + 1))
            P_aug[:-1, :-1] = P_Nt[i - 1]
            P_aug[-1, -1] = var_f

            mu_ut, P_km, cov2_ut = self.ut_mu_cov(m_aug, P_aug, self.forward_model, mu_Nt[i - 1].shape[0])
            m_km = mu_ut[:, 0]

            C_k = cov2_ut[:-1, :]
            G_k = C_k @ np.linalg.inv(P_km)
            m_ks = mu_Nt[i - 1] + G_k @ (mu_Nt_s[-1] - m_km)
            P_ks = P_Nt[i - 1] + G_k @ (P_Nt_s[-1] - P_km) @ G_k.T
            P_ks = 0.5 * (P_ks + P_ks.T)

            mu_Nt_s.append(m_ks)
            P_Nt_s.append(P_ks)

        mu_Nt_s.reverse()
        P_Nt_s.reverse()
        return (np.array(mu_Nt_s).T, mu_Nt_s, P_Nt_s)

    def filtering_plotting(self, t_axis, kalman_update, truth_data):
        for idx, title in [(0, r"Displacement $u_k$"), (1, r"Velocity $v_k$"), (2, r"Acceleration $a_k$")]:
            plt.figure()
            plt.plot(t_axis, truth_data[idx, :], linewidth=2, label="Truth")
            plt.plot(t_axis, kalman_update[idx, :], linewidth=2, label="UKF Filtered")
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.legend()
            plt.title(title, fontsize=14)

    def smoothing_plotting(self, t_axis, kalman_update, kalman_smooth_update, truth_data):
        for idx, title in [(0, r"Displacement $u_k$"), (1, r"Velocity $v_k$"), (2, r"Acceleration $a_k$")]:
            plt.figure()
            plt.plot(t_axis, truth_data[idx, :], linewidth=2, label="Truth")
            plt.plot(t_axis, kalman_smooth_update[idx, :], linewidth=2, label="UKS Smoothed")
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.legend()
            plt.title(title, fontsize=14)
