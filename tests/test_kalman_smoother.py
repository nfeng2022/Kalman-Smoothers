"""Unit tests for Unscented Kalman Filter (UKF) and RTS Smoother (UKS)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import kalman_smoother as ks


def test_sigma_point_weights_sum_to_one() -> None:
    sm = ks.ut_kalman_smoother(Nt=10, dt=0.02, r=3.0, x0_true=np.zeros(3), P0=np.eye(3), ny=1)
    pts, wm, wc = sm.ut_cubature_rule(3, np.zeros(3), np.eye(3))
    assert len(pts) == 7
    assert np.isclose(sum(wm), 1.0, atol=1e-12)


def test_uks_outperforms_ukf_on_sdof_dynamics() -> None:
    rng = np.random.default_rng(42)
    Nt, dt, r = 250, 0.02, 3.0
    x0 = np.array([0.0, 0.0, 5.0 * np.sqrt(2.0) / 13.5])
    P0 = np.diag([3.0, 3.0, 3.0])

    sm = ks.ut_kalman_smoother(Nt, dt, r, x0, P0, ny=1)
    truth = np.zeros((3, Nt + 1))
    truth[:, 0] = x0
    for i in range(Nt):
        mu_f = 10.0 * np.sin(10.0 * (i + 1) * dt + 0.25 * np.pi)
        std_f = 0.2 * abs(np.sin(10.0 * (i + 1) * dt + 0.25 * np.pi))
        fk = rng.normal(mu_f, std_f)
        truth[:, i + 1] = sm.forward_model(np.concatenate([truth[:, i], [fk]]))

    _, filt, mu_Nt, P_Nt = sm.ut_kalman_filter(truth, seed=99)
    smooth, _, P_Nt_s = sm.ut_kalman_smoother(mu_Nt, P_Nt)

    for idx in range(3):
        rmse_f = np.sqrt(np.mean((filt[idx] - truth[idx]) ** 2))
        rmse_s = np.sqrt(np.mean((smooth[idx] - truth[idx]) ** 2))
        assert rmse_s < rmse_f, f"State {idx}: UKS RMSE ({rmse_s:.4f}) not lower than UKF ({rmse_f:.4f})"

    # Smoothed posterior variance should be <= filtered posterior variance
    for Pf, Ps in zip(P_Nt, P_Nt_s):
        assert np.all(np.diag(Ps) <= np.diag(Pf) + 1e-8)
