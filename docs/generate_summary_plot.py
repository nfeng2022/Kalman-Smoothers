"""Generate publication-grade UKF vs. UKS comparison figure for README.md."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import kalman_smoother as ks


def main() -> None:
    rng = np.random.default_rng(42)
    Nt, dt, r = 250, 0.02, 3.0
    t_axis = np.arange(Nt + 1) * dt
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

    meas, filt, mu_Nt, P_Nt = sm.ut_kalman_filter(truth, seed=99)
    smooth, _, P_Nt_s = sm.ut_kalman_smoother(mu_Nt, P_Nt)

    std_f = np.array([np.sqrt(np.maximum(np.diag(P), 0.0)) for P in P_Nt]).T
    std_s = np.array([np.sqrt(np.maximum(np.diag(P), 0.0)) for P in P_Nt_s]).T

    fig, axes = plt.subplots(3, 2, figsize=(13.2, 8.4), dpi=220, facecolor="white", sharex=True)
    fig.suptitle(
        "Stochastic SDOF Oscillator — Unscented Kalman Filter (UKF) vs. RTS Smoother (UKS)",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.98,
    )

    state_meta = [
        (0, r"Displacement $u(t)$", "#1D4ED8"),
        (1, r"Velocity $v(t) = \dot{u}(t)$", "#0F766E"),
        (2, r"Acceleration $a(t) = \ddot{u}(t)$", "#B91C1C"),
    ]

    for row, (idx, ylabel, col) in enumerate(state_meta):
        rmse_f = float(np.sqrt(np.mean((filt[idx] - truth[idx]) ** 2)))
        rmse_s = float(np.sqrt(np.mean((smooth[idx] - truth[idx]) ** 2)))
        improv = 100.0 * (1.0 - rmse_s / rmse_f)
        print(f"State {idx}: UKF RMSE = {rmse_f:.5f} | UKS RMSE = {rmse_s:.5f} | Reduction = {improv:.1f}%")

        # Left: UKF Filtered
        ax_l = axes[row, 0]
        ax_l.fill_between(t_axis, filt[idx] - 2 * std_f[idx], filt[idx] + 2 * std_f[idx], color=col, alpha=0.15, label=r"UKF $\pm 2\sigma$")
        if idx == 2:
            ax_l.scatter(t_axis, meas, s=8, alpha=0.28, color="#94A3B8", label="Noisy accel. obs.")
        ax_l.plot(t_axis, truth[idx], color="#0F172A", lw=1.8, label="Ground truth")
        ax_l.plot(t_axis, filt[idx], "--", color=col, lw=1.8, label=f"UKF (RMSE = {rmse_f:.4f})")
        ax_l.set_ylabel(ylabel, fontsize=9.8, fontweight="bold")
        ax_l.grid(True, ls=":", alpha=0.55)
        ax_l.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        if row == 0:
            ax_l.set_title("Forward Unscented Kalman Filter (UKF)", fontsize=10.8, fontweight="bold", color="#1E3A5F", pad=6)

        # Right: UKS Smoothed
        ax_r = axes[row, 1]
        ax_r.fill_between(t_axis, smooth[idx] - 2 * std_s[idx], smooth[idx] + 2 * std_s[idx], color=col, alpha=0.18, label=r"UKS $\pm 2\sigma$")
        ax_r.plot(t_axis, truth[idx], color="#0F172A", lw=1.8, label="Ground truth")
        ax_r.plot(t_axis, smooth[idx], "--", color=col, lw=1.8, label=f"UKS (RMSE = {rmse_s:.4f}, -{improv:.1f}%)")
        ax_r.grid(True, ls=":", alpha=0.55)
        ax_r.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        if row == 0:
            ax_r.set_title("Backward RTS Unscented Kalman Smoother (UKS)", fontsize=10.8, fontweight="bold", color="#1E3A5F", pad=6)

        # Match y-limits across left and right for fair visual comparison (ignore raw outlier noise on accel)
        y_lo = min(truth[idx].min(), filt[idx].min(), smooth[idx].min())
        y_hi = max(truth[idx].max(), filt[idx].max(), smooth[idx].max())
        pad = 0.25 * (y_hi - y_lo)
        ax_l.set_ylim(y_lo - pad, y_hi + pad)
        ax_r.set_ylim(y_lo - pad, y_hi + pad)

    axes[2, 0].set_xlabel("Time $t$ (s)", fontsize=9.8, fontweight="bold")
    axes[2, 1].set_xlabel("Time $t$ (s)", fontsize=9.8, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = REPO_ROOT / "docs" / "uks_sdof_summary.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
