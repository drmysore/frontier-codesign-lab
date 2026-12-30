"""Scientific ML: Symplectic Stormer-Verlet vs Forward Euler energy conservation on Duffing oscillator."""

from __future__ import annotations

import math


def duffing_energy(q: float, p: float, alpha: float = 1.0, beta: float = 0.5) -> float:
    return 0.5 * p * p + 0.5 * alpha * q * q + 0.25 * beta * (q ** 4)


def duffing_force(q: float, alpha: float = 1.0, beta: float = 0.5) -> float:
    return -alpha * q - beta * (q ** 3)


def run_sciml_benchmark(steps: int = 3000, dt: float = 0.015) -> dict:
    q0, p0 = 1.4, 0.2
    e0 = duffing_energy(q0, p0)

    # Forward Euler (non-symplectic failure mode: secular energy drift)
    qe, pe = q0, p0
    max_drift_euler = 0.0
    euler_overflowed_step = None
    for s in range(steps):
        f = duffing_force(qe)
        qe, pe = qe + dt * pe, pe + dt * f
        if abs(qe) > 1e6 or abs(pe) > 1e6:
            euler_overflowed_step = s + 1
            max_drift_euler = float("inf")
            break
        max_drift_euler = max(max_drift_euler, abs(duffing_energy(qe, pe) - e0))

    # Stormer-Verlet (symplectic: bounded shadow Hamiltonian oscillation)
    qv, pv = q0, p0
    max_drift_verlet = 0.0
    for _ in range(steps):
        p_half = pv + 0.5 * dt * duffing_force(qv)
        qv = qv + dt * p_half
        pv = p_half + 0.5 * dt * duffing_force(qv)
        max_drift_verlet = max(max_drift_verlet, abs(duffing_energy(qv, pv) - e0))

    return {
        "steps": steps,
        "dt": dt,
        "initial_energy": round(e0, 6),
        "euler_overflowed_step": euler_overflowed_step,
        "euler_max_abs_energy_drift": round(max_drift_euler, 4) if math.isfinite(max_drift_euler) else "overflow",
        "verlet_max_abs_energy_drift": round(max_drift_verlet, 6),
        "drift_reduction_factor": round(max_drift_euler / max(max_drift_verlet, 1e-12), 1) if math.isfinite(max_drift_euler) else 1e9,
    }
