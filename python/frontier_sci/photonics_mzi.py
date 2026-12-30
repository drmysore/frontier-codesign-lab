"""Silicon photonics MZI mesh (Clements decomposition / unitary verification)
and thermal crosstalk + insertion-loss failure probe.
"""

from __future__ import annotations

import cmath
import math
import random
from typing import List

MatC = List[List[complex]]


def _mat_mul(a: MatC, b: MatC) -> MatC:
    n = len(a)
    return [
        [sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def _frobenius_diff(a: MatC, b: MatC) -> float:
    return math.sqrt(
        sum(abs(a[i][j] - b[i][j]) ** 2 for i in range(len(a)) for j in range(len(a)))
    )


def _eye(n: int) -> MatC:
    return [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]


def mzi_2x2(theta: float, phi: float, loss_lin: float = 1.0) -> MatC:
    """Balanced MZI transfer matrix with input phase shifter phi (Clements/Reck unitary)."""
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    ep = cmath.exp(1j * phi)
    return [
        [loss_lin * ep * c, -loss_lin * ep * s],
        [loss_lin * s, loss_lin * c],
    ]


def _embed_t_inv(n: int, m: int, theta: float, phi: float) -> MatC:
    """Embed inverse of T_{m,m+1}(theta, phi) in N x N."""
    g = mzi_2x2(theta, phi, 1.0)
    mat = _eye(n)
    mat[m][m] = g[0][0].conjugate()
    mat[m][m + 1] = g[1][0].conjugate()
    mat[m + 1][m] = g[0][1].conjugate()
    mat[m + 1][m + 1] = g[1][1].conjugate()
    return mat


def random_unitary(n: int, seed: int = 2026) -> MatC:
    """QR-orthogonalized Haar-like complex unitary via Gram-Schmidt."""
    rng = random.Random(seed)
    cols = [[complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)] for _ in range(n)]
    q: List[List[complex]] = []
    for v in cols:
        u = v[:]
        for qj in q:
            dot = sum(qj[k].conjugate() * u[k] for k in range(n))
            u = [u[k] - dot * qj[k] for k in range(n)]
        norm = math.sqrt(sum(abs(x) ** 2 for x in u))
        q.append([x / norm for x in u])
    return [[q[j][i] for j in range(n)] for i in range(n)]


def decompose_triangular_mzi(u_target: MatC) -> tuple[list[tuple[int, float, float]], list[complex]]:
    """Exact Reck-style triangular MZI Givens factorization U = D * prod T_{m,m+1}(theta, phi)."""
    n = len(u_target)
    w = [row[:] for row in u_target]
    gates_rev: list[tuple[int, float, float]] = []

    for col in range(n - 1):
        for row in range(n - 1, col, -1):
            a = w[row - 1][col]
            b = w[row][col]
            if abs(b) < 1e-15:
                theta, phi = 0.0, 0.0
            else:
                theta = 2.0 * math.atan2(abs(b), abs(a))
                phi = cmath.phase(a) - cmath.phase(b)
            # Build exact unitary 2x2 g so g^\dagger nulls b
            g = mzi_2x2(theta, phi, 1.0)
            # Left-multiply rows row-1, row by g^\dagger
            for k in range(n):
                x, y = w[row - 1][k], w[row][k]
                w[row - 1][k] = g[0][0].conjugate() * x + g[1][0].conjugate() * y
                w[row][k] = g[0][1].conjugate() * x + g[1][1].conjugate() * y
            gates_rev.append((row - 1, theta, phi))

    diag = [w[i][i] for i in range(n)]
    gates = list(reversed(gates_rev))
    return gates, diag


def reconstruct_mesh(n: int, gates: list[tuple[int, float, float]], diag: list[complex], phase_noise: float = 0.0, loss_db: float = 0.0, seed: int = 7) -> MatC:
    rng = random.Random(seed)
    loss_lin = 10.0 ** (-loss_db / 20.0)
    u = _eye(n)
    for i in range(n):
        u[i][i] = diag[i]
    for m, theta, phi in gates:
        th = theta + (rng.gauss(0.0, phase_noise) if phase_noise > 0.0 else 0.0)
        ph = phi + (rng.gauss(0.0, phase_noise) if phase_noise > 0.0 else 0.0)
        g = mzi_2x2(th, ph, loss_lin)
        # Left-multiply rows m, m+1 by g (since U = G_1 * ... * G_k * D).
        for c in range(n):
            x, y = u[m][c], u[m + 1][c]
            u[m][c] = g[0][0] * x + g[0][1] * y
            u[m + 1][c] = g[1][0] * x + g[1][1] * y
    return u


def _fidelity(u_ideal: MatC, u_actual: MatC) -> float:
    n = len(u_ideal)
    tr = sum(u_ideal[i][j].conjugate() * u_actual[i][j] for i in range(n) for j in range(n))
    return (abs(tr) / n) ** 2


def run_photonics_benchmark(n: int = 4) -> dict:
    u_target = random_unitary(n, seed=2026)
    gates, diag = decompose_triangular_mzi(u_target)
    u_ideal = reconstruct_mesh(n, gates, diag, phase_noise=0.0, loss_db=0.0)
    u_noisy = reconstruct_mesh(n, gates, diag, phase_noise=0.08, loss_db=0.25)

    return {
        "ports": n,
        "num_mzis": len(gates),
        "ideal_frobenius_error": round(_frobenius_diff(u_target, u_ideal), 14),
        "ideal_fidelity": round(_fidelity(u_target, u_ideal), 12),
        "noisy_crosstalk_loss_fidelity": round(_fidelity(u_target, u_noisy), 4),
    }
