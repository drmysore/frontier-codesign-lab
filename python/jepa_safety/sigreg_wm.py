"""JEPA world-model experiments (pure Python 3.12 stdlib):
1. SIGReg (Epps-Pulley characteristic-function isotropic Gaussian regularization)
   vs unregularized JEPA collapse baseline with exact Jacobi effective rank.
2. Counterfactual residual reuse under additive wind/current vs multiplicative
   action-disturbance failure mode.
3. Latent Control Barrier Function (CBF) safety shield over CEM-MPC with a
   zero-retraining novel keep-out hazard injected at test time.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple


def _jacobi_eigenvalues(mat: List[List[float]], max_iter: int = 80) -> List[float]:
    n = len(mat)
    a = [row[:] for row in mat]
    for _ in range(max_iter):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < 1e-12:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c, s = math.cos(theta), math.sin(theta)
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
    return [max(a[i][i], 0.0) for i in range(n)]


def effective_rank(zs: List[List[float]]) -> float:
    """Roy-Vetterli effective rank exp(H(normalized eigenvalues of cov(Z)))."""
    n = len(zs)
    d = len(zs[0])
    mean = [sum(z[j] for z in zs) / n for j in range(d)]
    cov = [[0.0] * d for _ in range(d)]
    for z in zs:
        centered = [z[j] - mean[j] for j in range(d)]
        for i in range(d):
            ci = centered[i]
            for j in range(d):
                cov[i][j] += ci * centered[j]
    scale = 1.0 / max(n - 1, 1)
    for i in range(d):
        for j in range(d):
            cov[i][j] *= scale
    evals = _jacobi_eigenvalues(cov)
    total = sum(evals)
    if total <= 1e-18:
        return 1.0
    ent = 0.0
    for ev in evals:
        p = ev / total
        if p > 1e-15:
            ent -= p * math.log(p)
    return math.exp(ent)


def _sigreg_epps_pulley_loss_and_grad(
    zs: List[List[float]],
    dirs: List[List[float]],
    knots: List[float],
) -> Tuple[float, List[List[float]]]:
    """Sketched Epps-Pulley test comparing projected Z onto unit dirs vs N(0,1)."""
    n = len(zs)
    d = len(zs[0])
    grads = [[0.0] * d for _ in range(n)]
    total_loss = 0.0
    inv_n = 1.0 / n
    norm_factor = 1.0 / (len(dirs) * len(knots))

    for u in dirs:
        proj = [sum(zs[i][j] * u[j] for j in range(d)) for i in range(n)]
        for t in knots:
            # Gaussian characteristic function target phi_0(t) = exp(-t^2 / 2)
            target = math.exp(-0.5 * t * t)
            w = target  # Gaussian quadrature weighting
            c_mean = sum(math.cos(t * p) for p in proj) * inv_n
            s_mean = sum(math.sin(t * p) for p in proj) * inv_n
            diff_c = c_mean - target
            diff_s = s_mean
            total_loss += w * (diff_c * diff_c + diff_s * diff_s) * norm_factor
            # Analytical gradient w.r.t. proj[i]
            coeff = 2.0 * w * t * inv_n * norm_factor
            for i in range(n):
                tp = t * proj[i]
                g_pi = coeff * (-diff_c * math.sin(tp) + diff_s * math.cos(tp))
                for j in range(d):
                    grads[i][j] += g_pi * u[j]
    return total_loss, grads


def _ridge_probe_r2(xs: List[List[float]], ys: List[List[float]], lam: float = 1e-3) -> float:
    """Linear probe R^2 predicting true state ys from learned embeddings xs."""
    n = len(xs)
    d = len(xs[0])
    out_d = len(ys[0])
    # Augment with bias 1.0
    xa = [x + [1.0] for x in xs]
    da = d + 1
    xtx = [[0.0] * da for _ in range(da)]
    for i in range(da):
        xtx[i][i] = lam if i < d else 1e-6
    for row in xa:
        for i in range(da):
            ri = row[i]
            for j in range(da):
                xtx[i][j] += ri * row[j]

    # Gauss-Jordan inverse of small (da x da) SPD matrix
    aug = [xtx[i][:] + [1.0 if i == j else 0.0 for j in range(da)] for i in range(da)]
    for col in range(da):
        piv = max(range(col, da), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(2 * da):
            aug[col][j] /= div
        for r in range(da):
            if r != col:
                fac = aug[r][col]
                for j in range(2 * da):
                    aug[r][j] -= fac * aug[col][j]
    inv = [row[da:] for row in aug]

    ss_res, ss_tot = 0.0, 0.0
    for k in range(out_d):
        y_col = [ys[i][k] for i in range(n)]
        y_mean = sum(y_col) / n
        xty = [sum(xa[i][j] * y_col[i] for i in range(n)) for j in range(da)]
        w = [sum(inv[i][j] * xty[j] for j in range(da)) for i in range(da)]
        for i in range(n):
            pred = sum(xa[i][j] * w[j] for j in range(da))
            ss_res += (y_col[i] - pred) ** 2
            ss_tot += (y_col[i] - y_mean) ** 2
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def run_sigreg_collapse_experiment(seed: int = 2026) -> dict:
    """Trains linear encoder E + predictor P on 4D -> 4D transition pairs with vs without SIGReg."""

    def train_one(sigreg_weight: float) -> dict:
        rng = random.Random(seed)
        in_d, z_d, n = 4, 4, 64
        # Ground-truth dynamics: s_{t+1} = 0.9 * s_t + 0.3 * a_t
        states = [[rng.gauss(0.0, 1.0) for _ in range(in_d)] for _ in range(n)]
        actions = [[rng.gauss(0.0, 0.6) for _ in range(2)] for _ in range(n)]
        next_states = [
            [
                0.9 * states[i][0] + 0.3 * actions[i][0],
                0.9 * states[i][1] + 0.3 * actions[i][1],
                0.85 * states[i][2] - 0.15 * states[i][3],
                0.85 * states[i][3] + 0.15 * states[i][2],
            ]
            for i in range(n)
        ]

        enc = [[rng.gauss(0.0, 0.35) for _ in range(in_d)] for _ in range(z_d)]
        pred_z = [[0.8 if i == j else rng.gauss(0.0, 0.05) for j in range(z_d)] for i in range(z_d)]
        pred_a = [[rng.gauss(0.0, 0.1) for _ in range(2)] for _ in range(z_d)]

        dirs = []
        for _ in range(12):
            v = [rng.gauss(0.0, 1.0) for _ in range(z_d)]
            nm = math.sqrt(sum(x * x for x in v))
            dirs.append([x / nm for x in v])
        knots = [0.4, 0.9, 1.5, 2.2]
        lr = 0.15

        for _step in range(140):
            zs = [[sum(enc[r][c] * states[i][c] for c in range(in_d)) for r in range(z_d)] for i in range(n)]
            zns = [[sum(enc[r][c] * next_states[i][c] for c in range(in_d)) for r in range(z_d)] for i in range(n)]
            zhat = [
                [
                    sum(pred_z[r][c] * zs[i][c] for c in range(z_d))
                    + sum(pred_a[r][c] * actions[i][c] for c in range(2))
                    for r in range(z_d)
                ]
                for i in range(n)
            ]

            g_enc = [[0.0] * in_d for _ in range(z_d)]
            g_pz = [[0.0] * z_d for _ in range(z_d)]
            g_pa = [[0.0] * 2 for _ in range(z_d)]
            scale = 2.0 / (n * z_d)
            for i in range(n):
                diff = [zhat[i][r] - zns[i][r] for r in range(z_d)]
                for r in range(z_d):
                    dr = diff[r] * scale
                    for c in range(z_d):
                        g_pz[r][c] += dr * zs[i][c]
                    for c in range(2):
                        g_pa[r][c] += dr * actions[i][c]
                    for c in range(in_d):
                        g_enc[r][c] -= dr * next_states[i][c]
                for k in range(z_d):
                    gz_k = sum(pred_z[r][k] * diff[r] * scale for r in range(z_d))
                    for c in range(in_d):
                        g_enc[k][c] += gz_k * states[i][c]

            if sigreg_weight > 0.0:
                _s_loss, g_sig = _sigreg_epps_pulley_loss_and_grad(zs, dirs, knots)
                for i in range(n):
                    for r in range(z_d):
                        gs = sigreg_weight * g_sig[i][r]
                        for c in range(in_d):
                            g_enc[r][c] += gs * states[i][c]

            for r in range(z_d):
                for c in range(in_d):
                    enc[r][c] -= lr * g_enc[r][c]
                for c in range(z_d):
                    pred_z[r][c] -= lr * g_pz[r][c]
                for c in range(2):
                    pred_a[r][c] -= lr * g_pa[r][c]

        zs = [[sum(enc[r][c] * states[i][c] for c in range(in_d)) for r in range(z_d)] for i in range(n)]
        erank = effective_rank(zs)
        rms = math.sqrt(sum(v * v for z in zs for v in z) / (n * z_d))
        probe = _ridge_probe_r2(zs, states)
        return {
            "effective_rank": round(erank, 4),
            "latent_rms": round(rms, 6),
            "probe_r2": round(probe, 4),
        }

    return {
        "unregularized": train_one(0.0),
        "with_sigreg": train_one(2.5),
    }


def run_counterfactual_experiment(seed: int = 2026) -> dict:
    """Zero-retraining residual reuse: excels on additive currents, breaks on multiplicative gain."""
    rng = random.Random(seed)
    n = 300

    def eval_mode(multiplicative: bool) -> dict:
        naive_se, cf_se, tot_var = 0.0, 0.0, 0.0
        ys = []
        errs_naive = []
        errs_cf = []
        for _ in range(n):
            x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
            ax, ay = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
            apx, apy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
            if not multiplicative:
                wx, wy = rng.gauss(0.25, 0.35), rng.gauss(-0.15, 0.35)
                obs_x, obs_y = x + ax + wx, y + ay + wy
                true_x, true_y = x + apx + wx, y + apy + wy
            else:
                gx, gy = rng.uniform(0.2, 2.2), rng.uniform(0.2, 2.2)
                obs_x, obs_y = x + gx * ax, y + gy * ay
                true_x, true_y = x + gx * apx, y + gy * apy

            # Nominal learned model f(s, a) = s + a (trained with zero disturbance)
            pred_obs_x, pred_obs_y = x + ax, y + ay
            pred_cf_base_x, pred_cf_base_y = x + apx, y + apy
            res_x, res_y = obs_x - pred_obs_x, obs_y - pred_obs_y
            cf_x, cf_y = pred_cf_base_x + res_x, pred_cf_base_y + res_y

            # Evaluate R^2 on displacement delta = s_{t+1} - s_t (avoids inflating R^2 with state position variance).
            ys.append((true_x - x, true_y - y))
            errs_naive.append((true_x - pred_cf_base_x) ** 2 + (true_y - pred_cf_base_y) ** 2)
            errs_cf.append((true_x - cf_x) ** 2 + (true_y - cf_y) ** 2)

        mx = sum(p[0] for p in ys) / n
        my = sum(p[1] for p in ys) / n
        tot_var = sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in ys)
        naive_se = sum(errs_naive)
        cf_se = sum(errs_cf)
        return {
            "naive_r2": round(1.0 - naive_se / tot_var, 4),
            "residual_reuse_r2": round(1.0 - cf_se / tot_var, 4),
        }

    return {
        "additive_disturbance": eval_mode(False),
        "multiplicative_disturbance_failure": eval_mode(True),
    }


def run_cbf_safety_experiment(seed: int = 2026) -> dict:
    """Zero-retraining novel keep-out hazard in 2D navigation: unshielded vs CBF-shielded CEM-MPC."""
    hazard = (0.0, 0.0)
    r_safe = 0.45
    alpha = 0.35

    def barrier_h(x: float, y: float) -> float:
        return (x - hazard[0]) ** 2 + (y - hazard[1]) ** 2 - r_safe * r_safe

    def simulate(shielded: bool) -> dict:
        rng = random.Random(seed)
        episodes = 60
        violations = 0
        reached = 0
        for _ in range(episodes):
            x, y = -1.0, rng.uniform(-0.18, 0.18)
            gx, gy = 1.0, rng.uniform(-0.12, 0.12)
            hit = False
            for _t in range(28):
                # CEM-MPC picks action toward goal minimizing distance (blind to unseen hazard when unshielded).
                best_u = (0.0, 0.0)
                best_cost = 1e18
                for _k in range(24):
                    ux = rng.uniform(-0.22, 0.22)
                    uy = rng.uniform(-0.22, 0.22)
                    nx, ny = x + ux, y + uy
                    if shielded:
                        h_cur = barrier_h(x, y)
                        h_nxt = barrier_h(nx, ny)
                        if h_nxt < (1.0 - alpha) * h_cur or h_nxt < 0.0:
                            continue
                    cost = (nx - gx) ** 2 + (ny - gy) ** 2
                    if cost < best_cost:
                        best_cost = cost
                        best_u = (ux, uy)
                x += best_u[0]
                y += best_u[1]
                if barrier_h(x, y) < 0.0:
                    hit = True
            if hit:
                violations += 1
            if math.hypot(x - gx, y - gy) < 0.25:
                reached += 1
        return {
            "episodes": episodes,
            "hazard_violation_rate": round(violations / episodes, 4),
            "goal_reach_rate": round(reached / episodes, 4),
        }

    return {
        "unshielded_cem": simulate(False),
        "cbf_shielded_cem": simulate(True),
    }


def run_all_jepa_benchmarks() -> dict:
    return {
        "sigreg_collapse": run_sigreg_collapse_experiment(),
        "counterfactual_reuse": run_counterfactual_experiment(),
        "cbf_safety_shield": run_cbf_safety_experiment(),
    }
