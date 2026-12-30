"""Computational biology & neuromorphic AI:
1. Leaky Integrate-and-Fire (LIF) spiking layer with STDP update & spike sparsity.
2. Exact 3D E(3)-equivariant coordinate message passing vs non-equivariant linear layer
   under arbitrary SO(3) rotation.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple


def run_lif_stdp_demo(steps: int = 200, n_neurons: int = 16, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    tau_m, v_th, dt = 20.0, 1.0, 1.0
    v = [0.0] * n_neurons
    refr = [0] * n_neurons
    w = [0.55 + rng.uniform(-0.1, 0.1) for _ in range(n_neurons)]
    last_pre = [-1000] * n_neurons
    last_post = [-1000] * n_neurons
    spikes = 0

    for t in range(steps):
        for i in range(n_neurons):
            pre_spike = rng.random() < 0.12
            if pre_spike:
                last_pre[i] = t
                # LTD if post fired before pre
                dt_sp = last_post[i] - t
                if -20 <= dt_sp < 0:
                    w[i] = max(0.05, w[i] - 0.015 * math.exp(dt_sp / 10.0))
            if refr[i] > 0:
                refr[i] -= 1
                v[i] = 0.0
                continue
            inp = (w[i] * 2.1) if pre_spike else 0.0
            v[i] += (dt / tau_m) * (-v[i]) + inp
            if v[i] >= v_th:
                v[i] = 0.0
                refr[i] = 4
                spikes += 1
                last_post[i] = t
                # LTP if pre fired before post
                dt_sp = t - last_pre[i]
                if 0 <= dt_sp <= 20:
                    w[i] = min(1.5, w[i] + 0.02 * math.exp(-dt_sp / 10.0))

    density = spikes / (steps * n_neurons)
    return {
        "steps": steps,
        "neurons": n_neurons,
        "total_spikes": spikes,
        "spike_density": round(density, 4),
        "event_sparsity_pct": round(100.0 * (1.0 - density), 2),
        "mean_weight_post_stdp": round(sum(w) / n_neurons, 4),
    }


def _rot_mat_so3(seed: int = 123) -> List[List[float]]:
    rng = random.Random(seed)
    a, b, c = rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    return [
        [ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc],
        [sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc],
        [-sb, cb * sc, cb * cc],
    ]


def _apply_rot_trans(pts: List[List[float]], r: List[List[float]], t: Tuple[float, float, float]) -> List[List[float]]:
    out = []
    for p in pts:
        out.append([
            sum(r[i][j] * p[j] for j in range(3)) + t[i]
            for i in range(3)
        ])
    return out


def _egnn_coord_update(pts: List[List[float]], feats: List[float]) -> List[List[float]]:
    n = len(pts)
    out = []
    for i in range(n):
        disp = [0.0, 0.0, 0.0]
        for j in range(n):
            if i == j:
                continue
            dx = [pts[i][k] - pts[j][k] for k in range(3)]
            dist2 = sum(c * c for c in dx)
            phi = 0.08 * math.tanh(feats[i] + feats[j] - 0.3 * dist2) / (1.0 + dist2)
            for k in range(3):
                disp[k] += dx[k] * phi
        out.append([pts[i][k] + disp[k] for k in range(3)])
    return out


def _naive_coord_update(pts: List[List[float]], feats: List[float]) -> List[List[float]]:
    # Non-equivariant coordinate bias/mixing that breaks under SO(3) rotation.
    out = []
    for i, p in enumerate(pts):
        out.append([
            p[0] + 0.15 * feats[i] + 0.2 * p[1],
            p[1] - 0.12 * p[2],
            p[2] + 0.10 * p[0],
        ])
    return out


def run_bio_neuro_benchmark() -> dict:
    rng = random.Random(2026)
    pts = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(6)]
    feats = [rng.uniform(0.1, 1.0) for _ in range(6)]
    r = _rot_mat_so3(42)
    t = (3.5, -2.1, 1.7)

    pts_rt = _apply_rot_trans(pts, r, t)
    egnn_orig_rt = _apply_rot_trans(_egnn_coord_update(pts, feats), r, t)
    egnn_rt_orig = _egnn_coord_update(pts_rt, feats)
    egnn_err = max(
        abs(egnn_orig_rt[i][k] - egnn_rt_orig[i][k])
        for i in range(len(pts))
        for k in range(3)
    )

    naive_orig_rt = _apply_rot_trans(_naive_coord_update(pts, feats), r, t)
    naive_rt_orig = _naive_coord_update(pts_rt, feats)
    naive_err = max(
        abs(naive_orig_rt[i][k] - naive_rt_orig[i][k])
        for i in range(len(pts))
        for k in range(3)
    )

    return {
        "lif_stdp": run_lif_stdp_demo(),
        "egnn_se3_equivariance_max_err": float(f"{egnn_err:.3e}"),
        "naive_mlp_rotation_max_err": round(naive_err, 4),
    }
