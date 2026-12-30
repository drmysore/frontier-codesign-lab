"""Quantum computing verification: complex statevector Grover 3-qubit amplification,
repetition-code threshold crossover (below vs above p_th), and ZNE Richardson mitigation.
"""

from __future__ import annotations

import cmath
import math
import random


def grover_3qubit_prob_target(target: int = 5, iterations: int = 2) -> float:
    n = 8
    amp = [complex(1.0 / math.sqrt(n), 0.0) for _ in range(n)]
    for _ in range(iterations):
        # Oracle phase flip on |target>
        amp[target] = -amp[target]
        # Diffusion operator: 2*|s><s| - I
        mean = sum(amp) / n
        amp = [2.0 * mean - a for a in amp]
    return abs(amp[target]) ** 2


def repetition_code_logical_error(distance: int, p_phys: float, shots: int = 4000, seed: int = 2026) -> float:
    rng = random.Random(seed + distance * 31)
    failures = 0
    majority = (distance // 2) + 1
    for _ in range(shots):
        flips = sum(1 for _ in range(distance) if rng.random() < p_phys)
        if flips >= majority:
            failures += 1
    return failures / shots


def zne_richardson_demo() -> dict:
    # Exact ideal observable <Z> = 1.0 under depolarizing noise lambda -> (1 - eps)^lambda
    eps = 0.06
    ideal = 1.0
    # Expectation at noise scale factors 1x and 3x: E(c) = ideal * (1 - c*eps) (first-order error model + quadratic term)
    e1 = ideal * math.exp(-1.0 * eps)
    e3 = ideal * math.exp(-3.0 * eps)
    # 2-point Richardson extrapolation to zero noise c=0: (3*E(1) - E(3)) / 2
    e_zne = (3.0 * e1 - e3) / 2.0
    return {
        "ideal": ideal,
        "noisy_1x": round(e1, 5),
        "noisy_3x": round(e3, 5),
        "richardson_zne": round(e_zne, 5),
        "error_reduction_x": round(abs(ideal - e1) / max(abs(ideal - e_zne), 1e-12), 2),
    }


def run_quantum_benchmark() -> dict:
    grover_p = grover_3qubit_prob_target(target=5, iterations=2)
    below = {
        f"d{d}": round(repetition_code_logical_error(d, p_phys=0.05), 4)
        for d in (3, 5, 7)
    }
    above = {
        f"d{d}": round(repetition_code_logical_error(d, p_phys=0.65), 4)
        for d in (3, 5, 7)
    }
    return {
        "grover_3q_target_prob": round(grover_p, 5),
        "rep_code_below_threshold_p005": below,
        "rep_code_above_threshold_p065_failure": above,
        "zne_mitigation": zne_richardson_demo(),
    }
