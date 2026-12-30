"""Quantitative finance & market-microstructure:
1. Avellaneda-Stoikov inventory-aware optimal quotes vs naive fixed-spread MM.
2. Purged & embargoed walk-forward CV vs leaked overlapping k-fold Sharpe inflation probe.
"""

from __future__ import annotations

import math
import random
import statistics


def _sharpe(rets: list[float], annual_factor: float = 252.0) -> float:
    if len(rets) < 2:
        return 0.0
    sd = statistics.stdev(rets)
    if sd < 1e-12:
        return 0.0
    return (statistics.mean(rets) / sd) * math.sqrt(annual_factor)


def run_avellaneda_stoikov(steps: int = 2000, seed: int = 2026) -> dict:
    def sim(use_as: bool) -> dict:
        rng = random.Random(seed)
        s = 100.0
        sigma = 0.25
        gamma = 0.12
        k_liq = 1.5
        q = 0
        cash = 0.0
        pnl_changes = []
        prev_eq = 0.0
        inv_sq = 0.0
        for t in range(steps):
            rem = max((steps - t) / steps, 0.01)
            if use_as:
                r_price = s - q * gamma * (sigma * sigma) * rem
                spread = gamma * (sigma * sigma) * rem + (2.0 / gamma) * math.log(1.0 + gamma / k_liq)
                bid = r_price - spread / 2.0
                ask = r_price + spread / 2.0
            else:
                bid = s - 0.55
                ask = s + 0.55

            # Order arrival intensity decays exponentially with distance from mid.
            d_bid = max(s - bid, 0.01)
            d_ask = max(ask - s, 0.01)
            p_fill_bid = min(0.85, 0.45 * math.exp(-k_liq * d_bid))
            p_fill_ask = min(0.85, 0.45 * math.exp(-k_liq * d_ask))
            if rng.random() < p_fill_bid:
                q += 1
                cash -= bid
            if rng.random() < p_fill_ask:
                q -= 1
                cash += ask
            # Random walk mid with mild drift volatility
            s += rng.gauss(0.0, sigma)
            eq = cash + q * s
            pnl_changes.append(eq - prev_eq)
            prev_eq = eq
            inv_sq += q * q
        return {
            "final_pnl": round(prev_eq, 2),
            "inventory_rms": round(math.sqrt(inv_sq / steps), 3),
            "step_sharpe": round(_sharpe(pnl_changes, 1.0), 4),
        }

    return {
        "fixed_spread_mm": sim(False),
        "avellaneda_stoikov_mm": sim(True),
    }


def run_purged_cv_leakage_probe(n: int = 1200, horizon: int = 10, seed: int = 2026) -> dict:
    """Overlapping horizon-return signal evaluated with random leaked split vs purged walk-forward."""
    rng = random.Random(seed)
    eps = [rng.gauss(0.0, 1.0) for _ in range(n + horizon)]
    # Overlapping forward sum y_t = sum_{k=1..horizon} eps_{t+k}
    y = [sum(eps[t + 1 : t + 1 + horizon]) for t in range(n)]
    # Random split lets adjacent timestamps (overlapping labels) leak across train/test.
    indices = list(range(n))
    rng.shuffle(indices)
    split = n // 2
    train_leak = set(indices[:split])
    test_leak = indices[split:]
    # 1-NN in time index leaks overlapping targets when adjacent t and t+1 fall in train/test.
    leak_preds = []
    for t in test_leak:
        nearest = min(train_leak, key=lambda tr: abs(tr - t))
        leak_preds.append(math.copysign(1.0, y[nearest]) * y[t])

    # Purged & embargoed walk-forward: train [0..split-horizon], embargo gap, test [split+horizon..n].
    embargo = horizon * 2
    purged_rets = []
    # Use genuine causal feature (past return eps[t-1]) against forward y[t] -> true zero edge.
    train_mean = sum(y[: split - embargo]) / (split - embargo)
    for t in range(split + embargo, n):
        # Predict sign from causal past eps[t-1] fitted sign -> ~0 mean edge.
        sig = 1.0 if (eps[t - 1] * train_mean >= 0) else -1.0
        purged_rets.append(sig * y[t])

    return {
        "naive_random_split_leaked_sharpe": round(_sharpe(leak_preds, 252.0), 3),
        "purged_embargoed_wf_sharpe": round(_sharpe(purged_rets, 252.0), 3),
        "horizon_overlap_steps": horizon,
    }


def run_quant_benchmark() -> dict:
    return {
        "market_making": run_avellaneda_stoikov(),
        "leakage_audit": run_purged_cv_leakage_probe(),
    }
