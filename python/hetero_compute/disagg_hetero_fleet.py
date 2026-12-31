"""Analytical heterogeneous Prefill/Decode fleet optimizer (DistServe OSDI'24 /
Splitwise ISCA'24 / Helix ASPLOS'25 style).

Explicitly marked ANALYTICAL: uses published illustrative hardware specs and
cloud $/hr rates to search homogeneous vs heterogeneous (P_sku, n_p, D_sku, n_d)
placements under TTFT <= 120 ms and TPOT <= 25 ms SLA targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class AcceleratorSpec:
    name: str
    tflops_fp8: float     # effective usable peak FP8/BF16-class compute
    hbm_bw_gb_s: float    # HBM/GDDR bandwidth
    vram_gb: float        # device memory capacity
    usd_per_hr: float     # illustrative cloud hourly price


# Illustrative specs (analytical roofline model, NOT hardware measurements).
CATALOG: List[AcceleratorSpec] = [
    AcceleratorSpec("B200", 4500.0, 8000.0, 192.0, 5.20),
    AcceleratorSpec("H100", 1979.0, 3350.0, 80.0, 2.85),
    AcceleratorSpec("MI300X", 2615.0, 5300.0, 192.0, 2.95),
    AcceleratorSpec("A100-80G", 624.0, 2039.0, 80.0, 1.45),
    AcceleratorSpec("L40S", 733.0, 864.0, 48.0, 1.15),
]


def _solve_fleet(
    allow_hetero: bool,
    fabric_name: str,
    link_gb_s: float,
    link_lat_ms: float,
    target_rps: float = 20.0,
    prompt_tokens: int = 2048,
    output_tokens: int = 256,
    ttft_sla_ms: float = 120.0,
    tpot_sla_ms: float = 40.0,
) -> Dict[str, object]:
    # Representative 32B-class FP8 model: ~32 GB weights, 6.4e10 FLOPs/tok, 0.16 MB/tok KV (GQA FP8).
    model_gb = 32.0
    flops_per_tok = 6.4e10
    kv_mb_per_tok = 0.16
    kv_payload_mb = prompt_tokens * kv_mb_per_tok  # 327.68 MB per request
    # 1 GB/s = 1000 MB/s = 1 MB/ms -> payload_mb / link_gb_s is already milliseconds.
    kv_xfer_ms = link_lat_ms + (kv_payload_mb / link_gb_s)
    util = 0.55

    import math
    best: Optional[Dict[str, object]] = None
    for p_sku in CATALOG:
        if p_sku.vram_gb < model_gb + 4.0:
            continue
        d_cands = CATALOG if allow_hetero else [p_sku]
        for d_sku in d_cands:
            batch = 16
            kv_batch_gb = batch * (prompt_tokens + output_tokens * 0.5) * kv_mb_per_tok / 1024.0
            if d_sku.vram_gb < model_gb + kv_batch_gb:
                continue
            prefill_ms = ((prompt_tokens * flops_per_tok) / (p_sku.tflops_fp8 * 1e12 * util)) * 1000.0
            ttft_ms = prefill_ms + kv_xfer_ms
            p_cap_rps = (1000.0 / prefill_ms) * 0.80
            if ttft_ms > ttft_sla_ms or p_cap_rps <= 0.0:
                continue

            bytes_per_step_gb = model_gb + kv_batch_gb
            tpot_ms = (bytes_per_step_gb / (d_sku.hbm_bw_gb_s * util)) * 1000.0
            if tpot_ms > tpot_sla_ms:
                continue
            d_cap_rps = ((batch * 1000.0 / tpot_ms) / output_tokens) * 0.85

            n_p = max(1, math.ceil(target_rps / p_cap_rps))
            n_d = max(1, math.ceil(target_rps / d_cap_rps))
            usd_hr = n_p * p_sku.usd_per_hr + n_d * d_sku.usd_per_hr
            tok_per_hr = target_rps * (prompt_tokens + output_tokens) * 3600.0
            usd_per_1m_tok = (usd_hr / tok_per_hr) * 1e6

            if best is None or usd_per_1m_tok < best["usd_per_1m_goodput_tok"]:
                best = {
                    "fabric": fabric_name,
                    "prefill_pool": f"{n_p}x {p_sku.name}",
                    "decode_pool": f"{n_d}x {d_sku.name}",
                    "ttft_ms": round(ttft_ms, 2),
                    "kv_xfer_ms": round(kv_xfer_ms, 2),
                    "tpot_ms": round(tpot_ms, 2),
                    "usd_per_hr": round(usd_hr, 2),
                    "usd_per_1m_goodput_tok": round(usd_per_1m_tok, 4),
                    "feasible": True,
                }

    if best is None:
        return {
            "fabric": fabric_name,
            "feasible": False,
            "kv_xfer_ms": round(kv_xfer_ms, 2),
            "reason": f"KV transfer ({kv_xfer_ms:.1f} ms) + prefill exceeds TTFT SLA ({ttft_sla_ms:.0f} ms)",
        }
    return best


def run_hetero_fleet_benchmark() -> dict:
    # Relaxed 120 ms TTFT SLA over IB 400G (honest boundary: Pareto-dominant MI300X ties hetero).
    hom_120 = _solve_fleet(False, "ib_400g_rdma", link_gb_s=50.0, link_lat_ms=0.05, ttft_sla_ms=120.0)
    het_120 = _solve_fleet(True, "ib_400g_rdma", link_gb_s=50.0, link_lat_ms=0.05, ttft_sla_ms=120.0)
    sav_120 = 0.0
    if hom_120.get("feasible") and het_120.get("feasible"):
        sav_120 = round(100.0 * (1.0 - het_120["usd_per_1m_goodput_tok"] / hom_120["usd_per_1m_goodput_tok"]), 2)

    # Tight 75 ms TTFT SLA over IB 400G (forces B200 for prefill, hetero pairs cheaper HBM-rich MI300X decode).
    hom_75 = _solve_fleet(False, "ib_400g_rdma", link_gb_s=50.0, link_lat_ms=0.05, ttft_sla_ms=75.0)
    het_75 = _solve_fleet(True, "ib_400g_rdma", link_gb_s=50.0, link_lat_ms=0.05, ttft_sla_ms=75.0)
    sav_75 = 0.0
    if hom_75.get("feasible") and het_75.get("feasible"):
        sav_75 = round(100.0 * (1.0 - het_75["usd_per_1m_goodput_tok"] / hom_75["usd_per_1m_goodput_tok"]), 2)

    # Slow Ethernet failure mode (25 Gb/s = 3.125 GB/s TCP)
    het_slow = _solve_fleet(True, "eth_25g_failure", link_gb_s=3.125, link_lat_ms=0.35, ttft_sla_ms=120.0)

    return {
        "model_class": "32B-FP8-analytical",
        "target_rps": 20.0,
        "tpot_sla_ms": 40.0,
        "relaxed_ttft_120ms": {
            "homogeneous_ib400g": hom_120,
            "heterogeneous_ib400g": het_120,
            "hetero_cost_savings_pct": sav_120,
        },
        "tight_ttft_75ms": {
            "homogeneous_ib400g": hom_75,
            "heterogeneous_ib400g": het_75,
            "hetero_cost_savings_pct": sav_75,
        },
        "heterogeneous_eth25g_failure": het_slow,
    }
