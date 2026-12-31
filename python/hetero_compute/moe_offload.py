"""4-tier heterogeneous MoE expert offloading & hybrid CPU/GPU execution simulator
(inspired by KTransformers SOSP'25, PowerInfer SOSP'24, FlexGen ICML'23, Beluga CXL).

Memory / compute tiers:
  - GPU HBM      : hot expert cache (slots = hbm_slots), 3350 GB/s effective BW
  - Host DDR5    : warm expert tier (PCIe Gen5 DMA 64 GB/s or AMX CPU fallback)
  - CXL 3.0 Pool : pooled memory tier (128 GB/s switch BW, +220 ns RTT)
  - NVMe Gen5    : cold SSD tier (14 GB/s sequential-chunk BW)

Compares reactive LRU vs static hot-pinning vs hot-pinning + layer (l+1) lookahead
prefetch under skewed Zipfian routing vs flat-entropy uniform routing (failure mode).
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from typing import Dict, List


def _zipf_probs(n: int, s: float) -> List[float]:
    raw = [1.0 / ((k + 1) ** s) for k in range(n)]
    tot = sum(raw)
    return [r / tot for r in raw]


def _sample_topk(probs: List[float], k: int, rng: random.Random) -> List[int]:
    # Weighted sampling without replacement via Efraimidis-Spirakis keys.
    keys = []
    for i, p in enumerate(probs):
        u = max(rng.random(), 1e-12)
        keys.append((u ** (1.0 / max(p, 1e-12)), i))
    keys.sort(reverse=True)
    return [idx for _, idx in keys[:k]]


def simulate_moe_tier_policy(
    policy: str,
    zipf_s: float,
    n_experts: int = 32,
    top_k: int = 2,
    n_layers: int = 8,
    n_tokens: int = 120,
    hbm_slots: int = 6,
    dram_slots: int = 12,
    cxl_slots: int = 8,
    expert_mb: float = 16.0,
    seed: int = 2026,
) -> Dict[str, object]:
    """Simulate decode-step latency (analytical hardware BW model over real sampled traces)."""
    rng = random.Random(seed)
    probs = _zipf_probs(n_experts, zipf_s) if zipf_s > 0.0 else [1.0 / n_experts] * n_experts

    # Generate full token x layer routed expert trace once so all policies face identical traffic.
    trace: List[List[List[int]]] = [
        [_sample_topk(probs, top_k, rng) for _ in range(n_layers)]
        for _ in range(n_tokens)
    ]

    # Effective transfer latency per expert (ms): payload_mb / (GB/s)
    t_hbm_ms = expert_mb / 3350.0  # ~0.0048 ms (compute + HBM read)
    t_dram_dma_ms = expert_mb / 64.0 + 0.015  # PCIe Gen5 x16 DMA
    t_cxl_ms = expert_mb / 128.0 + 0.035      # CXL 3.0 pooled read
    t_nvme_ms = expert_mb / 14.0 + 0.080      # NVMe Gen5 SSD page-in

    # Per-layer caches: ordered LRU for reactive; fixed top slots for hot-pinned policies.
    hbm_caches: List[OrderedDict[int, bool]] = []
    dram_caches: List[OrderedDict[int, bool]] = []
    cxl_caches: List[OrderedDict[int, bool]] = []
    for _ in range(n_layers):
        if policy in ("hot_pinned_static", "hot_pinned_prefetch"):
            # Pin top-hot experts in HBM, next in DDR5, next in CXL, tail on NVMe.
            hbm_caches.append(OrderedDict((e, True) for e in range(hbm_slots)))
            dram_caches.append(OrderedDict((e, True) for e in range(hbm_slots, hbm_slots + dram_slots)))
            cxl_caches.append(OrderedDict((e, True) for e in range(hbm_slots + dram_slots, hbm_slots + dram_slots + cxl_slots)))
        else:
            # Cold-start LRU filled with arbitrary index slice.
            hbm_caches.append(OrderedDict((e, True) for e in range(n_experts - hbm_slots, n_experts)))
            dram_caches.append(OrderedDict((e, True) for e in range(n_experts - hbm_slots - dram_slots, n_experts - hbm_slots)))
            cxl_caches.append(OrderedDict((e, True) for e in range(0, cxl_slots)))

    tier_hits = {"hbm": 0, "dram": 0, "cxl": 0, "nvme": 0}
    total_ms = 0.0
    gpu_attn_overlap_budget_ms = 0.14  # Attention compute window available for prefetch overlap

    for tok in range(n_tokens):
        for layer in range(n_layers):
            chosen = trace[tok][layer]
            step_ms = gpu_attn_overlap_budget_ms
            layer_miss_ms = 0.0
            for e in chosen:
                if e in hbm_caches[layer]:
                    tier_hits["hbm"] += 1
                    layer_miss_ms = max(layer_miss_ms, t_hbm_ms)
                    if policy == "lru_reactive":
                        hbm_caches[layer].move_to_end(e)
                elif e in dram_caches[layer]:
                    tier_hits["dram"] += 1
                    cost = t_dram_dma_ms
                    if policy == "hot_pinned_prefetch":
                        # Lookahead router overlaps 75% of PCIe DMA with prior attention/FFN.
                        cost = max(t_hbm_ms, cost - 0.75 * gpu_attn_overlap_budget_ms)
                    layer_miss_ms += cost
                    if policy == "lru_reactive":
                        dram_caches[layer].move_to_end(e)
                        evicted, _ = hbm_caches[layer].popitem(last=False)
                        hbm_caches[layer][e] = True
                        dram_caches[layer].pop(e, None)
                        dram_caches[layer][evicted] = True
                elif e in cxl_caches[layer]:
                    tier_hits["cxl"] += 1
                    cost = t_cxl_ms
                    if policy == "hot_pinned_prefetch":
                        cost = max(t_hbm_ms, cost - 0.65 * gpu_attn_overlap_budget_ms)
                    layer_miss_ms += cost
                    if policy == "lru_reactive":
                        cxl_caches[layer].move_to_end(e)
                else:
                    tier_hits["nvme"] += 1
                    cost = t_nvme_ms
                    if policy == "hot_pinned_prefetch":
                        # Only ~40% of slow NVMe SSD latency can be hidden by 1-layer lookahead.
                        cost = max(t_hbm_ms, cost - 0.40 * gpu_attn_overlap_budget_ms)
                    layer_miss_ms += cost
            total_ms += step_ms + layer_miss_ms

    total_accesses = sum(tier_hits.values())
    return {
        "policy": policy,
        "zipf_skew": zipf_s,
        "hbm_hit_pct": round(100.0 * tier_hits["hbm"] / total_accesses, 2),
        "dram_hit_pct": round(100.0 * tier_hits["dram"] / total_accesses, 2),
        "cxl_hit_pct": round(100.0 * tier_hits["cxl"] / total_accesses, 2),
        "nvme_hit_pct": round(100.0 * tier_hits["nvme"] / total_accesses, 2),
        "avg_token_ms": round(total_ms / n_tokens, 3),
    }


def run_moe_offload_benchmark() -> dict:
    return {
        "skewed_zipf_125": {
            "lru_reactive": simulate_moe_tier_policy("lru_reactive", zipf_s=1.25),
            "hot_pinned_static": simulate_moe_tier_policy("hot_pinned_static", zipf_s=1.25),
            "hot_pinned_prefetch": simulate_moe_tier_policy("hot_pinned_prefetch", zipf_s=1.25),
        },
        "uniform_routing_failure": {
            "lru_reactive": simulate_moe_tier_policy("lru_reactive", zipf_s=0.0),
            "hot_pinned_static": simulate_moe_tier_policy("hot_pinned_static", zipf_s=0.0),
            "hot_pinned_prefetch": simulate_moe_tier_policy("hot_pinned_prefetch", zipf_s=0.0),
        },
    }
