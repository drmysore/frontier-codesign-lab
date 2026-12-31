"""Unit tests covering JEPA safety world models and all five scientific/quant labs."""

from __future__ import annotations

import pathlib
import sys
import unittest

PY_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from frontier_sci.bio_neuro import run_bio_neuro_benchmark
from frontier_sci.photonics_mzi import run_photonics_benchmark
from frontier_sci.quant_microstructure import run_quant_benchmark
from frontier_sci.quantum_verify import run_quantum_benchmark
from frontier_sci.sciml_symplectic import run_sciml_benchmark
from hetero_compute.disagg_hetero_fleet import run_hetero_fleet_benchmark
from hetero_compute.moe_offload import run_moe_offload_benchmark
from jepa_safety.sigreg_wm import run_all_jepa_benchmarks


class TestHeteroCompute(unittest.TestCase):
    def test_moe_tier_offload_skewed_vs_uniform(self) -> None:
        res = run_moe_offload_benchmark()
        skew = res["skewed_zipf_125"]
        unif = res["uniform_routing_failure"]
        # Under Zipfian skew, hot-pinning + lookahead prefetch beats reactive LRU substantially.
        self.assertLess(
            skew["hot_pinned_prefetch"]["avg_token_ms"],
            skew["lru_reactive"]["avg_token_ms"],
        )
        self.assertGreater(
            skew["hot_pinned_prefetch"]["hbm_hit_pct"],
            unif["hot_pinned_prefetch"]["hbm_hit_pct"] + 25.0,
        )

    def test_hetero_fleet_savings_and_eth25g_failure(self) -> None:
        res = run_hetero_fleet_benchmark()
        self.assertTrue(res["relaxed_ttft_120ms"]["homogeneous_ib400g"]["feasible"])
        self.assertTrue(res["tight_ttft_75ms"]["homogeneous_ib400g"]["feasible"])
        self.assertTrue(res["tight_ttft_75ms"]["heterogeneous_ib400g"]["feasible"])
        self.assertGreater(res["tight_ttft_75ms"]["hetero_cost_savings_pct"], 0.0)
        self.assertFalse(res["heterogeneous_eth25g_failure"]["feasible"])


class TestJEPASafety(unittest.TestCase):
    def test_sigreg_counterfactual_and_cbf_shield(self) -> None:
        res = run_all_jepa_benchmarks()
        sig = res["sigreg_collapse"]
        self.assertGreater(
            sig["with_sigreg"]["effective_rank"],
            sig["unregularized"]["effective_rank"],
        )
        self.assertGreater(
            sig["with_sigreg"]["probe_r2"],
            0.90,
        )

        cf = res["counterfactual_reuse"]
        self.assertGreater(cf["additive_disturbance"]["residual_reuse_r2"], 0.99)
        self.assertLess(
            cf["multiplicative_disturbance_failure"]["residual_reuse_r2"],
            cf["additive_disturbance"]["residual_reuse_r2"] - 0.15,
        )

        cbf = res["cbf_safety_shield"]
        self.assertGreater(cbf["unshielded_cem"]["hazard_violation_rate"], 0.5)
        self.assertEqual(cbf["cbf_shielded_cem"]["hazard_violation_rate"], 0.0)


class TestFrontierSci(unittest.TestCase):
    def test_sciml_symplectic_beats_euler(self) -> None:
        res = run_sciml_benchmark()
        self.assertGreater(res["drift_reduction_factor"], 100.0)
        self.assertLess(res["verlet_max_abs_energy_drift"], 0.01)

    def test_quantum_threshold_and_zne(self) -> None:
        res = run_quantum_benchmark()
        self.assertGreater(res["grover_3q_target_prob"], 0.94)
        below = res["rep_code_below_threshold_p005"]
        above = res["rep_code_above_threshold_p065_failure"]
        self.assertLess(below["d7"], below["d3"])
        self.assertGreater(above["d7"], above["d3"])
        self.assertGreater(res["zne_mitigation"]["error_reduction_x"], 5.0)

    def test_photonics_unitary_exact_and_noise_degrades(self) -> None:
        res = run_photonics_benchmark(4)
        self.assertLess(res["ideal_frobenius_error"], 1e-11)
        self.assertGreater(res["ideal_fidelity"], 0.999999999)
        self.assertLess(res["noisy_crosstalk_loss_fidelity"], 0.98)

    def test_bio_neuro_lif_and_se3_equivariance(self) -> None:
        res = run_bio_neuro_benchmark()
        self.assertGreater(res["lif_stdp"]["event_sparsity_pct"], 80.0)
        self.assertLess(res["egnn_se3_equivariance_max_err"], 1e-11)
        self.assertGreater(res["naive_mlp_rotation_max_err"], 0.5)

    def test_quant_avellaneda_and_leakage_audit(self) -> None:
        res = run_quant_benchmark()
        mm = res["market_making"]
        self.assertLess(
            mm["avellaneda_stoikov_mm"]["inventory_rms"],
            mm["fixed_spread_mm"]["inventory_rms"],
        )
        lk = res["leakage_audit"]
        self.assertGreater(
            lk["naive_random_split_leaked_sharpe"],
            lk["purged_embargoed_wf_sharpe"] + 2.0,
        )


if __name__ == "__main__":
    unittest.main()
