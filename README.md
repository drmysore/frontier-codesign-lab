# frontier-codesign-lab

**Zero-dependency hardware-to-frontier AI co-design, verification, and benchmarking workbench** spanning all four tracks in my engineering portfolio:

1. **AI Tooling, Silicon Methodology & Formal/Verification Infra** (Rust · SystemVerilog · SVA · SARIF v2.1.0)
2. **GPU / LLM Inference & Disaggregated Serving** (Go 1.24 HTTP · Radix KV Cache · Speculative Decoding · Analytical Interconnect Crossover)
3. **JEPA World Models, Planning & Safety Guardrails** (Pure Python 3.12 · SIGReg · Counterfactual Residuals · CBF-Shielded CEM-MPC)
4. **Scientific ML, Quantum, Photonics, Bio-Neuro & Quant Finance** (Pure Python 3.12 · Conservation · Thresholds · Leakage Audits)

![frontier-codesign-lab measured highlights](docs/charts/frontier_overview.svg)

Every number below is produced directly by [`scripts/run_all.py`](scripts/run_all.py) and stored verbatim in [`benchmarks/results.json`](benchmarks/results.json). Analytical models are explicitly separated from local execution measurements. Zero external crates, Go modules, or Python packages are required.

---

## Verified Results & Honest Failure Modes

### 1. Rust Silicon Core, RTL/SVA & Coding-Agent Harness (`rust-silicon-core/`, `rtl/`, `sva/`)
- **Low-precision formats (4,096 elements, deterministic SplitMix64):**
  - Gaussian SQNR: MXFP4 (`E2M1` + `E8M0/32`) **`19.053 dB`** · NVFP4 (`E2M1` + `E4M3FN/16` + FP32 scale) **`20.407 dB`** · WHT+MXFP4 **`18.513 dB`**
  - **Heavy-tailed outlier failure probe** (±18 spike per 32-element block): naive MXFP4 drops to **`13.895 dB`**, while **NVFP4 holds `20.817 dB` (+6.92 dB)** and **Fast Walsh-Hadamard MXFP4 holds `19.716 dB` (+5.82 dB)**.
- **Differential 32-lane `E2M1` PE fuzzing (`65,536` vectors vs [`rtl/nvfp4_dot32_pe.sv`](rtl/nvfp4_dot32_pe.sv) + [`sva/nvfp4_dot32_sva.sv`](sva/nvfp4_dot32_sva.sv)):**
  - Exact 14-bit signed accumulator: **`0` mismatches**, `max |acc_x4| = 4608`.
  - Buggy 13-bit signed accumulator: **`6` wraparounds caught** (first wrap: true `4608` → wrapped `-3584`).
- **SystemVerilog/SVA linter + SARIF v2.1.0 (`SV001`–`SV007`):** validates inline expiring waivers (`// waive(RULE, owner=..., expires=YYYY-MM-DD)`), formats `rustc`-style caret spans, and emits [`benchmarks/sv_lint.sarif.json`](benchmarks/sv_lint.sarif.json) (`0` errors on bundled RTL/SVA).
- **Pure-Rust SHA-256 / RFC 4231 HMAC-SHA256 Agent Harness:** valid claim accepted, hallucinated claim blocked, stale replay blocked, single-field tamper detected at block `0`, egress blocked, and `..` path traversal blocked.

### 2. Go 1.24 Disaggregated Serving Router (`go-serving-router/`)
- **Live HTTP P/D routing (400 concurrent requests, 8 workers, 4 shared 64-token prefixes):**
  - `round_robin`: `11,069.2 req/s` · `19.2%` prefix hit (`36.14 ms`)
  - `kv_aware` (chained SHA-256 HBM/DRAM/NVMe radix cache): **`16,330.4 req/s` (+47.5%)** · **`79.2%` prefix hit** (`24.49 ms`)
- **Lossless speculative rejection sampling (`200,000` samples):** empirical acceptance `0.93068` (theory `0.93000`), **total variation distance `0.00190`**, analytical draft-target speedup **`3.61×`** vs DFlash-style parallel block-diffusion **`6.03×`**.
- **KV compression ratio vs FP16:** FP8 `2.00×`, NVFP4 (~4.5-bit) `3.56×`.
- **Honest failure mode — Disaggregated KV-transfer crossover (analytical model, 8B-class FP8 KV):**

| Prompt Tokens | Prefix Hit | KV Size | NVLink 900 GB/s | PCIe Gen4 32 GB/s | Prefill Saved | NVLink Win? | PCIe4 Win? |
|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 256 | 10% | 16 MB | 0.017 ms | 0.488 ms | 0.486 ms | Yes | **No** |
| 2,048 | 50% | 128 MB | 0.139 ms | 3.906 ms | 3.072 ms | Yes | **No** |
| 8,192 | 80% | 512 MB | 0.556 ms | 15.625 ms | 9.830 ms | Yes | **No** |

### 3. JEPA World Models & Safety Guardrails (`python/jepa_safety/`)
- **`SIGReg` (Epps-Pulley characteristic-function regularization):** raises Jacobi effective rank **`2.7731 → 3.4337`** and latent RMS **`0.760 → 0.978`**. *(Honest note: on this clean linear invertible toy dynamics task, both achieve linear probe R² `1.0`, so `SIGReg` shows up via isotropy/rank rather than probe collapse.)*
- **Counterfactual residual reuse (delta R²):**
  - Additive hidden disturbance: naive `0.2325` → residual reuse **`1.0000`**.
  - **Multiplicative gain failure mode:** naive `0.8004` → residual reuse drops to **`0.6049`** when action-disturbance independence breaks.
- **Zero-retraining CBF barrier shield over CEM-MPC (60 episodes, unseen keep-out zone):** hazard violations drop **`100.0% → 0.0%`** while keeping **`100.0%` goal reach**.

### 4. Scientific ML, Quantum, Photonics, Bio-Neuro & Quant Finance (`python/frontier_sci/`)
| Lab | Measured Result | Honest Failure Mode / Boundary |
|---|---|---|
| **SciML (`sciml_symplectic.py`)** | Duffing oscillator (3,000 steps, `dt=0.015`): Störmer-Verlet max energy drift **`0.000141`** (**`67,828.2×`** lower than Euler) | Non-symplectic Forward Euler drifts **`9.5364`** in energy |
| **Quantum (`quantum_verify.py`)** | 3-qubit Grover target prob **`0.94531`**; ZNE Richardson cuts error **`11.67×`** (`0.94176 → 0.99501`); below-threshold (`p=0.05`) `d3=0.0063 → d7=0.0003` | Above-threshold (`p=0.65`): increasing distance makes logical error **worse** (`d3=0.7240 → d7=0.7945`) |
| **Photonics (`photonics_mzi.py`)** | 4-port, 6-MZI Reck/Givens decomposition: ideal Frobenius error **`0.0`**, fidelity **`1.0`** | Thermal phase noise (`0.08 rad`) + insertion loss (`0.25 dB/MZI`) drops fidelity to **`0.8386`** |
| **Bio-Neuro (`bio_neuro.py`)** | LIF/STDP event sparsity **`91.78%`** (`263` spikes / `3,200` neuron-steps); E(3)-equivariant update max error **`4.441e-16`** | Non-equivariant linear coordinate layer breaks under SO(3) rotation (`0.5039` max error) |
| **Quant (`quant_microstructure.py`, synthetic)** | Avellaneda-Stoikov cuts inventory RMS **`7.747 → 5.834`** and lifts step Sharpe `0.1304 → 0.1690` *(research only, not financial advice)* | Naive random split on overlapping 10-step targets inflates Sharpe to **`+14.563`** vs purged+embargoed walk-forward **`-1.005`** |

---

## Reproducing Locally

```bash
# 1. Rust tests (11/11) + SV/SVA lint
cd rust-silicon-core && cargo test --release
cargo run --release -- sv-check ../rtl/nvfp4_dot32_pe.sv ../sva/nvfp4_dot32_sva.sv

# 2. Go race-detector tests (4/4)
cd ../go-serving-router && go test -race -v ./...

# 3. Python stdlib tests (6/6)
cd .. && python3 -m unittest discover -s python/tests -v

# 4. Full benchmark suite + SARIF report + SVG chart
python3 scripts/run_all.py
```

## Layout

```text
frontier-codesign-lab/
├── rust-silicon-core/   # Zero-dep Rust: SHA-256/HMAC, MXFP4/NVFP4/WHT, SV/SARIF linter, agent ledger
├── rtl/                 # Synthesizable 32-lane E2M1 dot-product PE (exact 14-bit accumulator)
├── sva/                 # Bindable SVA formal assertions (backpressure, range, reset)
├── go-serving-router/   # Zero-dep Go 1.24: tiered Radix KV cache, P/D router, speculative sampler
├── python/jepa_safety/  # Pure-stdlib SIGReg, Jacobi e-rank, counterfactual reuse, CBF CEM-MPC
├── python/frontier_sci/ # Pure-stdlib SciML, Quantum, Photonics, Bio-Neuro, Quant microstructure
├── python/tests/        # Unit tests asserting wins and failure-mode boundaries
├── scripts/run_all.py   # End-to-end runner emitting benchmarks/results.json + SVG chart
├── benchmarks/          # Verified JSON output & SARIF v2.1.0 lint report
└── docs/charts/         # Generated SVG summary chart
```

## License

MIT — see [`LICENSE`](LICENSE).
