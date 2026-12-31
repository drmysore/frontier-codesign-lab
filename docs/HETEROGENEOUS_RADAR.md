# Heterogeneous Computing Radar — Verified Papers & Open-Source Repositories

Compiled **December 30, 2026**. Every paper arXiv ID/venue below was verified via web search, and every GitHub repository star count and primary language was fetched live from the GitHub REST API (`gh api repos/<owner>/<repo>`).

---

## Key Research Papers (2002–2026)

### Scheduling, Disaggregated Serving & Heterogeneous GPU Clusters
| Paper | Venue / Year | arXiv / Link | Implemented Here? |
|---|---|---|---|
| **HEFT / CPOP**: *Performance-Effective and Low-Complexity Task Scheduling for Heterogeneous Computing* (Topcuoglu, Hariri, Wu) | IEEE TPDS 2002 | [PDF](https://disco.ethz.ch/courses/fs14/seminar/paper/Jochen/4.pdf) | Yes — [`rust-silicon-core/src/hetero_sched.rs`](../rust-silicon-core/src/hetero_sched.rs) |
| **DistServe**: *Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving* (Zhong et al.) | OSDI 2024 | [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | Analytical fleet solver — [`disagg_hetero_fleet.py`](../python/hetero_compute/disagg_hetero_fleet.py) |
| **Splitwise**: *Efficient Generative LLM Inference Using Phase Splitting* (Patel et al.) | ISCA 2024 | [arXiv:2311.18677](https://arxiv.org/abs/2311.18677) | Analytical P/D heterogeneous SKU pairing |
| **Mooncake**: *A KVCache-Centric Disaggregated Architecture for LLM Serving* (Qin et al.) | FAST 2025 | [arXiv:2407.00079](https://arxiv.org/abs/2407.00079) | Tiered chained-hash KV radix router — [`radix.go`](../go-serving-router/radix.go) |
| **Helix**: *Serving Large Language Models over Heterogeneous GPUs and Network via Max-Flow* (Mei et al.) | ASPLOS 2025 | [arXiv:2406.01566](https://arxiv.org/abs/2406.01566) | Heterogeneous interconnect-constrained solver |
| **Prima.cpp**: *Fast 30-70B LLM Inference on Heterogeneous and Everyday Home Devices* | OpenReview 2026 | [Forum](https://openreview.net/forum?id=h0LjpOG1jq) | Tracked in radar |

### Hybrid CPU/GPU, Sparse Offload & CXL Memory Pooling
| Paper | Venue / Year | arXiv / Link | Implemented Here? |
|---|---|---|---|
| **FlexGen**: *High-Throughput Generative Inference of LLMs with a Single GPU* (Sheng et al.) | ICML 2023 | [arXiv:2303.06865](https://arxiv.org/abs/2303.06865) | Multi-tier weight/expert offload model |
| **PowerInfer**: *Fast Large Language Model Serving with a Consumer-Grade GPU* (Song et al.) | SOSP 2024 | [arXiv:2312.12456](https://arxiv.org/abs/2312.12456) | Hot-pinned vs cold fallback — [`moe_offload.py`](../python/hetero_compute/moe_offload.py) |
| **PowerInfer-2**: *Fast Large Language Model Inference on a Smartphone* | arXiv 2024 | [arXiv:2406.06282](https://arxiv.org/html/2406.06282v3) | Tracked in radar |
| **KTransformers**: *Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models* (Chen et al.) | SOSP 2025 | [PDF](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf) | Zipfian hybrid CPU/GPU MoE offload + prefetch |
| **KTransformers-FineTune (KT-FT)**: *Beyond Offload with Layout-Aware CPU-GPU Co-Computation* | arXiv Dec 2026 | [arXiv:2612.13730](https://arxiv.org/html/2612.13730) | Tracked in radar |
| **Beluga**: *A CXL-Based Memory Architecture for Scalable and Efficient LLM KVCache Management* (Yang et al.) | arXiv Nov 2025 | [arXiv:2511.20172](https://arxiv.org/abs/2511.20172) | CXL 3.0 pooled memory tier in [`moe_offload.py`](../python/hetero_compute/moe_offload.py) |
| **CXL-SpecKV**: *A Disaggregated FPGA Speculative KV-Cache for Datacenter LLM Serving* | FPGA 2026 (Nom.) | [arXiv:2512.11920](https://arxiv.org/html/2512.11920v1) | Tracked in radar |
| **CCCL**: *Node-Spanning GPU Collectives with CXL Memory Pooling* | arXiv Feb 2026 | [arXiv:2602.22457](https://arxiv.org/html/2602.22457v1) | Tracked in radar |

### Multi-Vendor Kernels, Compilers & RDMA Collectives
| Paper | Venue / Year | arXiv / Link | Notes |
|---|---|---|---|
| **HipKittens**: *Fast and Furious AMD Kernels* | arXiv Nov 2025 | [arXiv:2511.08083](https://arxiv.org/abs/2511.08083) | Wave-centric CDNA3/CDNA4 kernel DSL |
| **ParallelKittens**: *Systematic and Practical Simplification of Multi-GPU AI Kernels* | arXiv Nov 2025 | [arXiv:2511.13940](https://arxiv.org/abs/2511.13940) | Overlapped multi-GPU kernels on Hopper & Blackwell |
| **Unified Tile Primitive ML Compiler** across heterogeneous backends | arXiv 2026 | [arXiv:2601.19092](https://arxiv.org/html/2601.19092v3) | Layout/replication gaps across Triton, TileLang, Pallas, CuTeDSL |
| **fabric-lib**: *RDMA Point-to-Point Communication for LLM Systems* | MLSys 2026 | [PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/dea9b4b6f55ae611c54065d6fc750755-Paper-Conference.pdf) | EFA/RDMA P2P transfer comparison vs NIXL & Mooncake |
| **PipeLink**: *Contract-Guided Linking of GPU Kernel Components* | arXiv Oct 2026 | [arXiv:2610.37200](https://arxiv.org/html/2610.37200v1) | Composable megakernels linking ThunderKittens & TileLang |

---

## Verified Open-Source Repositories (snapshot: Dec 30, 2026)

| Repository | Stars | Primary Lang | Category | Focus |
|---|---:|---|---|---|
| [exo-explore/exo](https://github.com/exo-explore/exo) | 49,017 | Python | Heterogeneous Edge | Peer-to-peer inference across heterogeneous consumer devices |
| [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | 19,832 | Python | Hybrid CPU/GPU MoE | Flexible CPU-GPU heterogeneous LLM inference & fine-tuning |
| [Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | 9,933 | C++ | Hybrid CPU/GPU | Hot/cold sparse neuron placement for local LLM serving |
| [FMInference/FlexLLMGen](https://github.com/FMInference/FlexLLMGen) | 9,325 | Python | Multi-Tier Offload | Throughput-oriented GPU/CPU/disk offloading |
| [tile-ai/tilelang](https://github.com/tile-ai/tilelang) | 9,202 | Python | Hetero Kernel DSL | Streamlined kernel DSL for GPU, CPU & accelerators |
| [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) | 8,804 | Rust | Disaggregated Serving | Datacenter-scale distributed inference serving framework |
| [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) | 7,399 | C++ | Disaggregated KV | KVCache-centric serving platform (Kimi) |
| [llm-d/llm-d](https://github.com/llm-d/llm-d) | 5,574 | Python | K8s Hetero Serving | Modern-accelerator disaggregated inference on Kubernetes |
| [iree-org/iree](https://github.com/iree-org/iree) | 4,073 | C++ | Hetero Compiler | Retargetable MLIR compiler & runtime (CPU/GPU/RISC-V/RVV) |
| [HazyResearch/ThunderKittens](https://github.com/HazyResearch/ThunderKittens) | 3,847 | CUDA | GPU Kernels | Tile primitives & ParallelKittens multi-GPU kernels |
| [uccl-project/uccl](https://github.com/uccl-project/uccl) | 1,730 | C++ | Multi-Vendor Comm | Collectives, P2P & EP across NVIDIA, AMD, AWS EFA, Broadcom |
| [ai-dynamo/nixl](https://github.com/ai-dynamo/nixl) | 1,440 | C++ | Hetero Xfer Lib | Point-to-point transfers across HBM, DRAM, SSD, NVLink, IB, EFA |
| [microsoft/mscclpp](https://github.com/microsoft/mscclpp) | 589 | C++ | GPU-Driven Comm | Low-latency GPU-driven collective & P2P stack |
| [HazyResearch/HipKittens](https://github.com/HazyResearch/HipKittens) | 496 | C++ | AMD GPU Kernels | Wave-level AMD CDNA3/CDNA4 kernel primitives |
| [ROCm/iris](https://github.com/ROCm/iris) | 210 | Python | AMD Multi-GPU | Triton-based multi-GPU programming framework |
| [OpenCPIL/prima.cpp](https://github.com/OpenCPIL/prima.cpp) | 156 | C++ | Consumer Hetero | Distributed llama.cpp for 30–70B on home devices |
| [Thesys-lab/Helix-ASPLOS25](https://github.com/Thesys-lab/Helix-ASPLOS25) | 102 | Linear Prog. | Hetero Cluster | Max-flow serving over heterogeneous GPUs & networks |
| [FastLM/CXL-SpecKV](https://github.com/FastLM/CXL-SpecKV) | 49 | C++ | CXL + FPGA | Disaggregated FPGA speculative KV-cache (FPGA'26 Nom.) |
