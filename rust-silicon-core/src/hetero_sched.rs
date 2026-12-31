//! Heterogeneous Earliest Finish Time (HEFT) DAG scheduler (Topcuoglu et al., IEEE TPDS 2002)
//! across an asymmetric 4-device cluster (GPU-B200, GPU-MI300X, NPU-Systolic, CPU-DDR5-AMX)
//! with latency + bandwidth link matrix, compared against single-GPU, round-robin, and
//! communication-blind EST baselines.

#[derive(Debug, Clone)]
pub struct Device {
    pub name: &'static str,
}

#[derive(Debug, Clone)]
pub struct DagNode {
    pub id: usize,
    pub label: &'static str,
    /// Execution time in microseconds on each device.
    pub exec_us: [f64; 4],
}

#[derive(Debug, Clone)]
pub struct DagEdge {
    pub from: usize,
    pub to: usize,
    /// Payload transferred across edge in megabytes.
    pub payload_mb: f64,
}

#[derive(Debug, Clone)]
pub struct ClusterFabric {
    pub name: &'static str,
    /// Link bandwidth matrix in MB/ms (= GB/s). Self-bandwidth is infinite.
    pub bw_gb_s: [[f64; 4]; 4],
    /// Fixed launch/protocol latency in microseconds.
    pub lat_us: [[f64; 4]; 4],
}

impl ClusterFabric {
    pub fn comm_time_us(&self, src: usize, dst: usize, payload_mb: f64) -> f64 {
        if src == dst || payload_mb <= 0.0 {
            return 0.0;
        }
        // payload_mb / (GB/s) * 1000 => microseconds
        self.lat_us[src][dst] + (payload_mb / self.bw_gb_s[src][dst]) * 1000.0
    }
}

#[derive(Debug, Clone)]
struct Interval {
    start: f64,
    end: f64,
}

#[derive(Debug, Clone)]
pub struct ScheduleResult {
    pub policy: &'static str,
    pub makespan_us: f64,
    pub devices_used: usize,
    pub comm_overhead_us: f64,
}

fn find_insertion_slot(busy: &[Interval], ready: f64, dur: f64) -> f64 {
    let mut t = ready;
    for iv in busy {
        if t + dur <= iv.start + 1e-9 {
            return t;
        }
        if t < iv.end {
            t = iv.end;
        }
    }
    t
}

fn insert_interval(busy: &mut Vec<Interval>, start: f64, end: f64) {
    busy.push(Interval { start, end });
    busy.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
}

fn compute_upward_ranks(nodes: &[DagNode], edges: &[DagEdge], fabric: &ClusterFabric) -> Vec<f64> {
    let n = nodes.len();
    let avg_exec: Vec<f64> = nodes
        .iter()
        .map(|nd| nd.exec_us.iter().sum::<f64>() / 4.0)
        .collect();
    let avg_comm = |payload_mb: f64| -> f64 {
        let mut s = 0.0;
        let mut cnt = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    s += fabric.comm_time_us(i, j, payload_mb);
                    cnt += 1.0;
                }
            }
        }
        s / cnt
    };
    let mut rank = vec![0.0; n];
    // Nodes are supplied in topological order; iterate backward.
    for i in (0..n).rev() {
        let mut max_succ = 0.0f64;
        for e in edges.iter().filter(|e| e.from == i) {
            let cand = avg_comm(e.payload_mb) + rank[e.to];
            if cand > max_succ {
                max_succ = cand;
            }
        }
        rank[i] = avg_exec[i] + max_succ;
    }
    rank
}

pub fn schedule_single_gpu(nodes: &[DagNode]) -> ScheduleResult {
    let makespan: f64 = nodes.iter().map(|n| n.exec_us[0]).sum();
    ScheduleResult {
        policy: "single_gpu_b200",
        makespan_us: makespan,
        devices_used: 1,
        comm_overhead_us: 0.0,
    }
}

pub fn schedule_list(
    policy: &'static str,
    nodes: &[DagNode],
    edges: &[DagEdge],
    fabric: &ClusterFabric,
    mode: &str,
) -> ScheduleResult {
    let n = nodes.len();
    let ranks = compute_upward_ranks(nodes, edges, fabric);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ranks[b].partial_cmp(&ranks[a]).unwrap());

    let mut assigned = vec![0usize; n];
    let mut finish = vec![0.0f64; n];
    let mut busy: [Vec<Interval>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut comm_sum = 0.0f64;

    for (step, &u) in order.iter().enumerate() {
        let nd = &nodes[u];
        let mut best_dev = 0usize;
        let mut best_start = f64::INFINITY;
        let mut best_finish = f64::INFINITY;
        let mut best_comm = 0.0f64;

        let devs: Vec<usize> = match mode {
            "round_robin" => vec![step % 4],
            _ => vec![0, 1, 2, 3],
        };

        for d in devs {
            let mut ready = 0.0f64;
            let mut max_c = 0.0f64;
            for e in edges.iter().filter(|e| e.to == u) {
                let c = fabric.comm_time_us(assigned[e.from], d, e.payload_mb);
                let arr = finish[e.from] + c;
                if arr > ready {
                    ready = arr;
                }
                if c > max_c {
                    max_c = c;
                }
            }
            let dur = nd.exec_us[d];
            let start = find_insertion_slot(&busy[d], ready, dur);
            let eft = start + dur;
            // "est_no_comm" chooses device ignoring transfer latency (greedy compute affinity).
            let score = if mode == "est_no_comm" {
                let ready_nocomm = edges
                    .iter()
                    .filter(|e| e.to == u)
                    .map(|e| finish[e.from])
                    .fold(0.0f64, f64::max);
                find_insertion_slot(&busy[d], ready_nocomm, dur) + dur
            } else {
                eft
            };
            let best_score = if mode == "est_no_comm" {
                if best_finish.is_infinite() {
                    f64::INFINITY
                } else {
                    best_finish
                }
            } else {
                best_finish
            };
            if mode == "est_no_comm" {
                if best_dev == 0 && best_start.is_infinite() || score < best_score {
                    // Track real EFT separately after choosing device.
                    best_dev = d;
                    best_start = start;
                    best_finish = score;
                    best_comm = max_c;
                }
            } else if eft < best_finish {
                best_dev = d;
                best_start = start;
                best_finish = eft;
                best_comm = max_c;
            }
        }
        // For est_no_comm, commit at real EFT including actual transfer time.
        let real_finish = best_start + nd.exec_us[best_dev];
        assigned[u] = best_dev;
        finish[u] = real_finish;
        comm_sum += best_comm;
        insert_interval(&mut busy[best_dev], best_start, real_finish);
    }

    let makespan = finish.iter().copied().fold(0.0f64, f64::max);
    let mut used = [false; 4];
    for &d in &assigned {
        used[d] = true;
    }
    let devices_used = used.iter().filter(|&&b| b).count();

    ScheduleResult {
        policy,
        makespan_us: makespan,
        devices_used,
        comm_overhead_us: comm_sum,
    }
}

fn build_inference_dag(comm_scale: f64) -> (Vec<DagNode>, Vec<DagEdge>) {
    // 8-node heterogeneous LLM + MoE + RAG + Verifier pipeline DAG (topological order).
    // Device order: [GPU-B200, GPU-MI300X, NPU-Systolic, CPU-DDR5-AMX]
    let nodes = vec![
        DagNode { id: 0, label: "tokenize_embed_lookup", exec_us: [95.0, 105.0, 160.0, 42.0] },
        DagNode { id: 1, label: "prefill_attn_branch_a", exec_us: [260.0, 290.0, 235.0, 1180.0] },
        DagNode { id: 2, label: "prefill_attn_branch_b", exec_us: [260.0, 285.0, 240.0, 1200.0] },
        DagNode { id: 3, label: "rag_bm25_cpu_rerank",   exec_us: [310.0, 320.0, 480.0, 75.0] },
        DagNode { id: 4, label: "moe_hot_experts_gemm",  exec_us: [210.0, 195.0, 225.0, 960.0] },
        DagNode { id: 5, label: "moe_cold_experts_off",  exec_us: [240.0, 225.0, 310.0, 190.0] },
        DagNode { id: 6, label: "kv_quant_nvfp4_pack",   exec_us: [110.0, 115.0, 145.0, 180.0] },
        DagNode { id: 7, label: "spec_verify_sample",    exec_us: [120.0, 125.0, 175.0, 160.0] },
    ];
    let edges = vec![
        DagEdge { from: 0, to: 1, payload_mb: 2.0 * comm_scale },
        DagEdge { from: 0, to: 2, payload_mb: 2.0 * comm_scale },
        DagEdge { from: 0, to: 3, payload_mb: 0.4 * comm_scale },
        DagEdge { from: 1, to: 4, payload_mb: 4.0 * comm_scale },
        DagEdge { from: 2, to: 5, payload_mb: 4.0 * comm_scale },
        DagEdge { from: 3, to: 6, payload_mb: 0.8 * comm_scale },
        DagEdge { from: 4, to: 6, payload_mb: 3.0 * comm_scale },
        DagEdge { from: 5, to: 6, payload_mb: 3.0 * comm_scale },
        DagEdge { from: 6, to: 7, payload_mb: 2.5 * comm_scale },
    ];
    (nodes, edges)
}

pub struct HeteroBenchSuite {
    pub fast_fabric_single: ScheduleResult,
    pub fast_fabric_rr: ScheduleResult,
    pub fast_fabric_est_nocomm: ScheduleResult,
    pub fast_fabric_heft: ScheduleResult,
    pub slow_fabric_single: ScheduleResult,
    pub slow_fabric_rr: ScheduleResult,
    pub slow_fabric_est_nocomm: ScheduleResult,
    pub slow_fabric_heft: ScheduleResult,
}

pub fn run_hetero_sched_bench() -> HeteroBenchSuite {
    // Fast intra-rack fabric: NVLink / UALink / CXL 3.0 class (900, 450, 128 GB/s)
    let fast_fabric = ClusterFabric {
        name: "nvlink_ualink_cxl3",
        bw_gb_s: [
            [1e9, 450.0, 300.0, 128.0],
            [450.0, 1e9, 250.0, 128.0],
            [300.0, 250.0, 1e9, 128.0],
            [128.0, 128.0, 128.0, 1e9],
        ],
        lat_us: [
            [0.0, 2.5, 4.0, 3.0],
            [2.5, 0.0, 4.5, 3.0],
            [4.0, 4.5, 0.0, 3.5],
            [3.0, 3.0, 3.5, 0.0],
        ],
    };

    // High-CCR failure fabric: PCIe Gen3 / commodity Ethernet (12-16 GB/s, 35-60 us RTT)
    let slow_fabric = ClusterFabric {
        name: "pcie3_eth_high_ccr",
        bw_gb_s: [
            [1e9, 12.0, 10.0, 16.0],
            [12.0, 1e9, 10.0, 16.0],
            [10.0, 10.0, 1e9, 16.0],
            [16.0, 16.0, 16.0, 1e9],
        ],
        lat_us: [
            [0.0, 55.0, 60.0, 35.0],
            [55.0, 0.0, 60.0, 35.0],
            [60.0, 60.0, 0.0, 35.0],
            [35.0, 35.0, 35.0, 0.0],
        ],
    };

    let (nodes_fast, edges_fast) = build_inference_dag(1.0);
    let (nodes_slow, edges_slow) = build_inference_dag(4.0);

    HeteroBenchSuite {
        fast_fabric_single: schedule_single_gpu(&nodes_fast),
        fast_fabric_rr: schedule_list("round_robin", &nodes_fast, &edges_fast, &fast_fabric, "round_robin"),
        fast_fabric_est_nocomm: schedule_list("est_no_comm", &nodes_fast, &edges_fast, &fast_fabric, "est_no_comm"),
        fast_fabric_heft: schedule_list("heft", &nodes_fast, &edges_fast, &fast_fabric, "heft"),
        slow_fabric_single: schedule_single_gpu(&nodes_slow),
        slow_fabric_rr: schedule_list("round_robin", &nodes_slow, &edges_slow, &slow_fabric, "round_robin"),
        slow_fabric_est_nocomm: schedule_list("est_no_comm", &nodes_slow, &edges_slow, &slow_fabric, "est_no_comm"),
        slow_fabric_heft: schedule_list("heft", &nodes_slow, &edges_slow, &slow_fabric, "heft"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heft_beats_single_gpu_and_rr_on_fast_fabric() {
        let s = run_hetero_sched_bench();
        assert!(s.fast_fabric_heft.makespan_us < s.fast_fabric_single.makespan_us);
        assert!(s.fast_fabric_heft.makespan_us < s.fast_fabric_rr.makespan_us);
    }

    #[test]
    fn heft_avoids_comm_collapse_on_slow_fabric() {
        let s = run_hetero_sched_bench();
        assert!(s.slow_fabric_rr.makespan_us > s.slow_fabric_est_nocomm.makespan_us);
        assert!(s.slow_fabric_heft.makespan_us < s.slow_fabric_est_nocomm.makespan_us);
        // Honest finding: greedy classic HEFT still trails single_gpu_b200 under extreme CCR
        // because node 0 (embed lookup) gets placed on CPU before considering its 8 MB fan-out.
        assert!(s.slow_fabric_heft.makespan_us > s.slow_fabric_single.makespan_us);
    }
}
