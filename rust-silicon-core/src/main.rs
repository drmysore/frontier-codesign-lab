pub mod agent_ledger;
pub mod hetero_sched;
pub mod quant;
pub mod rtl_check;
pub mod sha256;

use std::env;
use std::fs;
use std::process;

fn fmt_sched(s: &hetero_sched::ScheduleResult) -> String {
    format!(
        r#"{{"policy":"{}","makespan_us":{:.2},"devices_used":{},"comm_overhead_us":{:.2}}}"#,
        s.policy, s.makespan_us, s.devices_used, s.comm_overhead_us
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "bench" => {
            let q = quant::run_quant_benchmarks();
            let a = agent_ledger::run_agent_security_probes();
            let h = hetero_sched::run_hetero_sched_bench();
            let out = format!(
                r#"{{
  "quant": {{
    "gaussian_mxfp4_sqnr_db": {:.3},
    "gaussian_nvfp4_sqnr_db": {:.3},
    "gaussian_wht_mxfp4_sqnr_db": {:.3},
    "outlier_mxfp4_sqnr_db": {:.3},
    "outlier_nvfp4_sqnr_db": {:.3},
    "outlier_wht_mxfp4_sqnr_db": {:.3},
    "fuzz_total_vectors": {},
    "fuzz_clean_mismatches_14b": {},
    "fuzz_wraparounds_13b": {},
    "fuzz_max_abs_acc_x4": {},
    "fuzz_first_wrap_true": {},
    "fuzz_first_wrap_13b": {}
  }},
  "agent_harness": {{
    "chain_len": {},
    "valid_claim_passed": {},
    "hallucinated_claim_caught": {},
    "stale_replay_caught": {},
    "tamper_detected_at_block": {},
    "egress_blocked": {},
    "traversal_blocked": {}
  }},
  "hetero_sched": {{
    "fast_fabric_nvlink_ualink_cxl3": {{
      "single_gpu": {},
      "round_robin": {},
      "est_no_comm": {},
      "heft": {}
    }},
    "slow_fabric_pcie3_eth_failure": {{
      "single_gpu": {},
      "round_robin": {},
      "est_no_comm": {},
      "heft": {}
    }}
  }}
}}"#,
                q.gaussian_mxfp4_sqnr_db,
                q.gaussian_nvfp4_sqnr_db,
                q.gaussian_wht_mxfp4_sqnr_db,
                q.outlier_mxfp4_sqnr_db,
                q.outlier_nvfp4_sqnr_db,
                q.outlier_wht_mxfp4_sqnr_db,
                q.fuzz.total_vectors,
                q.fuzz.clean_mismatches_14b,
                q.fuzz.wraparounds_13b,
                q.fuzz.max_abs_acc_x4,
                q.fuzz.first_wrap_true,
                q.fuzz.first_wrap_13b,
                a.chain_len,
                a.valid_claim_passed,
                a.hallucinated_claim_caught,
                a.stale_replay_caught,
                a.tamper_detected_at_block
                    .map(|i| i.to_string())
                    .unwrap_or_else(|| "null".to_string()),
                a.egress_blocked,
                a.traversal_blocked,
                fmt_sched(&h.fast_fabric_single),
                fmt_sched(&h.fast_fabric_rr),
                fmt_sched(&h.fast_fabric_est_nocomm),
                fmt_sched(&h.fast_fabric_heft),
                fmt_sched(&h.slow_fabric_single),
                fmt_sched(&h.slow_fabric_rr),
                fmt_sched(&h.slow_fabric_est_nocomm),
                fmt_sched(&h.slow_fabric_heft)
            );
            println!("{out}");
        }
        "sv-check" => {
            let mut sarif_mode = false;
            let mut today = "2026-12-30".to_string();
            let mut files = Vec::new();
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--sarif" {
                    sarif_mode = true;
                } else if args[i] == "--today" && i + 1 < args.len() {
                    today = args[i + 1].clone();
                    i += 1;
                } else {
                    files.push(args[i].clone());
                }
                i += 1;
            }
            if files.is_empty() {
                eprintln!("usage: fcl-silicon sv-check [--sarif] [--today YYYY-MM-DD] <file.sv>...");
                process::exit(2);
            }
            let mut all_diags = Vec::new();
            for f in &files {
                let src = fs::read_to_string(f).unwrap_or_else(|e| {
                    eprintln!("failed to read {f}: {e}");
                    process::exit(2);
                });
                all_diags.extend(rtl_check::lint_sv(f, &src, &today));
            }
            if sarif_mode {
                print!("{}", rtl_check::to_sarif_v210(&all_diags));
            } else {
                for d in &all_diags {
                    print!("{}", rtl_check::format_rustc_style(d));
                }
                eprintln!("sv-check: {} diagnostic(s) across {} file(s)", all_diags.len(), files.len());
            }
            if all_diags.iter().any(|d| d.severity == rtl_check::Severity::Error) {
                process::exit(1);
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}'. expected 'bench' or 'sv-check'.");
            process::exit(2);
        }
    }
}
