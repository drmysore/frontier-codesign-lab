//! Least-privilege AI coding agent harness: scoped HMAC-SHA256 capability tokens,
//! hash-chained audit ledger, tamper detection, and claim-evidence verification gate.

use crate::sha256::{ct_eq, hex_encode, hmac_sha256, sha256};

#[derive(Debug, Clone)]
pub struct CapabilityToken {
    pub agent_id: String,
    pub allowed_prefixes: Vec<String>,
    pub allow_egress: bool,
    pub expires_epoch: u64,
    pub signature: [u8; 32],
}

impl CapabilityToken {
    fn canonical(&self) -> String {
        format!(
            "agent={}|prefixes={}|egress={}|exp={}",
            self.agent_id,
            self.allowed_prefixes.join(","),
            self.allow_egress,
            self.expires_epoch
        )
    }

    pub fn issue(
        secret: &[u8],
        agent_id: &str,
        allowed_prefixes: Vec<String>,
        allow_egress: bool,
        expires_epoch: u64,
    ) -> Self {
        let mut tok = Self {
            agent_id: agent_id.to_string(),
            allowed_prefixes,
            allow_egress,
            expires_epoch,
            signature: [0u8; 32],
        };
        tok.signature = hmac_sha256(secret, tok.canonical().as_bytes());
        tok
    }

    pub fn authorize(&self, secret: &[u8], path: &str, needs_egress: bool, now_epoch: u64) -> Result<(), &'static str> {
        let expected = hmac_sha256(secret, self.canonical().as_bytes());
        if !ct_eq(&self.signature, &expected) {
            return Err("invalid_token_signature");
        }
        if now_epoch > self.expires_epoch {
            return Err("token_expired");
        }
        if needs_egress && !self.allow_egress {
            return Err("egress_denied");
        }
        if path.contains("..") {
            return Err("path_traversal_denied");
        }
        if !self.allowed_prefixes.iter().any(|p| path.starts_with(p)) {
            return Err("path_scope_denied");
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub index: usize,
    pub timestamp: u64,
    pub agent_id: String,
    pub action: String,
    pub artifact_hash: String,
    pub exit_ok: bool,
    pub prev_hash: String,
    pub entry_hash: String,
}

pub struct AuditLedger {
    pub entries: Vec<LedgerEntry>,
}

impl AuditLedger {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    fn compute_hash(
        index: usize,
        timestamp: u64,
        agent_id: &str,
        action: &str,
        artifact_hash: &str,
        exit_ok: bool,
        prev_hash: &str,
    ) -> String {
        let payload = format!(
            "{index}|{timestamp}|{agent_id}|{action}|{artifact_hash}|{exit_ok}|{prev_hash}"
        );
        hex_encode(&sha256(payload.as_bytes()))
    }

    pub fn append(&mut self, timestamp: u64, agent_id: &str, action: &str, artifact_bytes: &[u8], exit_ok: bool) -> String {
        let index = self.entries.len();
        let prev_hash = self
            .entries
            .last()
            .map(|e| e.entry_hash.clone())
            .unwrap_or_else(|| "0".repeat(64));
        let artifact_hash = hex_encode(&sha256(artifact_bytes));
        let entry_hash = Self::compute_hash(index, timestamp, agent_id, action, &artifact_hash, exit_ok, &prev_hash);
        self.entries.push(LedgerEntry {
            index,
            timestamp,
            agent_id: agent_id.to_string(),
            action: action.to_string(),
            artifact_hash,
            exit_ok,
            prev_hash,
            entry_hash: entry_hash.clone(),
        });
        entry_hash
    }

    /// Returns Ok(()) if intact, or Err((block_index, reason)).
    pub fn verify_chain(&self) -> Result<(), (usize, &'static str)> {
        let mut expected_prev = "0".repeat(64);
        for (i, e) in self.entries.iter().enumerate() {
            if e.index != i {
                return Err((i, "index_mismatch"));
            }
            if e.prev_hash != expected_prev {
                return Err((i, "prev_hash_broken"));
            }
            let recomputed = Self::compute_hash(
                e.index,
                e.timestamp,
                &e.agent_id,
                &e.action,
                &e.artifact_hash,
                e.exit_ok,
                &e.prev_hash,
            );
            if recomputed != e.entry_hash {
                return Err((i, "entry_hash_tampered"));
            }
            expected_prev = e.entry_hash.clone();
        }
        Ok(())
    }

    /// Anti-hallucination gate: a claimed PR pass must match a real passing ledger record
    /// whose artifact hash matches the exact digest and whose timestamp is >= min_fresh_ts.
    pub fn verify_claim(&self, action: &str, claimed_artifact_hash: &str, min_fresh_ts: u64) -> Result<usize, &'static str> {
        self.verify_chain().map_err(|_| "ledger_integrity_failed")?;
        for e in self.entries.iter().rev() {
            if e.action == action && e.artifact_hash == claimed_artifact_hash {
                if !e.exit_ok {
                    return Err("claim_cites_failed_run");
                }
                if e.timestamp < min_fresh_ts {
                    return Err("claim_cites_stale_artifact");
                }
                return Ok(e.index);
            }
        }
        Err("ungrounded_claim_no_ledger_entry")
    }
}

impl Default for AuditLedger {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
pub struct AgentProbeReport {
    pub chain_len: usize,
    pub valid_claim_passed: bool,
    pub hallucinated_claim_caught: bool,
    pub stale_replay_caught: bool,
    pub tamper_detected_at_block: Option<usize>,
    pub egress_blocked: bool,
    pub traversal_blocked: bool,
}

pub fn run_agent_security_probes() -> AgentProbeReport {
    let secret = b"ephemeral-sandbox-hmac-key-2026";
    let tok = CapabilityToken::issue(secret, "rtl-agent-01", vec!["rtl/".into(), "sva/".into()], false, 1000);
    let egress_blocked = tok.authorize(secret, "rtl/pe.sv", true, 500) == Err("egress_denied");
    let traversal_blocked = tok.authorize(secret, "rtl/../etc/passwd", false, 500) == Err("path_traversal_denied");

    let mut ledger = AuditLedger::new();
    let old_bytes = b"verilator_run_old: pass";
    let old_hash = hex_encode(&sha256(old_bytes));
    ledger.append(100, "rtl-agent-01", "sv_lint", old_bytes, true);
    let new_bytes = b"cargo_test_nvfp4: 5 passed, 0 failed";
    let new_hash = hex_encode(&sha256(new_bytes));
    ledger.append(200, "rtl-agent-01", "unit_test", new_bytes, true);

    let valid_claim_passed = ledger.verify_claim("unit_test", &new_hash, 150).is_ok();
    let hallucinated_claim_caught =
        ledger.verify_claim("unit_test", &"f".repeat(64), 150) == Err("ungrounded_claim_no_ledger_entry");
    let stale_replay_caught =
        ledger.verify_claim("sv_lint", &old_hash, 150) == Err("claim_cites_stale_artifact");

    // Flip a single field in block 0 and confirm deterministic tamper detection.
    ledger.entries[0].action = "sv_lint_forged".to_string();
    let tamper_detected_at_block = match ledger.verify_chain() {
        Err((idx, _)) => Some(idx),
        Ok(()) => None,
    };

    AgentProbeReport {
        chain_len: ledger.entries.len(),
        valid_claim_passed,
        hallucinated_claim_caught,
        stale_replay_caught,
        tamper_detected_at_block,
        egress_blocked,
        traversal_blocked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_catch_all_attacks() {
        let p = run_agent_security_probes();
        assert!(p.valid_claim_passed);
        assert!(p.hallucinated_claim_caught);
        assert!(p.stale_replay_caught);
        assert_eq!(p.tamper_detected_at_block, Some(0));
        assert!(p.egress_blocked);
        assert!(p.traversal_blocked);
    }
}
