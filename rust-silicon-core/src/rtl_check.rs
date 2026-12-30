//! Zero-dependency SystemVerilog / SVA static linter, inline expiring waiver
//! validator (SV001-SV007), rustc-style span formatter, and SARIF v2.1.0 emitter.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }

    pub fn sarif_level(&self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub rule: &'static str,
    pub severity: Severity,
    pub message: String,
    pub snippet: String,
}

fn parse_waiver_expiry(line: &str, rule: &str) -> Option<(String, String)> {
    // Format: // waive(SV001, owner=alice, expires=2027-06-30)
    let marker = "waive(";
    let idx = line.find(marker)?;
    let rest = &line[idx + marker.len()..];
    let end = rest.find(')')?;
    let body = &rest[..end];
    let mut parts = body.split(',').map(|s| s.trim());
    let target_rule = parts.next()?;
    if target_rule != rule {
        return None;
    }
    let mut owner = String::new();
    let mut expires = String::new();
    for p in parts {
        if let Some(v) = p.strip_prefix("owner=") {
            owner = v.trim().to_string();
        } else if let Some(v) = p.strip_prefix("expires=") {
            expires = v.trim().to_string();
        }
    }
    Some((owner, expires))
}

fn is_valid_iso_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

/// Lint a SystemVerilog source buffer against SV001-SV007.
pub fn lint_sv(file: &str, src: &str, today: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut in_always_ff = false;
    let mut ff_depth: i32 = 0;
    let mut in_always_comb = false;
    let mut comb_depth: i32 = 0;
    let mut comb_has_case = false;
    let mut comb_has_default = false;
    let mut has_cdc_sync = src.contains("cdc_sync") || src.contains("sync_ff");

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let code = raw_line.split("//").next().unwrap_or("");
        let trimmed = code.trim();

        // Validate inline waivers even if no violation occurs on same line (SV006).
        if let Some(w_idx) = raw_line.find("waive(") {
            let rest = &raw_line[w_idx + 6..];
            if let Some(end) = rest.find(')') {
                let target = rest[..end].split(',').next().unwrap_or("").trim();
                if let Some((owner, expires)) = parse_waiver_expiry(raw_line, target) {
                    if owner.is_empty() || !is_valid_iso_date(&expires) || expires.as_str() < today {
                        diags.push(Diagnostic {
                            file: file.to_string(),
                            line: line_no,
                            col: w_idx + 1,
                            rule: "SV006",
                            severity: Severity::Error,
                            message: format!(
                                "invalid or expired waiver for {target} (owner='{owner}', expires='{expires}', today='{today}')"
                            ),
                            snippet: raw_line.to_string(),
                        });
                    }
                }
            }
        }

        let is_waived = |rule: &str| -> bool {
            if let Some((owner, expires)) = parse_waiver_expiry(raw_line, rule) {
                !owner.is_empty() && is_valid_iso_date(&expires) && expires.as_str() >= today
            } else {
                false
            }
        };

        // Track always_ff blocks for SV001 (blocking assignment in sequential logic).
        if trimmed.contains("always_ff") {
            in_always_ff = true;
            ff_depth = 0;
        }
        if in_always_ff {
            ff_depth += trimmed.matches("begin").count() as i32;
            ff_depth -= trimmed.matches("end").count() as i32;
            if let Some(eq_col) = code.find('=') {
                let prev = code.as_bytes().get(eq_col.saturating_sub(1)).copied().unwrap_or(b' ');
                let next = code.as_bytes().get(eq_col + 1).copied().unwrap_or(b' ');
                let is_blocking_assign = !matches!(prev, b'<' | b'=' | b'!' | b'>')
                    && next != b'='
                    && !trimmed.starts_with("for ");
                if is_blocking_assign && !is_waived("SV001") {
                    diags.push(Diagnostic {
                        file: file.to_string(),
                        line: line_no,
                        col: eq_col + 1,
                        rule: "SV001",
                        severity: Severity::Error,
                        message: "blocking assignment '=' inside always_ff; use '<='".to_string(),
                        snippet: raw_line.to_string(),
                    });
                }
            }
            if ff_depth <= 0 && (trimmed.contains("end") || trimmed.ends_with(';')) {
                in_always_ff = false;
            }
        }

        // Track always_comb case statements for SV002 (missing default -> latch risk).
        if trimmed.contains("always_comb") {
            in_always_comb = true;
            comb_depth = 0;
            comb_has_case = false;
            comb_has_default = false;
        }
        if in_always_comb {
            comb_depth += trimmed.matches("begin").count() as i32;
            comb_depth -= trimmed.matches("end").count() as i32;
            if trimmed.starts_with("case") || trimmed.starts_with("casez") || trimmed.starts_with("casex") {
                comb_has_case = true;
            }
            if trimmed.starts_with("default") {
                comb_has_default = true;
            }
            if trimmed.starts_with("endcase") && comb_has_case && !comb_has_default && !is_waived("SV002") {
                diags.push(Diagnostic {
                    file: file.to_string(),
                    line: line_no,
                    col: 1,
                    rule: "SV002",
                    severity: Severity::Warning,
                    message: "case inside always_comb is missing a default branch (latch risk)".to_string(),
                    snippet: raw_line.to_string(),
                });
            }
            if comb_depth <= 0 && trimmed.contains("end") {
                in_always_comb = false;
            }
        }

        // SV003: Unlabeled SVA assert property.
        if trimmed.contains("assert property") && !trimmed.contains(':') && !is_waived("SV003") {
            diags.push(Diagnostic {
                file: file.to_string(),
                line: line_no,
                col: 1,
                rule: "SV003",
                severity: Severity::Warning,
                message: "SVA assert property should carry an explicit label (e.g. a_no_overflow:)".to_string(),
                snippet: raw_line.to_string(),
            });
        }

        // SV004: Legacy non-deterministic $random in DV.
        if let Some(col) = code.find("$random") {
            if !code[col..].starts_with("$random_range") && !is_waived("SV004") {
                diags.push(Diagnostic {
                    file: file.to_string(),
                    line: line_no,
                    col: col + 1,
                    rule: "SV004",
                    severity: Severity::Warning,
                    message: "unseeded $random hurts reproducibility; use $urandom(seed) or constrained rand".to_string(),
                    snippet: raw_line.to_string(),
                });
            }
        }

        // SV005: Unsynchronized CDC marker (crossing comment without sync module).
        if raw_line.contains("CDC_CROSSING") && !has_cdc_sync && !is_waived("SV005") {
            diags.push(Diagnostic {
                file: file.to_string(),
                line: line_no,
                col: 1,
                rule: "SV005",
                severity: Severity::Error,
                message: "CDC_CROSSING signal lacks a recognized synchronizer (cdc_sync / sync_ff)".to_string(),
                snippet: raw_line.to_string(),
            });
            has_cdc_sync = true; // report once per file block
        }

        // SV007: Narrow 13-bit signed accumulator warning for 32-lane E2M1 dot products.
        if code.contains("logic signed [12:0]") && src.contains("LANES = 32") && !is_waived("SV007") {
            diags.push(Diagnostic {
                file: file.to_string(),
                line: line_no,
                col: 1,
                rule: "SV007",
                severity: Severity::Error,
                message: "13-bit signed accumulator overflows 32-lane E2M1*E2M1 (max |acc_x4|=4608 > 4095); use [13:0]".to_string(),
                snippet: raw_line.to_string(),
            });
        }
    }

    diags
}

pub fn format_rustc_style(d: &Diagnostic) -> String {
    let caret_pad = " ".repeat(d.col.saturating_sub(1));
    format!(
        "{}[{}]: {}\n --> {}:{}:{}\n  |\n{:>3} | {}\n  | {}^\n",
        d.severity.as_str(),
        d.rule,
        d.message,
        d.file,
        d.line,
        d.col,
        d.line,
        d.snippet,
        caret_pad
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn to_sarif_v210(diags: &[Diagnostic]) -> String {
    let mut results = Vec::with_capacity(diags.len());
    for d in diags {
        results.push(format!(
            r#"        {{"ruleId":"{}","level":"{}","message":{{"text":"{}"}},"locations":[{{"physicalLocation":{{"artifactLocation":{{"uri":"{}"}},"region":{{"startLine":{},"startColumn":{}}}}}}}]}}"#,
            json_escape(d.rule),
            d.severity.sarif_level(),
            json_escape(&d.message),
            json_escape(&d.file),
            d.line,
            d.col
        ));
    }
    format!(
        "{{\n  \"$schema\": \"https://json.schemastore.org/sarif-2.1.0.json\",\n  \"version\": \"2.1.0\",\n  \"runs\": [{{\n    \"tool\": {{\"driver\": {{\"name\": \"fcl-silicon-sv\", \"version\": \"0.1.0\"}}}},\n    \"results\": [\n{}\n    ]\n  }}]\n}}\n",
        results.join(",\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_blocking_ff_latch_and_expired_waiver() {
        let src = r#"
module bad;
  always_ff @(posedge clk) begin
    q = d;
  end
  always_ff @(posedge clk) begin
    r = d; // waive(SV001, owner=alice, expires=2025-01-01)
  end
  always_comb begin
    case (sel)
      1'b0: y = a;
    endcase
  end
endmodule
"#;
        let diags = lint_sv("bad.sv", src, "2026-12-30");
        let rules: Vec<&str> = diags.iter().map(|d| d.rule).collect();
        assert!(rules.contains(&"SV001"));
        assert!(rules.contains(&"SV006"));
        assert!(rules.contains(&"SV002"));
        let sarif = to_sarif_v210(&diags);
        assert!(sarif.contains("\"version\": \"2.1.0\""));
    }

    #[test]
    fn active_waiver_suppresses_rule() {
        let src = r#"
module ok;
  always_ff @(posedge clk) begin
    q = d; // waive(SV001, owner=drmysore, expires=2027-06-30)
  end
endmodule
"#;
        let diags = lint_sv("ok.sv", src, "2026-12-30");
        assert!(diags.is_empty(), "expected no diagnostics, got {:?}", diags);
    }

    #[test]
    fn catches_32lane_13bit_overflow_bug() {
        let src = "parameter int LANES = 32;\nlogic signed [12:0] acc_x4;\n";
        let diags = lint_sv("bug.sv", src, "2026-12-30");
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].rule, "SV007");
    }
}
