use crate::llm::{AgenticLlm, Tier2AuditReport};
use crate::storage::{EvalDocResultRecord, EvalRunRecord, EvalTelemetryStore, SagStore};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier1Report {
    pub run_id: String,
    pub passed: bool,
    pub leaked_marker_count: usize,
    pub orphaned_provisional_count: usize,
    pub total_final_passages: usize,
    pub under_min_floor: usize,
    pub over_max_cap: usize,
    pub guardrail_compliance_pct: f64,
    pub passages_count: usize,
    pub fts_count: usize,
    pub fts_drift: i64,
    pub queue_failed_count: usize,
    pub queue_total_count: usize,
    pub queue_failure_rate_pct: f64,
    pub lineage_mismatch_count: usize,
    pub structural_integrity_pct: f64,
    pub remediation_hints: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2AggregateReport {
    pub run_id: String,
    pub judge_model: String,
    pub passed: bool,
    pub docs_audited: usize,
    pub severed_boundary_rate_pct: f64,
    pub heading_accuracy_pct: f64,
    pub intact_claim_rate_pct: f64,
    pub corrupted_claim_rate_pct: f64,
    pub boilerplate_noise_rate_pct: f64,
    pub topic_dilution_rate_pct: f64,
    pub doc_reports: Vec<Tier2AuditReport>,
    pub remediation_hints: Vec<String>,
}

/// Run Tier 1 Deterministic Quality Gate (all 6 SQLite WAL audit queries + syntax balance checks).
pub fn run_tier1_gate(
    store: &SagStore,
    telemetry: Option<&EvalTelemetryStore>,
    pipeline_ver: &str,
) -> Result<Tier1Report> {
    let conn = store.open_read_conn()?;

    // Query 1: Marker Sanitization Check (must be 0)
    let leaked_marker_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM passages WHERE body GLOB '*[[]B[0-9]*]*'",
        [],
        |r| r.get(0),
    )?;

    // Query 2: Atomic Hot-Swap State Hygiene (must be 0)
    let orphaned_provisional_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM passages p
         JOIN enrichment_queue q ON p.doc_id = q.doc_id AND p.block_id = q.block_id
         WHERE q.state = 'done' AND p.status = 'provisional'",
        [],
        |r| r.get(0),
    )?;

    // Query 3: Guardrail Compliance Check (400 - 3,000 chars for multi-passage docs)
    let (total_final, under_min, over_max, compliance_pct): (i64, i64, i64, f64) = conn.query_row(
        "WITH doc_counts AS (
            SELECT doc_id, COUNT(*) AS p_cnt FROM passages WHERE status = 'final' GROUP BY doc_id
         )
         SELECT
            COUNT(*),
            COALESCE(SUM(CASE WHEN p.char_len < 400 AND d.p_cnt > 1 THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN p.char_len > 3000 THEN 1 ELSE 0 END), 0),
            COALESCE(ROUND(
                100.0 * SUM(CASE WHEN (p.char_len BETWEEN 400 AND 3000) OR d.p_cnt = 1 THEN 1 ELSE 0 END)
                / NULLIF(COUNT(*), 0), 2
            ), 100.0)
         FROM passages p
         JOIN doc_counts d ON p.doc_id = d.doc_id
         WHERE p.status = 'final'",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;

    // Query 4: FTS5 External-Content Parity Check (must be 0)
    let (passages_count, fts_count, fts_drift): (i64, i64, i64) = conn.query_row(
        "SELECT
            (SELECT COUNT(*) FROM passages),
            (SELECT COUNT(*) FROM passages_fts),
            (SELECT COUNT(*) FROM passages) - (SELECT COUNT(*) FROM passages_fts)",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;

    // Query 5: Enrichment Queue Health
    let queue_health = store.get_queue_health()?;
    let queue_total =
        queue_health.pending + queue_health.processing + queue_health.done + queue_health.failed;
    let queue_failure_rate_pct = if queue_total > 0 {
        (queue_health.failed as f64 / queue_total as f64) * 100.0
    } else {
        0.0
    };

    // Query 6: Heading Lineage Preservation Check (must be 0)
    let lineage_mismatch_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM passages p
         JOIN enrichment_queue q ON p.doc_id = q.doc_id AND p.block_id = q.block_id
         WHERE q.state = 'done'
           AND p.status = 'final'
           AND COALESCE(p.heading_lineage, '') != COALESCE(q.heading_lineage, '')",
        [],
        |r| r.get(0),
    )?;

    // Structural Integrity Check: balanced triple backtick fences across all passages
    let all_passages = store.list_passages(None)?;
    let mut fenced_total = 0usize;
    let mut fenced_balanced = 0usize;
    for p in &all_passages {
        let fences = p.body.matches("```").count();
        if fences > 0 {
            fenced_total += 1;
            if fences % 2 == 0 {
                fenced_balanced += 1;
            }
        }
    }
    let structural_integrity_pct = if fenced_total > 0 {
        (fenced_balanced as f64 / fenced_total as f64) * 100.0
    } else {
        100.0
    };

    let mut hints = Vec::new();
    if leaked_marker_count > 0 {
        hints.push("P0: Leaked [B#] markers found — check Phase B strip_markers() sanitizer.".to_string());
    }
    if orphaned_provisional_count > 0 {
        hints.push("P0: Orphaned provisional rows found after enrichment_queue='done' — audit commit_phase_b_swap().".to_string());
    }
    if lineage_mismatch_count > 0 {
        hints.push("P0: Phase B passages lost or mismatched heading_lineage — verify enrichment_queue inheritance.".to_string());
    }
    if fts_drift != 0 {
        hints.push("P0: passages_fts out of sync with passages — verify SQLite AFTER INSERT/DELETE/UPDATE triggers.".to_string());
    }
    if compliance_pct < 95.0 && total_final > 0 {
        hints.push("Guardrail compliance < 95% — tune Phase A/B min-floor (400) or max-cap (3,000) guardrails.".to_string());
    }
    if queue_failure_rate_pct >= 1.0 {
        hints.push("Queue failure rate >= 1% — check Gemini Decision API key/quota and enrichment_queue error_msg.".to_string());
    }

    let passed = leaked_marker_count == 0
        && orphaned_provisional_count == 0
        && fts_drift == 0
        && lineage_mismatch_count == 0
        && (total_final == 0 || compliance_pct >= 95.0)
        && queue_failure_rate_pct < 1.0
        && structural_integrity_pct >= 97.0;

    let run_id = format!("t1_{}", &Uuid::new_v4().to_string()[..8]);
    let report = Tier1Report {
        run_id: run_id.clone(),
        passed,
        leaked_marker_count: leaked_marker_count as usize,
        orphaned_provisional_count: orphaned_provisional_count as usize,
        total_final_passages: total_final as usize,
        under_min_floor: under_min as usize,
        over_max_cap: over_max as usize,
        guardrail_compliance_pct: compliance_pct,
        passages_count: passages_count as usize,
        fts_count: fts_count as usize,
        fts_drift,
        queue_failed_count: queue_health.failed,
        queue_total_count: queue_total,
        queue_failure_rate_pct,
        lineage_mismatch_count: lineage_mismatch_count as usize,
        structural_integrity_pct,
        remediation_hints: hints,
    };

    if let Some(tel) = telemetry {
        let run = EvalRunRecord {
            run_id,
            pipeline_ver: pipeline_ver.to_string(),
            tier: "tier1".to_string(),
            judge_model: None,
            started_at: Utc::now().timestamp(),
            passed,
            summary_json: serde_json::to_string(&report)?,
        };
        tel.record_run(&run, &[])?;
    }

    Ok(report)
}

/// Run Tier 2 LLM-as-a-Judge Gate on sampled ingested documents and log into `eval_telemetry.db`.
pub async fn run_tier2_gate(
    store: &SagStore,
    llm: &dyn AgenticLlm,
    judge_model_name: &str,
    telemetry: Option<&EvalTelemetryStore>,
    pipeline_ver: &str,
    max_docs: usize,
) -> Result<Tier2AggregateReport> {
    let docs = store.list_documents()?;
    let run_id = format!("t2_{}", &Uuid::new_v4().to_string()[..8]);

    let mut doc_reports = Vec::new();
    let mut doc_records = Vec::new();

    let mut total_boundaries = 0usize;
    let mut severed_boundaries = 0usize;
    let mut total_passages = 0usize;
    let mut heading_mismatches = 0usize;
    let mut total_claims = 0usize;
    let mut intact_claims = 0usize;
    let mut corrupted_claims = 0usize;
    let mut total_chars = 0usize;
    let mut boilerplate_chars = 0usize;
    let mut diluted_passages = 0usize;

    for doc in docs.into_iter().take(max_docs) {
        let passages = store.list_passages(Some(&doc.doc_id))?;
        if passages.is_empty() {
            continue;
        }
        // Reconstruct source or read original file if accessible
        let raw_source = std::fs::read_to_string(&doc.source_uri).unwrap_or_else(|_| {
            passages
                .iter()
                .map(|p| format!("## {}\n\n{}", p.heading, p.body))
                .collect::<Vec<_>>()
                .join("\n\n")
        });

        let report = llm
            .audit_ingestion_tier2(&doc.doc_id, &raw_source, &passages)
            .await?;

        let b_cnt = report.correctness.boundaries.len();
        let b_sev = report
            .correctness
            .boundaries
            .iter()
            .filter(|b| b.score == 0)
            .count();
        total_boundaries += b_cnt;
        severed_boundaries += b_sev;

        total_passages += passages.len();
        heading_mismatches += report.correctness.heading_mismatches.len();

        let c_cnt = report.accuracy.claims.len();
        let c_intact = report
            .accuracy
            .claims
            .iter()
            .filter(|c| c.status == "intact")
            .count();
        let c_corrupt = report
            .accuracy
            .claims
            .iter()
            .filter(|c| c.status == "corrupted_or_lost")
            .count();
        total_claims += c_cnt;
        intact_claims += c_intact;
        corrupted_claims += c_corrupt;

        let doc_chars: usize = passages.iter().map(|p| p.char_len).sum();
        total_chars += doc_chars;
        let mut doc_bp_chars = 0usize;
        for ir in &report.irrelevance.passages {
            if ir.topic_dilution {
                diluted_passages += 1;
            }
            if ir.noise_class == "boilerplate" {
                if let Some(p) = passages.iter().find(|p| p.passage_id == ir.passage_id) {
                    doc_bp_chars += p.char_len;
                }
            }
        }
        boilerplate_chars += doc_bp_chars;

        doc_records.push(EvalDocResultRecord {
            run_id: run_id.clone(),
            doc_id: doc.doc_id.clone(),
            coverage_ratio: Some(1.0),
            guardrail_pct: Some(100.0),
            severed_rate: Some(if b_cnt > 0 {
                (b_sev as f64 / b_cnt as f64) * 100.0
            } else {
                0.0
            }),
            intact_claim_pct: Some(if c_cnt > 0 {
                (c_intact as f64 / c_cnt as f64) * 100.0
            } else {
                100.0
            }),
            noise_pct: Some(if doc_chars > 0 {
                (doc_bp_chars as f64 / doc_chars as f64) * 100.0
            } else {
                0.0
            }),
            raw_report_json: serde_json::to_string(&report)?,
        });
        doc_reports.push(report);
    }

    let severed_rate = pct(severed_boundaries, total_boundaries, 0.0);
    let heading_acc = 100.0 - pct(heading_mismatches, total_passages, 0.0);
    let intact_rate = pct(intact_claims, total_claims, 100.0);
    let corrupted_rate = pct(corrupted_claims, total_claims, 0.0);
    let noise_rate = pct(boilerplate_chars, total_chars, 0.0);
    let dilution_rate = pct(diluted_passages, total_passages, 0.0);

    let mut hints = Vec::new();
    if severed_rate >= 5.0 {
        hints.push("High Severed Boundaries (>=5%): raise Phase B peak threshold from 0.70 to 0.75-0.80.".to_string());
    }
    if dilution_rate >= 8.0 {
        hints.push("High Topic Dilution (>=8%): lower Phase B max-cap from 3,000 to 2,500 chars.".to_string());
    }
    if noise_rate >= 5.0 {
        hints.push("High Boilerplate Noise (>=5%): tighten pre-ingestion HTML/PDF chrome stripper.".to_string());
    }
    if intact_rate < 92.0 {
        hints.push("Intact Claim Rate < 92%: protect tables/lists in Phase A & verify min-floor lower-p merges.".to_string());
    }

    let passed = severed_rate < 5.0
        && heading_acc >= 95.0
        && intact_rate >= 92.0
        && corrupted_rate < 1.0
        && noise_rate < 5.0
        && dilution_rate < 8.0;

    let agg = Tier2AggregateReport {
        run_id: run_id.clone(),
        judge_model: judge_model_name.to_string(),
        passed,
        docs_audited: doc_reports.len(),
        severed_boundary_rate_pct: severed_rate,
        heading_accuracy_pct: heading_acc,
        intact_claim_rate_pct: intact_rate,
        corrupted_claim_rate_pct: corrupted_rate,
        boilerplate_noise_rate_pct: noise_rate,
        topic_dilution_rate_pct: dilution_rate,
        doc_reports,
        remediation_hints: hints,
    };

    if let Some(tel) = telemetry {
        let run = EvalRunRecord {
            run_id,
            pipeline_ver: pipeline_ver.to_string(),
            tier: "tier2".to_string(),
            judge_model: Some(judge_model_name.to_string()),
            started_at: Utc::now().timestamp(),
            passed,
            summary_json: serde_json::to_string(&agg)?,
        };
        tel.record_run(&run, &doc_records)?;
    }

    Ok(agg)
}

fn pct(num: usize, den: usize, default_if_zero: f64) -> f64 {
    if den == 0 {
        default_if_zero
    } else {
        (num as f64 / den as f64) * 100.0
    }
}
