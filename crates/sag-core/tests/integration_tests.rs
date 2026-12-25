use sag_core::agentic::{agentic_search, AgenticSearchRequest};
use sag_core::config::SagConfig;
use sag_core::corpus_views::{build_alias_graph, build_corpus_tree, evaluate_golden_case, get_passage_context, GoldenTestCase};
use sag_core::decision::MockDecisionModel;
use sag_core::eval::{run_tier1_gate, run_tier2_gate};
use sag_core::ingest::{drain_phase_b_queue, ingest_folder, ingest_markdown_fast};
use sag_core::llm::MockAgenticLlm;
use sag_core::retrieval::{search_km, SearchRequest};
use sag_core::storage::{EvalTelemetryStore, SagStore};
use sag_core::tokenizer::Tokenizer;
use std::fs;
use tempfile::TempDir;

#[tokio::test]
async fn test_structure_first_ingestion_and_phase_b_lineage_preservation() {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("sag.db");
    let eval_db = tmp.path().join("eval.db");
    let store = SagStore::open(&db_path).unwrap();
    let tel = EvalTelemetryStore::open(&eval_db).unwrap();
    let cfg = SagConfig::default();
    let tok = Tokenizer::new();

    // 1. Cleanly structured Markdown doc -> commits directly as `final` with ZERO Phase B jobs
    let structured_md = r#"# Policy Manual

## 2026 Updates

### Risk Limits
All trading desks must adhere to the 2026 Risk Limit of $50M notional exposure per portfolio across regional books.
Daily monitoring is performed by Risk Operations at 18:00 UTC. Breach alerts are escalated immediately
to the Chief Risk Officer and recorded in the Compliance Ledger for quarterly audit review and supervisory reporting.
Standard exemptions do not apply to unhedged derivative books under any circumstances without formal board sign-off.
Intraday risk telemetry is retained for seven years to support independent regulatory inspections.

### Risk Waivers
A Tier-2 Waiver may grant temporary relief from standard desk caps when approved by the Global Risk Committee.
Waivers expire automatically after thirty calendar days unless renewed with updated collateral coverage and margin schedules.
All approved waivers must reference the original desk mandate, include an explicit liquidation threshold, and specify
the accountable risk officer responsible for daily monitoring throughout the exemption window.

```rust
fn check_limit(notional: f64, limit: f64) -> bool {
    notional <= limit
}
```
"#;

    let sum = ingest_markdown_fast(
        &store,
        &cfg,
        &tok,
        "file:///policy_manual.md",
        "Policy Manual",
        structured_md,
    )
    .unwrap();
    assert!(!sum.skipped_unchanged);
    assert_eq!(sum.queued_phase_b_jobs, 0, "Structured doc must NOT invoke Phase B");
    assert_eq!(sum.provisional_passages, 0);
    assert!(sum.final_passages >= 2);

    // Verify heading_lineage metadata
    let passages = store.list_passages(Some(&sum.doc_id)).unwrap();
    assert!(passages
        .iter()
        .any(|p| p.heading_lineage == "Policy Manual > 2026 Updates > Risk Limits"));
    assert!(passages
        .iter()
        .any(|p| p.heading_lineage == "Policy Manual > 2026 Updates > Risk Waivers"));

    // Idempotency check: re-ingesting identical doc skips unchanged
    let sum2 = ingest_markdown_fast(
        &store,
        &cfg,
        &tok,
        "file:///policy_manual.md",
        "Policy Manual",
        structured_md,
    )
    .unwrap();
    assert!(sum2.skipped_unchanged);

    // 2. Long flat unstructured block (> 2,500 chars) -> enqueues Phase B and inherits heading_lineage
    let mut flat_body = String::from("# Legacy Archive\n\n## Unstructured Appendix\n\n");
    for i in 1..=12 {
        flat_body.push_str(&format!(
            "Topic {} discusses operational audit procedure number {} in detail. \
             Every regional office must archive ledger records for seven years and validate cryptographic checksums \
             against the central vault before closing the fiscal quarter. Additional compliance verification steps \
             apply to cross-border transfers exceeding regulatory thresholds.\n\n",
            i, i
        ));
    }
    let flat_sum = ingest_markdown_fast(
        &store,
        &cfg,
        &tok,
        "file:///legacy.md",
        "Legacy Archive",
        &flat_body,
    )
    .unwrap();
    assert_eq!(flat_sum.queued_phase_b_jobs, 1, "Oversized flat block should enqueue Phase B");
    assert!(flat_sum.provisional_passages >= 1);

    // Run Phase B worker
    let mock_dm = MockDecisionModel::new();
    let processed = drain_phase_b_queue(&store, &cfg, &tok, &mock_dm)
        .await
        .unwrap();
    assert_eq!(processed, 1);

    // Verify Tier 1 Deterministic Quality Gate (all 6 SQL audits including Query #6 Heading Lineage Preservation)
    let t1 = run_tier1_gate(&store, Some(&tel), "test-v1").unwrap();
    assert_eq!(t1.leaked_marker_count, 0);
    assert_eq!(t1.orphaned_provisional_count, 0);
    assert_eq!(t1.fts_drift, 0);
    assert_eq!(t1.lineage_mismatch_count, 0);

    // Verify Tier 2 LLM-as-a-Judge Gate with MockAgenticLlm
    let mock_llm = MockAgenticLlm::new(1);
    let t2 = run_tier2_gate(&store, &mock_llm, "mock-judge", Some(&tel), "test-v1", 5)
        .await
        .unwrap();
    assert!(t2.passed);
    assert_eq!(tel.list_recent_runs(10).unwrap().len(), 2);
}

#[tokio::test]
async fn test_lineage_hop_and_hop2_body_leaf_heading_guardrail() {
    let tmp = TempDir::new().unwrap();
    let store = SagStore::open(tmp.path().join("sag.db")).unwrap();
    let cfg = SagConfig::default();
    let tok = Tokenizer::new();
    let dm = MockDecisionModel::new();

    // Doc 1: sibling section under same parent `Policy Manual > 2026 Updates` with ZERO lexical overlap with query "exposure cap"
    let doc1 = r#"# Policy Manual

## 2026 Updates

### Exposure Caps
The 2026 exposure cap limits each desk to fifty million dollars notional across all active portfolios.
Breaches require immediate escalation and reference the quartzbridge protocol for desk review and remediation.
All desk managers must attest compliance at month end and maintain documented controls across every trading book.
Additional oversight rules govern intraday spikes, automated circuit breakers, and collateral reporting during volatile sessions.
Quarterly stress tests are archived by the operations control group to confirm ongoing adherence to firm-wide limits.

### Special Carve-Outs
Formal committee relief is granted only via signed board resolution valid for thirty calendar days per request.
No desk may bypass quarterly collateral audits or skip independent sign-off by compliance officers and legal counsel.
Renewal requests must include stress test outputs, updated counterparty margin schedules, and liquidity coverage ratios.
Emergency liquidity facilities remain subject to central treasury approval and executive oversight at all times.
All approved carve-out determinations are logged in the governance registry with explicit sunset dates and scope limits.
"#;

    // Doc 2: top-level chapter title contains the bridging word `quartzbridge`,
    // while body/leaf heading does NOT contain `quartzbridge` — tests Hop 1->2 restriction!
    let doc2 = r#"# Quartzbridge Handbook

## Unrelated Operations

### Cafeteria Schedule
Lunch service operates Monday through Friday from eleven thirty until two in the afternoon.
Vegetarian and gluten-free entrees are prepared daily in the north building kitchen facility.
Staff badges provide subsidized meal access and beverage refills throughout working hours.
Catering orders for team meetings must be submitted forty-eight hours in advance to facilities.
"#;

    ingest_markdown_fast(&store, &cfg, &tok, "file:///doc1.md", "Policy Manual", doc1).unwrap();
    ingest_markdown_fast(&store, &cfg, &tok, "file:///doc2.md", "Quartzbridge Handbook", doc2).unwrap();

    // Test 1: Structural lineage hop surfaces sibling `Special Carve-Outs` despite zero lexical overlap with "exposure cap"
    let req = SearchRequest {
        query: "2026 exposure cap".to_string(),
        top_k: 10,
        max_rounds: 2,
        include_trace: true,
        pinned_terms: vec![],
        banned_terms: vec![],
    };
    let resp = search_km(&store, &cfg, &tok, &dm, &req).await.unwrap();
    assert!(
        resp.results
            .iter()
            .any(|r| r.passage.heading == "Special Carve-Outs"),
        "Structural lineage hop should pull sibling Special Carve-Outs section"
    );

    // Test 2: Verify direct FTS5 Hop 1->2 column filter `{heading body}` ignores Doc 2's top-level title "Quartzbridge Handbook"
    let hop2_hits = store
        .search_fts_bm25("{heading body} : \"quartzbridge\"", (0.0, 2.0, 0.0, 1.0), 10)
        .unwrap();
    assert!(
        hop2_hits.iter().all(|h| h.passage.title != "Quartzbridge Handbook"),
        "Hop 1->2 {{heading body}} filter must ignore top-level document/chapter title matches"
    );
    assert!(
        hop2_hits.iter().any(|h| h.passage.heading == "Exposure Caps"),
        "Hop 1->2 {{heading body}} filter must still match body occurrences"
    );

    // Test 3: Outer Agentic Search Loop
    let llm = MockAgenticLlm::new(2);
    let agent_req = AgenticSearchRequest {
        query: "What is the exception to the 2026 exposure cap?".to_string(),
        top_k: 5,
        max_rounds: 2,
        max_loop_count: 3,
        include_trace: true,
        pinned_terms: vec![],
        banned_terms: vec![],
    };
    let agent_resp = agentic_search(&store, &cfg, &tok, &llm, &dm, &agent_req)
        .await
        .unwrap();
    assert!(!agent_resp.final_answer.is_empty());
    assert!(!agent_resp.trace.agent_loops.is_empty());
    assert!(agent_resp.trace.agent_loops.len() <= 3);

    // Test 4: Corpus views & Golden Diff
    let tree = build_corpus_tree(&store).unwrap();
    assert_eq!(tree.len(), 2);
    let graph = build_alias_graph(&store, &tok, 0.0, 1, None).unwrap();
    assert_eq!(graph.nodes.len(), 2);
    let first_pid = resp.results[0].passage.passage_id;
    let ctx = get_passage_context(&store, &tok, first_pid).unwrap().unwrap();
    assert!(!ctx.passage.heading_lineage.is_empty());

    if let Some(t) = resp.trace {
        let diff = evaluate_golden_case(
            &t,
            &GoldenTestCase {
                name: "test-case".to_string(),
                query: req.query,
                expected_passage_ids: vec![first_pid, 999999],
            },
        );
        assert_eq!(diff.hits, 1);
        assert_eq!(diff.misses, 1);
    }
}

#[test]
fn test_folder_ingestion_recursive_auto_markdown() {
    let tmp = TempDir::new().unwrap();
    let docs_dir = tmp.path().join("workspace");
    let nested_dir = docs_dir.join("nested").join("reports");
    let ignored_dir = docs_dir.join(".git");
    fs::create_dir_all(&nested_dir).unwrap();
    fs::create_dir_all(&ignored_dir).unwrap();

    // 1. Native Markdown (not converted)
    fs::write(
        docs_dir.join("guide.md"),
        "# System Guide\n\n## Setup\n\nInstall Rust and run cargo build to compile the knowledge base workbench cleanly across platforms.\n",
    )
    .unwrap();

    // 2. Native TXT (not converted)
    fs::write(
        docs_dir.join("notes.txt"),
        "Plain text release notes describing operational procedures for regional compliance teams.\n",
    )
    .unwrap();

    // 3. HTML -> auto-converted via htmd (stripping <nav>)
    fs::write(
        nested_dir.join("policy.html"),
        "<html><head><title>HTML Policy</title></head><body><nav>Menu</nav><h1>Compliance</h1><h2>Audits</h2><p>Annual audits verify all records and retention schedules across regional branches.</p></body></html>",
    )
    .unwrap();

    // 4. CSV -> auto-converted to Markdown table via anydoc
    fs::write(
        nested_dir.join("limits.csv"),
        "Desk,LimitUSD,Tier\nEquities,50000000,Tier-1\nCredit,30000000,Tier-2\n",
    )
    .unwrap();

    // 5. JSON -> auto-wrapped in Markdown fenced block
    fs::write(
        nested_dir.join("config.json"),
        "{\"policy_year\": 2026, \"waiver_days\": 30}\n",
    )
    .unwrap();

    // 6. Ignored binary + ignored .git directory
    fs::write(nested_dir.join("diagram.png"), [0x89, 0x50, 0x4E, 0x47, 0x00, 0x01]).unwrap();
    fs::write(ignored_dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();

    let store = SagStore::open(tmp.path().join("folder.db")).unwrap();
    let cfg = SagConfig::default();
    let tok = Tokenizer::new();

    let summary = ingest_folder(&store, &cfg, &tok, &docs_dir).unwrap();
    assert!(summary.errors.is_empty(), "errors: {:?}", summary.errors);
    assert_eq!(summary.docs_ingested, 5, "Should ingest md, txt, html, csv, json recursively");
    assert_eq!(summary.files_converted_to_md, 3, "html, csv, json should be auto-converted to md");
    assert!(summary.files_skipped_binary >= 1, "png binary should be skipped");

    // Verify CSV was converted into a Markdown table and HTML <nav> was stripped
    let all_passages = store.list_passages(None).unwrap();
    assert!(all_passages.iter().any(|p| p.body.contains("Equities") && p.body.contains('|')));
    assert!(!all_passages.iter().any(|p| p.body.contains("Menu")));
}
