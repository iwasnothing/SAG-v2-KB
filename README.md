# Hybrid SAG v2 Knowledge Management (Rust + Gemini Decision API + OpenAI-Compatible Agentic LLM + GPUI)

A local-first Rust implementation of the **Hybrid SAG v2** Knowledge Management architecture featuring:

- **Structure-First Dual-Speed Ingestion (`sag-core::ingest`)**: Splits Markdown headers, HTML DOM layout trees, and PDF layout trees first—attaching both leaf `heading` and full ancestor `heading_lineage` metadata (`Policy Manual > 2026 Updates > Risk`). Cleanly structured units commit directly as `final` with zero decision-model calls; only long, flat unstructured blocks (`> 2,500` chars) invoke asynchronous Phase B boundary scoring via the **Gemini Decision API** and hot-swap atomically in SQLite WAL mode.
- **SQLite FTS5 Implicit Hypergraph (`sag-core::storage`)**: Single-file WAL database (`documents`, `passages` with `heading_lineage` + `idx_passages_doc_lineage`, external-content `passages_fts(title, heading, heading_lineage, body)`, `enrichment_queue`, `term_df`, `corpus_stats`, `phase_b_boundary_audit`).
- **Outer Agentic Search Loop + Inner Multi-Hop Retrieval (`sag-core::agentic`, `sag-core::retrieval`)**:
  - **Outer Loop (OpenAI-compatible LLM)**: Intent analysis, synonym-rich query rewriting, deduplicated `search_km` execution, grounded answer synthesis, relevance & completeness evaluation, and gap-driven replanning up to configurable `max_loop_count`.
  - **Inner Loop (`search_km` + Gemini JEV Decision API)**: Round 0 BM25 (`title=2, heading=2, heading_lineage=1.5, body=1`, top-5 protected), Gemini JEV evidence judgment with `heading_lineage`, lexical bridging hops + structural `heading_lineage` sibling/parent/child hops, and **Hop 1 → Hop 2 `{heading body}` guardrail** (`title=0, heading_lineage=0`) to prevent top-level chapter/document title fan-out.
- **2-Tier Ingestion Quality Gate (`sag-core::eval`)**: Tier 1 Deterministic Gate (all 6 SQLite WAL audit queries including Query #6 Heading Lineage Preservation) + Tier 2 LLM-as-a-Judge logged into `eval_telemetry.db`.
- **Native GPUI Desktop Workbench (`sag-gui`)**: Built with `gpui 0.3` + `gpui_platform 0.3`, featuring a 3-Pane + Top Omnibar layout, Folder Path Ingestion, Mode 1 (Agentic Loop Stepper + Multi-Hop Evidence DAG), Mode 2 (Corpus Explorer: `heading_lineage` Treemap & Projected Lexical Alias Network), Mode 3 (Ground Truth Lab), Right Source Verifier Inspector (Tri-Color Highlighting, Expand Neighbors, Boundary Strip), and **Config Console** (OpenAI-compatible LLM URL/Model/Key + Gemini API Key + Connection Tests).

## Prerequisites

### Linux (Ubuntu / Debian)
```bash
sudo apt-get install -y \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libvulkan-dev \
  libxcb1-dev libxcb-shape0-dev libxcb-xfixes0-dev libxcb-render0-dev \
  libxcb-xkb-dev libasound2-dev libfontconfig1-dev
```

### macOS
Install Xcode Command Line Tools (`xcode-select --install`).

## Quick Start

### Run the GPUI Desktop Workbench
```bash
cargo run -p sag-gui
```
1. Open the **Config Console** tab to enter your **OpenAI-compatible LLM** (`Base URL`, `Model ID`, optional `API Key`) and your **Gemini API Key** (JEV decision model), then click **Save Configuration** and test both connections.
2. Enter a folder path in the Left Rail **Folder Document Ingestion** box and click **Ingest Folder (Structure-First)**.
3. Enter a query in the **Top Omnibar**, adjust `top_k`, `Rounds` (0–2), and `Loops` (`max_loop_count`), and click **Run**.

### Run the CLI & Read-Only HTTP API
```bash
# Ingest a folder (and optionally flush Phase B queue)
cargo run -p sag-cli -- ingest ./docs --flush-phase-b

# Query with outer agentic loop + trace JSON
cargo run -p sag-cli -- query "What is the exception to the 2026 risk limit?" --loops 3 --rounds 2 --trace

# Run Tier 1 Deterministic Quality Gate (all 6 SQL audits)
cargo run -p sag-cli -- eval-tier1

# Start Read-Only HTTP API (Part III §5.3)
cargo run -p sag-cli -- serve --port 3842
```

## Run Tests
```bash
cargo test --workspace
```
