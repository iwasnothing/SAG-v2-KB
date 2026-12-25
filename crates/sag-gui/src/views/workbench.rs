use crate::components::text_input::{TextInput, TextInputSubmit};
use crate::theme;
use crate::views::config_console::{render_config_console, ConfigAction, ConfigConsoleState};
use crate::views::corpus_explorer::{
    render_corpus_explorer, CorpusAction, CorpusExplorerState,
};
use crate::views::dag_view::{render_dag_view, DagAction, DagViewState};
use crate::views::ground_truth_lab::{render_ground_truth_lab, LabAction};
use crate::views::inspector::{render_inspector, InspectorProps};
use gpui::*;
use sag_core::agentic::{agentic_search, AgenticSearchRequest, AgenticSearchTrace};
use sag_core::config::SagConfig;
use sag_core::corpus_views::{
    build_alias_graph, build_corpus_tree, evaluate_golden_case, get_passage_context, AliasGraph,
    CorpusTreeDocument, GoldenDiffReport, GoldenTestCase, PassageContextResponse,
};
use sag_core::decision::{DecisionModel, GeminiDecisionClient, MockDecisionModel};
use sag_core::eval::{run_tier1_gate, run_tier2_gate, Tier1Report, Tier2AggregateReport};
use sag_core::ingest::{drain_phase_b_queue, ingest_folder};
use sag_core::llm::{AgenticLlm, MockAgenticLlm, OpenAiCompatLlmClient};
use sag_core::storage::{EvalTelemetryStore, QueueHealth, SagStore};
use sag_core::tokenizer::Tokenizer;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkbenchMode {
    QueryTrace,
    CorpusExplorer,
    GroundTruthLab,
    ConfigConsole,
}

pub struct WorkbenchView {
    runtime: Arc<tokio::runtime::Runtime>,
    config: SagConfig,
    store: SagStore,
    telemetry: EvalTelemetryStore,
    tokenizer: Arc<Tokenizer>,

    mode: WorkbenchMode,
    inspector_open: bool,
    eval_overlay_on: bool,

    // Omnibar state
    query_input: Entity<TextInput>,
    top_k: usize,
    max_rounds: usize,
    max_loop_count: usize,
    query_history: Vec<String>,
    status_banner: String,

    // Left rail folder ingestion state
    folder_input: Entity<TextInput>,
    ingest_status: String,
    queue_health: QueueHealth,

    // Mode 1 state
    last_trace: Option<AgenticSearchTrace>,
    dag_state: DagViewState,

    // Mode 2 state
    corpus_tree: Vec<CorpusTreeDocument>,
    alias_graph: AliasGraph,
    corpus_state: CorpusExplorerState,

    // Mode 3 state
    tier1_report: Option<Tier1Report>,
    tier2_report: Option<Tier2AggregateReport>,
    golden_report: Option<GoldenDiffReport>,
    lab_busy: Option<String>,

    // Config Console state
    config_state: ConfigConsoleState,

    // Right Inspector state
    selected_passage_id: Option<i64>,
    selected_jev: Option<f64>,
    selected_bm25: Option<f64>,
    selected_protected: bool,
    selected_hop_type: Option<String>,
    inspector_ctx: Option<PassageContextResponse>,
    expand_neighbors: bool,
}

impl WorkbenchView {
    pub fn new(_window: &mut Window, cx: &mut Context<Self>) -> Self {
        let runtime = Arc::new(
            tokio::runtime::Runtime::new().expect("failed to initialize Tokio runtime"),
        );
        let config = SagConfig::load_or_default();
        let store = SagStore::open(&config.db_path).expect("failed to open sag_v2.db");
        let telemetry =
            EvalTelemetryStore::open(&config.eval_db_path).expect("failed to open eval_telemetry.db");
        let tokenizer = Arc::new(Tokenizer::new());

        let query_input = cx.new(|cx| {
            TextInput::new(
                "omnibar-query-input",
                "",
                "Ask SAG v2 (Agentic Intent + Synonyms + Multi-Hop FTS5 + Heading Lineage)...",
                false,
                cx,
            )
        });
        cx.subscribe(&query_input, |this, _, ev: &TextInputSubmit, cx| {
            if !ev.0.trim().is_empty() {
                this.run_query(cx);
            }
        })
        .detach();

        let folder_input = cx.new(|cx| {
            TextInput::new(
                "left-folder-input",
                config.ingest_folder_path.display().to_string(),
                "/path/to/docs/folder",
                false,
                cx,
            )
        });
        cx.subscribe(&folder_input, |this, _, ev: &TextInputSubmit, cx| {
            if !ev.0.trim().is_empty() {
                this.run_folder_ingest(cx);
            }
        })
        .detach();

        let config_state = ConfigConsoleState::new(&config, cx);
        let queue_health = store.get_queue_health().unwrap_or_default();
        let corpus_tree = build_corpus_tree(&store).unwrap_or_default();
        let alias_graph = build_alias_graph(&store, &tokenizer, 1.0, 2, None).unwrap_or(AliasGraph {
            nodes: vec![],
            edges: vec![],
        });

        let top_k = config.retrieval_top_k;
        let max_rounds = config.retrieval_max_rounds;
        let max_loop_count = config.agentic_max_loop_count;

        Self {
            runtime,
            config,
            store,
            telemetry,
            tokenizer,
            mode: WorkbenchMode::QueryTrace,
            inspector_open: true,
            eval_overlay_on: false,
            query_input,
            top_k,
            max_rounds,
            max_loop_count,
            query_history: Vec::new(),
            status_banner: "Ready (WAL OK)".to_string(),
            folder_input,
            ingest_status: "Enter folder path & click Ingest".to_string(),
            queue_health,
            last_trace: None,
            dag_state: DagViewState::default(),
            corpus_tree,
            alias_graph,
            corpus_state: CorpusExplorerState::default(),
            tier1_report: None,
            tier2_report: None,
            golden_report: None,
            lab_busy: None,
            config_state,
            selected_passage_id: None,
            selected_jev: None,
            selected_bm25: None,
            selected_protected: false,
            selected_hop_type: None,
            inspector_ctx: None,
            expand_neighbors: false,
        }
    }

    fn build_decision_model(&self) -> Arc<dyn DecisionModel> {
        if self.config.has_gemini_key() {
            Arc::new(GeminiDecisionClient::new(
                self.config.gemini_api_key.clone(),
                self.config.gemini_model_id.clone(),
                self.config.gemini_base_url.clone(),
            ))
        } else {
            Arc::new(MockDecisionModel::new())
        }
    }

    fn build_agentic_llm(&self) -> Arc<dyn AgenticLlm> {
        if self.config.has_llm_config()
            && (!self.config.llm_api_key.is_empty()
                || self.config.llm_base_url.contains("localhost")
                || self.config.llm_base_url.contains("127.0.0.1"))
        {
            Arc::new(OpenAiCompatLlmClient::new(
                self.config.llm_base_url.clone(),
                self.config.llm_model_id.clone(),
                self.config.llm_api_key.clone(),
            ))
        } else {
            Arc::new(MockAgenticLlm::new(2))
        }
    }

    fn refresh_corpus_and_queue(&mut self) {
        self.queue_health = self.store.get_queue_health().unwrap_or_default();
        self.corpus_tree = build_corpus_tree(&self.store).unwrap_or_default();
        self.alias_graph = build_alias_graph(
            &self.store,
            &self.tokenizer,
            self.corpus_state.min_idf,
            2,
            self.corpus_state.ego_doc_id.as_deref(),
        )
        .unwrap_or(AliasGraph {
            nodes: vec![],
            edges: vec![],
        });
    }

    fn select_passage(
        &mut self,
        passage_id: i64,
        jev: Option<f64>,
        bm25: Option<f64>,
        protected: bool,
        hop: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.selected_passage_id = Some(passage_id);
        self.selected_jev = jev;
        self.selected_bm25 = bm25;
        self.selected_protected = protected;
        self.selected_hop_type = hop;
        self.inspector_ctx = get_passage_context(&self.store, &self.tokenizer, passage_id)
            .ok()
            .flatten();
        self.inspector_open = true;
        cx.notify();
    }

    fn run_folder_ingest(&mut self, cx: &mut Context<Self>) {
        let folder_str = self.folder_input.read(cx).value().trim().to_string();
        if folder_str.is_empty() {
            self.ingest_status = "Please enter a valid folder path.".to_string();
            cx.notify();
            return;
        }
        let folder = PathBuf::from(&folder_str);
        self.ingest_status = format!("Ingesting {}...", folder.display());
        cx.notify();

        let store = self.store.clone();
        let cfg = self.config.clone();
        let tok = self.tokenizer.clone();
        let dm = self.build_decision_model();
        let rt = self.runtime.clone();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    rt.block_on(async move {
                        let sum = ingest_folder(&store, &cfg, &tok, &folder)?;
                        let phase_b_done = if sum.total_phase_b_queued > 0 {
                            drain_phase_b_queue(&store, &cfg, &tok, dm.as_ref()).await.unwrap_or(0)
                        } else {
                            0
                        };
                        Ok::<_, anyhow::Error>((sum, phase_b_done))
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                match res {
                    Ok((sum, pb)) => {
                        view.ingest_status = format!(
                            "Scanned {} • Ingested {} ({} auto-MD, {} final, {} Phase B)",
                            sum.files_scanned,
                            sum.docs_ingested,
                            sum.files_converted_to_md,
                            sum.total_final_passages,
                            pb
                        );
                        view.refresh_corpus_and_queue();
                    }
                    Err(e) => {
                        view.ingest_status = format!("Ingest error: {}", e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn run_query(&mut self, cx: &mut Context<Self>) {
        let q = self.query_input.read(cx).value().trim().to_string();
        if q.is_empty() {
            return;
        }
        if !self.query_history.contains(&q) {
            self.query_history.insert(0, q.clone());
            self.query_history.truncate(20);
        }
        self.mode = WorkbenchMode::QueryTrace;
        self.status_banner = format!(
            "Running query (Loops={}, Rounds={}, top_k={})...",
            self.max_loop_count, self.max_rounds, self.top_k
        );
        cx.notify();

        let req = AgenticSearchRequest {
            query: q,
            top_k: self.top_k,
            max_rounds: self.max_rounds,
            max_loop_count: self.max_loop_count,
            include_trace: true,
            pinned_terms: self.dag_state.pinned_terms.clone(),
            banned_terms: self.dag_state.banned_terms.clone(),
        };

        let store = self.store.clone();
        let cfg = self.config.clone();
        let tok = self.tokenizer.clone();
        let dm = self.build_decision_model();
        let llm = self.build_agentic_llm();
        let rt = self.runtime.clone();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    rt.block_on(async move {
                        agentic_search(&store, &cfg, &tok, llm.as_ref(), dm.as_ref(), &req).await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                match res {
                    Ok(resp) => {
                        view.status_banner = format!(
                            "Done ({}) • {} loops • {} passages",
                            resp.stop_reason,
                            resp.trace.agent_loops.len(),
                            resp.passages.len()
                        );
                        view.dag_state.active_loop_idx =
                            resp.trace.agent_loops.len().saturating_sub(1);
                        view.dag_state.active_inner_trace_idx = 0;
                        view.last_trace = Some(resp.trace);
                        if let Some(first) = resp.passages.first() {
                            let pid = first.passage.passage_id;
                            let jev = first.jev_score;
                            let bm25 = first.bm25_score;
                            let prot = first.protected;
                            let hop = first.hop_type.clone();
                            view.select_passage(pid, Some(jev), Some(bm25), prot, hop, cx);
                        }
                    }
                    Err(e) => {
                        view.status_banner = format!("Query error: {}", e);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn handle_dag_action(&mut self, action: DagAction, cx: &mut Context<Self>) {
        match action {
            DagAction::SelectPassage(pid, jev, bm25, prot, hop) => {
                self.select_passage(pid, Some(jev), Some(bm25), prot, hop, cx);
            }
            DagAction::SelectLoop(idx) => {
                self.dag_state.active_loop_idx = idx;
                self.dag_state.active_inner_trace_idx = 0;
                cx.notify();
            }
            DagAction::SelectInnerTrace(idx) => {
                self.dag_state.active_inner_trace_idx = idx;
                cx.notify();
            }
            DagAction::SetRoundFilter(r) => {
                self.dag_state.active_round_filter = r;
                cx.notify();
            }
            DagAction::ToggleAnswerChainOnly => {
                self.dag_state.answer_chain_only = !self.dag_state.answer_chain_only;
                cx.notify();
            }
            DagAction::StepJevThreshold(delta) => {
                self.dag_state.min_jev_threshold =
                    (self.dag_state.min_jev_threshold + delta).clamp(0.0, 0.9);
                cx.notify();
            }
            DagAction::TogglePinTerm(term) => {
                if let Some(pos) = self.dag_state.pinned_terms.iter().position(|t| t == &term) {
                    self.dag_state.pinned_terms.remove(pos);
                } else {
                    self.dag_state.banned_terms.retain(|t| t != &term);
                    self.dag_state.pinned_terms.push(term);
                }
                self.run_query(cx);
            }
            DagAction::ToggleBanTerm(term) => {
                if let Some(pos) = self.dag_state.banned_terms.iter().position(|t| t == &term) {
                    self.dag_state.banned_terms.remove(pos);
                } else {
                    self.dag_state.pinned_terms.retain(|t| t != &term);
                    self.dag_state.banned_terms.push(term);
                }
                self.run_query(cx);
            }
            DagAction::ExportTrace => {
                if let Some(t) = &self.last_trace {
                    let path = PathBuf::from("./data/last_retrieval_trace.json");
                    if let Some(p) = path.parent() {
                        let _ = std::fs::create_dir_all(p);
                    }
                    if let Ok(json) = serde_json::to_string_pretty(t) {
                        if std::fs::write(&path, json).is_ok() {
                            self.dag_state.export_status =
                                Some(format!("Saved {}", path.display()));
                        }
                    }
                }
                cx.notify();
            }
        }
    }

    fn handle_corpus_action(&mut self, action: CorpusAction, cx: &mut Context<Self>) {
        match action {
            CorpusAction::SwitchSubView(v) => self.corpus_state.sub_view = v,
            CorpusAction::SetColorMode(m) => self.corpus_state.color_mode = m,
            CorpusAction::StepMinIdf(delta) => {
                self.corpus_state.min_idf = (self.corpus_state.min_idf + delta).clamp(0.0, 8.0);
                self.refresh_corpus_and_queue();
            }
            CorpusAction::SetEgoDoc(doc_id) => {
                self.corpus_state.ego_doc_id = doc_id;
                self.refresh_corpus_and_queue();
            }
            CorpusAction::SelectPassage(pid) => {
                self.select_passage(pid, None, None, false, None, cx);
                return;
            }
            CorpusAction::Refresh => self.refresh_corpus_and_queue(),
        }
        cx.notify();
    }

    fn handle_lab_action(&mut self, action: LabAction, cx: &mut Context<Self>) {
        match action {
            LabAction::RunTier1 => {
                match run_tier1_gate(&self.store, Some(&self.telemetry), env!("CARGO_PKG_VERSION")) {
                    Ok(rep) => {
                        self.tier1_report = Some(rep);
                        self.lab_busy = Some("Tier 1 audit completed".to_string());
                    }
                    Err(e) => {
                        self.lab_busy = Some(format!("Tier 1 error: {}", e));
                    }
                }
                cx.notify();
            }
            LabAction::RunTier2 => {
                self.lab_busy = Some("Running Tier 2 LLM-as-a-Judge...".to_string());
                cx.notify();
                let store = self.store.clone();
                let tel = self.telemetry.clone();
                let llm = self.build_agentic_llm();
                let model_name = self.config.llm_model_id.clone();
                let rt = self.runtime.clone();

                cx.spawn(async move |this, cx| {
                    let res = cx
                        .background_executor()
                        .spawn(async move {
                            rt.block_on(async move {
                                run_tier2_gate(
                                    &store,
                                    llm.as_ref(),
                                    &model_name,
                                    Some(&tel),
                                    env!("CARGO_PKG_VERSION"),
                                    5,
                                )
                                .await
                            })
                        })
                        .await;
                    let _ = this.update(cx, |view, cx| {
                        match res {
                            Ok(rep) => {
                                view.tier2_report = Some(rep);
                                view.lab_busy = Some("Tier 2 audit completed".to_string());
                            }
                            Err(e) => {
                                view.lab_busy = Some(format!("Tier 2 error: {}", e));
                            }
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            LabAction::RunGoldenDiff => {
                if let Some(agent_trace) = &self.last_trace {
                    if let Some(inner) = agent_trace
                        .agent_loops
                        .last()
                        .and_then(|l| l.inner_search_traces.first())
                    {
                        let expected: Vec<i64> = inner.final_top_k.iter().take(2).copied().collect();
                        let case = GoldenTestCase {
                            name: "Active Query Golden Check".to_string(),
                            query: inner.query.clone(),
                            expected_passage_ids: expected,
                        };
                        self.golden_report = Some(evaluate_golden_case(inner, &case));
                        self.lab_busy = Some("Golden diff evaluated".to_string());
                    }
                } else {
                    self.lab_busy = Some("Run a query first to evaluate Golden Diff".to_string());
                }
                cx.notify();
            }
            LabAction::SelectPassage(pid) => {
                self.select_passage(pid, None, None, false, None, cx);
            }
        }
    }

    fn handle_config_action(&mut self, action: ConfigAction, cx: &mut Context<Self>) {
        match action {
            ConfigAction::ToggleShowLlmKey => {
                self.config_state.show_llm_key = !self.config_state.show_llm_key;
                let masked = !self.config_state.show_llm_key;
                self.config_state
                    .llm_api_key
                    .update(cx, |inp, cx| inp.set_masked(masked, cx));
            }
            ConfigAction::ToggleShowGeminiKey => {
                self.config_state.show_gemini_key = !self.config_state.show_gemini_key;
                let masked = !self.config_state.show_gemini_key;
                self.config_state
                    .gemini_api_key
                    .update(cx, |inp, cx| inp.set_masked(masked, cx));
            }
            ConfigAction::StepMaxLoops(delta) => {
                let next = (self.config_state.max_loop_count as isize + delta).clamp(0, 6) as usize;
                self.config_state.max_loop_count = next;
                self.max_loop_count = next;
            }
            ConfigAction::SaveConfig => {
                self.config_state.apply_to_config(&mut self.config, cx);
                self.max_loop_count = self.config.agentic_max_loop_count;
                let folder_str = self.config.ingest_folder_path.display().to_string();
                self.folder_input
                    .update(cx, |inp, cx| inp.set_value(folder_str, cx));
                match self.config.save_default() {
                    Ok(p) => {
                        self.config_state.save_status = format!("Saved to {}", p.display());
                    }
                    Err(e) => {
                        self.config_state.save_status = format!("Save failed: {}", e);
                    }
                }
            }
            ConfigAction::ResetDefaults => {
                let def = SagConfig::default();
                self.config = def.clone();
                self.config_state = ConfigConsoleState::new(&def, cx);
                self.config_state.save_status = "Reset to defaults (click Save)".to_string();
            }
            ConfigAction::TestLlmConnection => {
                self.config_state.apply_to_config(&mut self.config, cx);
                self.config_state.llm_test_status = "Testing LLM...".to_string();
                cx.notify();
                let client = OpenAiCompatLlmClient::new(
                    self.config.llm_base_url.clone(),
                    self.config.llm_model_id.clone(),
                    self.config.llm_api_key.clone(),
                );
                let rt = self.runtime.clone();
                cx.spawn(async move |this, cx| {
                    let res = cx
                        .background_executor()
                        .spawn(async move { rt.block_on(async move { client.health_check().await }) })
                        .await;
                    let _ = this.update(cx, |view, cx| {
                        view.config_state.llm_test_status = match res {
                            Ok(msg) => format!("✓ {}", msg),
                            Err(e) => format!("✗ {}", e),
                        };
                        cx.notify();
                    });
                })
                .detach();
                return;
            }
            ConfigAction::TestGeminiConnection => {
                self.config_state.apply_to_config(&mut self.config, cx);
                self.config_state.gemini_test_status = "Testing Gemini...".to_string();
                cx.notify();
                let client = GeminiDecisionClient::new(
                    self.config.gemini_api_key.clone(),
                    self.config.gemini_model_id.clone(),
                    self.config.gemini_base_url.clone(),
                );
                let rt = self.runtime.clone();
                cx.spawn(async move |this, cx| {
                    let res = cx
                        .background_executor()
                        .spawn(async move { rt.block_on(async move { client.health_check().await }) })
                        .await;
                    let _ = this.update(cx, |view, cx| {
                        view.config_state.gemini_test_status = match res {
                            Ok(msg) => format!("✓ {}", msg),
                            Err(e) => format!("✗ {}", e),
                        };
                        cx.notify();
                    });
                })
                .detach();
                return;
            }
        }
        cx.notify();
    }
}

impl Render for WorkbenchView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // 1. Top Mode Header Bar
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_2()
            .bg(theme::bg_panel())
            .border_b_1()
            .border_color(theme::border_subtle())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::BOLD)
                            .text_color(theme::accent_blue())
                            .child("HYBRID SAG v2"),
                    )
                    .child(mode_tab("tab-query", "Query & Trace", self.mode == WorkbenchMode::QueryTrace, WorkbenchMode::QueryTrace, cx))
                    .child(mode_tab("tab-corpus", "Corpus Explorer", self.mode == WorkbenchMode::CorpusExplorer, WorkbenchMode::CorpusExplorer, cx))
                    .child(mode_tab("tab-lab", "Ground Truth Lab", self.mode == WorkbenchMode::GroundTruthLab, WorkbenchMode::GroundTruthLab, cx))
                    .child(mode_tab("tab-config", "Config Console", self.mode == WorkbenchMode::ConfigConsole, WorkbenchMode::ConfigConsole, cx)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(theme::bg_card())
                            .text_xs()
                            .text_color(if self.config.has_gemini_key() {
                                theme::accent_green()
                            } else {
                                theme::accent_amber()
                            })
                            .child(if self.config.has_gemini_key() {
                                format!("JEV: {}", self.config.gemini_model_id)
                            } else {
                                "JEV: Mock (set Gemini key)".to_string()
                            }),
                    )
                    .child(
                        div()
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(theme::bg_card())
                            .text_xs()
                            .text_color(theme::accent_green())
                            .child(if self.queue_health.wal_ok {
                                format!(
                                    "WAL: OK • Phase B: {} pend / {} fail",
                                    self.queue_health.pending, self.queue_health.failed
                                )
                            } else {
                                "WAL: ERR".to_string()
                            }),
                    )
                    .child(
                        div()
                            .id("toggle-inspector-btn")
                            .cursor_pointer()
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(theme::bg_card())
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.inspector_open = !this.inspector_open;
                                cx.notify();
                            }))
                            .child(if self.inspector_open { "Hide Inspector" } else { "Show Inspector" }),
                    ),
            );

        // 2. Top Omnibar: [Query Input] [top_k] [Rounds] [Loops] [Run] [Eval]
        let omnibar = div()
            .flex()
            .items_center()
            .gap_2()
            .px_3()
            .py_2()
            .bg(theme::bg_panel())
            .border_b_1()
            .border_color(theme::border_subtle())
            .child(div().flex_1().child(self.query_input.clone()))
            .child(stepper(
                "topk",
                format!("top_k: {}", self.top_k),
                |this, _, _, cx| {
                    this.top_k = this.top_k.saturating_sub(2).max(2);
                    cx.notify();
                },
                |this, _, _, cx| {
                    this.top_k = (this.top_k + 2).min(50);
                    cx.notify();
                },
                cx,
            ))
            .child(stepper(
                "rounds",
                format!("Rounds: {}", self.max_rounds),
                |this, _, _, cx| {
                    this.max_rounds = this.max_rounds.saturating_sub(1);
                    cx.notify();
                },
                |this, _, _, cx| {
                    this.max_rounds = (this.max_rounds + 1).min(2);
                    cx.notify();
                },
                cx,
            ))
            .child(stepper(
                "loops",
                format!("Loops: {}", self.max_loop_count),
                |this, _, _, cx| {
                    this.max_loop_count = this.max_loop_count.saturating_sub(1);
                    cx.notify();
                },
                |this, _, _, cx| {
                    this.max_loop_count = (this.max_loop_count + 1).min(6);
                    cx.notify();
                },
                cx,
            ))
            .child(
                div()
                    .id("omnibar-run-btn")
                    .cursor_pointer()
                    .px_3()
                    .py_1()
                    .rounded_md()
                    .bg(theme::accent_blue())
                    .text_xs()
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::bg_root())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.run_query(cx);
                    }))
                    .child("Run"),
            )
            .child(
                div()
                    .id("omnibar-eval-toggle")
                    .cursor_pointer()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .bg(if self.eval_overlay_on {
                        theme::accent_purple()
                    } else {
                        theme::bg_card()
                    })
                    .text_xs()
                    .text_color(if self.eval_overlay_on {
                        theme::bg_root()
                    } else {
                        theme::text_secondary()
                    })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.eval_overlay_on = !this.eval_overlay_on;
                        if this.eval_overlay_on {
                            this.mode = WorkbenchMode::GroundTruthLab;
                        }
                        cx.notify();
                    }))
                    .child(if self.eval_overlay_on { "Eval: ON" } else { "Eval: OFF" }),
            );

        // 3. Left Rail (260px): Folder Path Ingestion + Mode Navigator + Live Queue Pill
        let mut left_rail = div()
            .w(px(260.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .bg(theme::bg_panel())
            .border_r_1()
            .border_color(theme::border_subtle())
            .overflow_hidden();

        // Folder Path Ingestion Box
        left_rail = left_rail.child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .p_2()
                .rounded_md()
                .bg(theme::bg_card())
                .border_1()
                .border_color(theme::border_subtle())
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::text_primary())
                        .child("Folder Document Ingestion"),
                )
                .child(self.folder_input.clone())
                .child(
                    div()
                        .id("ingest-folder-btn")
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_center()
                        .py_1()
                        .rounded_sm()
                        .bg(theme::accent_teal())
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::bg_root())
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_folder_ingest(cx);
                        }))
                        .child("Ingest Folder (Structure-First)"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child(self.ingest_status.clone()),
                ),
        );

        // Mode-specific navigator
        let mut nav_list = div()
            .id("left-nav-scroll")
            .flex_1()
            .flex()
            .flex_col()
            .gap_1()
            .overflow_y_scroll();

        match self.mode {
            WorkbenchMode::QueryTrace => {
                nav_list = nav_list.child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::text_secondary())
                        .child("Query History"),
                );
                for (hi, hq) in self.query_history.iter().enumerate() {
                    let q_clone = hq.clone();
                    nav_list = nav_list.child(
                        div()
                            .id(SharedString::from(format!("q-hist-{}", hi)))
                            .cursor_pointer()
                            .p_1()
                            .rounded_sm()
                            .bg(theme::bg_card())
                            .text_xs()
                            .text_color(theme::text_primary())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let q = q_clone.clone();
                                this.query_input.update(cx, |inp, cx| inp.set_value(q, cx));
                                this.run_query(cx);
                            }))
                            .child(hq.clone()),
                    );
                }
            }
            _ => {
                nav_list = nav_list.child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::text_secondary())
                        .child(format!("Indexed Documents ({})", self.corpus_tree.len())),
                );
                for doc in &self.corpus_tree {
                    let first_pid = doc.passages.first().map(|p| p.passage_id);
                    nav_list = nav_list.child(
                        div()
                            .id(SharedString::from(format!("doc-nav-{}", doc.doc_id)))
                            .cursor_pointer()
                            .p_1()
                            .rounded_sm()
                            .bg(theme::bg_card())
                            .text_xs()
                            .text_color(theme::text_primary())
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(pid) = first_pid {
                                    this.select_passage(pid, None, None, false, None, cx);
                                }
                            }))
                            .child(format!("{} ({})", doc.title, doc.passages.len())),
                    );
                }
            }
        }
        left_rail = left_rail.child(nav_list);

        // Live Phase B Queue Pill at bottom of Left Rail
        left_rail = left_rail.child(
            div()
                .p_2()
                .rounded_md()
                .bg(theme::bg_card())
                .border_1()
                .border_color(theme::border_subtle())
                .text_xs()
                .text_color(theme::text_secondary())
                .child(format!(
                    "Phase B Queue: {} pend • {} proc • {} done • {} fail",
                    self.queue_health.pending,
                    self.queue_health.processing,
                    self.queue_health.done,
                    self.queue_health.failed
                )),
        );

        // 4. Center Canvas (Fluid)
        let center_canvas: AnyElement = match self.mode {
            WorkbenchMode::QueryTrace => render_dag_view(
                self.last_trace.as_ref(),
                &self.dag_state,
                self.selected_passage_id,
                |this: &mut Self, act, cx| this.handle_dag_action(act, cx),
                cx,
            )
            .into_any_element(),
            WorkbenchMode::CorpusExplorer => render_corpus_explorer(
                &self.corpus_tree,
                &self.alias_graph,
                &self.corpus_state,
                |this: &mut Self, act, cx| this.handle_corpus_action(act, cx),
                cx,
            )
            .into_any_element(),
            WorkbenchMode::GroundTruthLab => render_ground_truth_lab(
                self.tier1_report.as_ref(),
                self.tier2_report.as_ref(),
                self.golden_report.as_ref(),
                self.lab_busy.as_deref(),
                |this: &mut Self, act, cx| this.handle_lab_action(act, cx),
                cx,
            )
            .into_any_element(),
            WorkbenchMode::ConfigConsole => render_config_console(
                &self.config_state,
                |this: &mut Self, act, cx| this.handle_config_action(act, cx),
                cx,
            )
            .into_any_element(),
        };

        // 5. Right Inspector Drawer (Collapsible)
        let active_query_terms: Vec<String> = self
            .last_trace
            .as_ref()
            .and_then(|t| t.agent_loops.get(self.dag_state.active_loop_idx))
            .and_then(|l| l.inner_search_traces.get(self.dag_state.active_inner_trace_idx))
            .map(|it| it.query_terms.clone())
            .unwrap_or_default();

        let active_bridging_terms: Vec<String> = self
            .last_trace
            .as_ref()
            .and_then(|t| t.agent_loops.get(self.dag_state.active_loop_idx))
            .and_then(|l| l.inner_search_traces.get(self.dag_state.active_inner_trace_idx))
            .map(|it| {
                it.rounds
                    .iter()
                    .flat_map(|r| r.bridging_terms.iter().map(|b| b.term.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let mut body_row = div()
            .flex_1()
            .flex()
            .flex_row()
            .overflow_hidden()
            .child(left_rail)
            .child(center_canvas);

        if self.inspector_open {
            let insp = render_inspector(
                InspectorProps {
                    context: self.inspector_ctx.as_ref(),
                    selected_jev_score: self.selected_jev,
                    selected_bm25_score: self.selected_bm25,
                    selected_protected: self.selected_protected,
                    selected_hop_type: self.selected_hop_type.as_deref(),
                    query_terms: &active_query_terms,
                    bridging_terms: &active_bridging_terms,
                    expand_neighbors: self.expand_neighbors,
                },
                |this: &mut Self, _, _, cx| {
                    this.expand_neighbors = !this.expand_neighbors;
                    cx.notify();
                },
                |this: &mut Self, pid, cx| {
                    this.select_passage(pid, None, None, false, None, cx);
                },
                cx,
            );
            body_row = body_row.child(insp);
        }

        // Bottom Status Line
        let status_line = div()
            .px_3()
            .py_1()
            .bg(theme::bg_panel())
            .border_t_1()
            .border_color(theme::border_subtle())
            .text_xs()
            .text_color(theme::text_muted())
            .child(self.status_banner.clone());

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::bg_root())
            .text_color(theme::text_primary())
            .child(header)
            .child(omnibar)
            .child(body_row)
            .child(status_line)
    }
}

fn mode_tab(
    id: &'static str,
    label: &'static str,
    active: bool,
    target: WorkbenchMode,
    cx: &mut Context<WorkbenchView>,
) -> impl IntoElement {
    div()
        .id(id)
        .cursor_pointer()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(if active {
            theme::accent_blue()
        } else {
            theme::bg_card()
        })
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(if active {
            theme::bg_root()
        } else {
            theme::text_secondary()
        })
        .on_click(cx.listener(move |this, _, _, cx| {
            this.mode = target;
            if target == WorkbenchMode::CorpusExplorer {
                this.refresh_corpus_and_queue();
            }
            cx.notify();
        }))
        .child(label)
}

fn stepper(
    id_prefix: &'static str,
    label: String,
    on_dec: impl Fn(&mut WorkbenchView, &ClickEvent, &mut Window, &mut Context<WorkbenchView>) + 'static,
    on_inc: impl Fn(&mut WorkbenchView, &ClickEvent, &mut Window, &mut Context<WorkbenchView>) + 'static,
    cx: &mut Context<WorkbenchView>,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_1()
        .px_1()
        .py(px(2.0))
        .rounded_sm()
        .bg(theme::bg_card())
        .border_1()
        .border_color(theme::border_subtle())
        .child(
            div()
                .id(SharedString::from(format!("{}-dec", id_prefix)))
                .cursor_pointer()
                .px_1()
                .text_xs()
                .text_color(theme::text_secondary())
                .on_click(cx.listener(on_dec))
                .child("-"),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme::text_primary())
                .child(label),
        )
        .child(
            div()
                .id(SharedString::from(format!("{}-inc", id_prefix)))
                .cursor_pointer()
                .px_1()
                .text_xs()
                .text_color(theme::text_secondary())
                .on_click(cx.listener(on_inc))
                .child("+"),
        )
}
