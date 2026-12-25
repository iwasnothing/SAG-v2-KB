use anyhow::Result;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, Subcommand};
use sag_core::agentic::{agentic_search, AgenticSearchRequest};
use sag_core::config::SagConfig;
use sag_core::corpus_views::{build_alias_graph, build_corpus_tree, get_passage_context};
use sag_core::decision::{DecisionModel, GeminiDecisionClient, MockDecisionModel};
use sag_core::eval::{run_tier1_gate, run_tier2_gate};
use sag_core::ingest::{drain_phase_b_queue, ingest_file, ingest_folder};
use sag_core::llm::{AgenticLlm, MockAgenticLlm, OpenAiCompatLlmClient};
use sag_core::storage::{EvalTelemetryStore, SagStore};
use sag_core::tokenizer::Tokenizer;
use serde::Deserialize;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "sag-cli", about = "Hybrid SAG v2 Knowledge Management CLI & Read-Only API")]
struct Cli {
    /// Optional path to sag_config.json (defaults to ~/.config/sag-v2/config.json)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Use offline mock models instead of live Gemini / OpenAI-compatible APIs
    #[arg(long, default_value_t = false)]
    mock: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Ingest a single file or recursively ingest a folder (Phase A + optional Phase B flush)
    Ingest {
        path: PathBuf,
        #[arg(long, default_value_t = false)]
        flush_phase_b: bool,
    },
    /// Run a query via the outer Agentic Search Loop (loops > 0) or direct search_km (loops = 0)
    Query {
        query: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = 2)]
        rounds: usize,
        #[arg(long, default_value_t = 3)]
        loops: usize,
        #[arg(long, default_value_t = false)]
        trace: bool,
    },
    /// Run Tier 1 Deterministic Quality Gate (all 6 SQLite WAL audits)
    EvalTier1,
    /// Run Tier 2 LLM-as-a-Judge Quality Gate on up to N documents
    EvalTier2 {
        #[arg(long, default_value_t = 5)]
        max_docs: usize,
    },
    /// Start the Part III §5.3 Read-Only API server
    Serve {
        #[arg(long, default_value_t = 3842)]
        port: u16,
    },
}

struct AppState {
    config: SagConfig,
    store: SagStore,
    tokenizer: Tokenizer,
    use_mock: bool,
}

impl AppState {
    fn decision_model(&self) -> Box<dyn DecisionModel> {
        if self.use_mock || !self.config.has_gemini_key() {
            Box::new(MockDecisionModel::new())
        } else {
            Box::new(GeminiDecisionClient::new(
                self.config.gemini_api_key.clone(),
                self.config.gemini_model_id.clone(),
                self.config.gemini_base_url.clone(),
            ))
        }
    }

    fn agentic_llm(&self) -> Box<dyn AgenticLlm> {
        if self.use_mock || !self.config.has_llm_config() {
            Box::new(MockAgenticLlm::new(1))
        } else {
            Box::new(OpenAiCompatLlmClient::new(
                self.config.llm_base_url.clone(),
                self.config.llm_model_id.clone(),
                self.config.llm_api_key.clone(),
            ))
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let config = match &cli.config {
        Some(p) => SagConfig::load_from(p)?,
        None => SagConfig::load_or_default(),
    };
    let store = SagStore::open(&config.db_path)?;
    let tokenizer = Tokenizer::new();

    match cli.command {
        Commands::Ingest { path, flush_phase_b } => {
            if path.is_dir() {
                let sum = ingest_folder(&store, &config, &tokenizer, &path)?;
                println!("{}", serde_json::to_string_pretty(&sum)?);
            } else {
                let sum = ingest_file(&store, &config, &tokenizer, &path)?;
                println!("{}", serde_json::to_string_pretty(&sum)?);
            }
            if flush_phase_b {
                let dm: Box<dyn DecisionModel> = if cli.mock || !config.has_gemini_key() {
                    Box::new(MockDecisionModel::new())
                } else {
                    Box::new(GeminiDecisionClient::new(
                        config.gemini_api_key.clone(),
                        config.gemini_model_id.clone(),
                        config.gemini_base_url.clone(),
                    ))
                };
                let processed = drain_phase_b_queue(&store, &config, &tokenizer, dm.as_ref()).await?;
                println!("Phase B flushed {} job(s).", processed);
            }
        }
        Commands::Query {
            query,
            top_k,
            rounds,
            loops,
            trace,
        } => {
            let dm: Box<dyn DecisionModel> = if cli.mock || !config.has_gemini_key() {
                Box::new(MockDecisionModel::new())
            } else {
                Box::new(GeminiDecisionClient::new(
                    config.gemini_api_key.clone(),
                    config.gemini_model_id.clone(),
                    config.gemini_base_url.clone(),
                ))
            };
            let llm: Box<dyn AgenticLlm> = if cli.mock || !config.has_llm_config() {
                Box::new(MockAgenticLlm::new(1))
            } else {
                Box::new(OpenAiCompatLlmClient::new(
                    config.llm_base_url.clone(),
                    config.llm_model_id.clone(),
                    config.llm_api_key.clone(),
                ))
            };
            let req = AgenticSearchRequest {
                query,
                top_k,
                max_rounds: rounds,
                max_loop_count: loops,
                include_trace: true,
                pinned_terms: vec![],
                banned_terms: vec![],
            };
            let resp = agentic_search(
                &store,
                &config,
                &tokenizer,
                llm.as_ref(),
                dm.as_ref(),
                &req,
            )
            .await?;

            if trace {
                println!("{}", serde_json::to_string_pretty(&resp.trace)?);
            } else {
                if !resp.final_answer.is_empty() {
                    println!("=== Synthesized Answer ({}) ===\n{}\n", resp.stop_reason, resp.final_answer);
                }
                println!("=== Top {} Passages ===", resp.passages.len());
                for (i, sp) in resp.passages.iter().enumerate() {
                    println!(
                        "{}. [id={}] (jev={:.2}, bm25={:.2}, hop={:?}) {} :: {}",
                        i + 1,
                        sp.passage.passage_id,
                        sp.jev_score,
                        sp.bm25_score,
                        sp.hop_type,
                        sp.passage.heading_lineage,
                        sp.passage.heading
                    );
                }
            }
        }
        Commands::EvalTier1 => {
            let tel = EvalTelemetryStore::open(&config.eval_db_path)?;
            let rep = run_tier1_gate(&store, Some(&tel), env!("CARGO_PKG_VERSION"))?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::EvalTier2 { max_docs } => {
            let tel = EvalTelemetryStore::open(&config.eval_db_path)?;
            let llm: Box<dyn AgenticLlm> = if cli.mock || !config.has_llm_config() {
                Box::new(MockAgenticLlm::new(1))
            } else {
                Box::new(OpenAiCompatLlmClient::new(
                    config.llm_base_url.clone(),
                    config.llm_model_id.clone(),
                    config.llm_api_key.clone(),
                ))
            };
            let rep = run_tier2_gate(
                &store,
                llm.as_ref(),
                &config.llm_model_id,
                Some(&tel),
                env!("CARGO_PKG_VERSION"),
                max_docs,
            )
            .await?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Serve { port } => {
            let state = Arc::new(AppState {
                config,
                store,
                tokenizer,
                use_mock: cli.mock,
            });
            let app = Router::new()
                .route("/api/corpus/tree", get(api_corpus_tree))
                .route("/api/corpus/alias-graph", get(api_alias_graph))
                .route("/api/query/trace", post(api_query_trace))
                .route("/api/passages/:id/context", get(api_passage_context))
                .route("/api/health/queue", get(api_health_queue))
                .with_state(state);

            let addr = SocketAddr::from(([127, 0, 0, 1], port));
            println!("SAG v2 Read-Only API listening on http://{}", addr);
            let listener = tokio::net::TcpListener::bind(addr).await?;
            axum::serve(listener, app).await?;
        }
    }

    Ok(())
}

async fn api_corpus_tree(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let tree = build_corpus_tree(&state.store)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(tree).unwrap()))
}

#[derive(Deserialize)]
struct AliasGraphParams {
    min_idf: Option<f64>,
    min_shared: Option<usize>,
    ego_doc_id: Option<String>,
}

async fn api_alias_graph(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AliasGraphParams>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let graph = build_alias_graph(
        &state.store,
        &state.tokenizer,
        q.min_idf.unwrap_or(1.0),
        q.min_shared.unwrap_or(2),
        q.ego_doc_id.as_deref(),
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(graph).unwrap()))
}

async fn api_query_trace(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AgenticSearchRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let dm = state.decision_model();
    let llm = state.agentic_llm();
    let resp = agentic_search(
        &state.store,
        &state.config,
        &state.tokenizer,
        llm.as_ref(),
        dm.as_ref(),
        &req,
    )
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(resp).unwrap()))
}

async fn api_passage_context(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<i64>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let ctx = get_passage_context(&state.store, &state.tokenizer, id)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    match ctx {
        Some(c) => Ok(Json(serde_json::to_value(c).unwrap())),
        None => Err((StatusCode::NOT_FOUND, format!("passage {} not found", id))),
    }
}

async fn api_health_queue(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let health = state
        .store
        .get_queue_health()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::to_value(health).unwrap()))
}
