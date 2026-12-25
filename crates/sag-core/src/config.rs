use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SagConfig {
    // OpenAI-compatible LLM (Outer Agentic Search Loop & Tier 2 Judge)
    pub llm_base_url: String,
    pub llm_model_id: String,
    pub llm_api_key: String,

    // Gemini Decision API (JEV Decision Model for Phase B & Inner Retrieval)
    pub gemini_api_key: String,
    pub gemini_model_id: String,
    pub gemini_base_url: String,

    // Ingestion & Storage paths
    pub ingest_folder_path: PathBuf,
    pub db_path: PathBuf,
    pub eval_db_path: PathBuf,

    // Phase A (Structure-First Router)
    pub phase_a_min_chars: usize,
    pub phase_a_max_chars: usize,
    pub provisional_chunk_chars: usize,

    // Phase B (Long Flat Unstructured Blocks Only)
    pub phase_b_window_tokens: usize,
    pub phase_b_overlap_ratio: f64,
    pub phase_b_peak_threshold: f64,
    pub phase_b_min_chars: usize,
    pub phase_b_max_chars: usize,

    // Outer Agentic Search Loop
    pub agentic_max_loop_count: usize,

    // Inner Retrieval Loop (search_km)
    pub retrieval_top_k: usize,
    pub retrieval_max_rounds: usize,
    pub retrieval_max_query_terms: usize,
    pub retrieval_initial_candidates: usize,
    pub retrieval_protected_top_n: usize,
    pub retrieval_max_seeds: usize,
    pub retrieval_max_bridging_terms: usize,
    pub lineage_affinity_boost: f64,
    pub hop2_body_and_leaf_heading_only: bool,
}

impl Default for SagConfig {
    fn default() -> Self {
        Self {
            llm_base_url: "https://api.openai.com/v1".to_string(),
            llm_model_id: "gpt-4o-mini".to_string(),
            llm_api_key: std::env::var("OPENAI_API_KEY").unwrap_or_default(),

            gemini_api_key: std::env::var("GEMINI_API_KEY").unwrap_or_default(),
            gemini_model_id: "gemini-2.5-flash".to_string(),
            gemini_base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),

            ingest_folder_path: PathBuf::from("./docs"),
            db_path: PathBuf::from("./data/sag_v2.db"),
            eval_db_path: PathBuf::from("./data/eval_telemetry.db"),

            phase_a_min_chars: 400,
            phase_a_max_chars: 2500,
            provisional_chunk_chars: 2200,

            phase_b_window_tokens: 20_000,
            phase_b_overlap_ratio: 0.10,
            phase_b_peak_threshold: 0.70,
            phase_b_min_chars: 400,
            phase_b_max_chars: 3000,

            agentic_max_loop_count: 3,

            retrieval_top_k: 10,
            retrieval_max_rounds: 2,
            retrieval_max_query_terms: 80,
            retrieval_initial_candidates: 100,
            retrieval_protected_top_n: 5,
            retrieval_max_seeds: 10,
            retrieval_max_bridging_terms: 20,
            lineage_affinity_boost: 0.25,
            hop2_body_and_leaf_heading_only: true,
        }
    }
}

impl SagConfig {
    pub fn default_config_path() -> PathBuf {
        let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("sag-v2").join("config.json")
    }

    pub fn load_or_default() -> Self {
        let path = Self::default_config_path();
        Self::load_from(&path).unwrap_or_default()
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        let mut cfg: SagConfig = serde_json::from_str(&content)
            .with_context(|| format!("failed to parse config at {}", path.display()))?;
        if cfg.gemini_api_key.trim().is_empty() {
            if let Ok(env_key) = std::env::var("GEMINI_API_KEY") {
                cfg.gemini_api_key = env_key;
            }
        }
        if cfg.llm_api_key.trim().is_empty() {
            if let Ok(env_key) = std::env::var("OPENAI_API_KEY") {
                cfg.llm_api_key = env_key;
            }
        }
        Ok(cfg)
    }

    pub fn save_default(&self) -> Result<PathBuf> {
        let path = Self::default_config_path();
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    pub fn has_gemini_key(&self) -> bool {
        !self.gemini_api_key.trim().is_empty()
    }

    pub fn has_llm_config(&self) -> bool {
        !self.llm_base_url.trim().is_empty() && !self.llm_model_id.trim().is_empty()
    }
}
