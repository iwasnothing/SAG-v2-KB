use crate::tokenizer::Tokenizer;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateInput {
    pub passage_id: i64,
    pub heading: String,
    pub heading_lineage: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceJudgment {
    pub passage_id: i64,
    pub prob_p: f64,
    pub reason: String,
}

#[async_trait]
pub trait DecisionModel: Send + Sync {
    /// Phase B: single-pass batched boundary scoring for [B1]..[Bn] markers.
    async fn score_boundaries(
        &self,
        window_text: &str,
        marker_ids: &[String],
    ) -> Result<HashMap<String, f64>>;

    /// Inner Retrieval: evidence judgment conditioned on (query, shared_context, heading_lineage, candidate).
    async fn judge_evidence(
        &self,
        query: &str,
        shared_context: &str,
        candidates: &[CandidateInput],
    ) -> Result<Vec<EvidenceJudgment>>;

    /// Health check for GUI Config Console "Test Gemini Connection".
    async fn health_check(&self) -> Result<String>;
}

#[derive(Clone)]
pub struct GeminiDecisionClient {
    http: Client,
    api_key: String,
    model_id: String,
    base_url: String,
}

impl GeminiDecisionClient {
    pub fn new(api_key: String, model_id: String, base_url: String) -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("reqwest client");
        Self {
            http,
            api_key,
            model_id,
            base_url: base_url.trim_end_matches('/').to_string(),
        }
    }

    fn endpoint(&self) -> String {
        format!(
            "{}/models/{}:generateContent",
            self.base_url, self.model_id
        )
    }

    async fn call_structured_json(
        &self,
        system_instruction: &str,
        user_prompt: &str,
        response_schema: serde_json::Value,
    ) -> Result<serde_json::Value> {
        if self.api_key.trim().is_empty() {
            return Err(anyhow!(
                "Gemini API key is not configured. Open the Config Console to set it."
            ));
        }

        let body = json!({
            "system_instruction": {
                "parts": [{ "text": system_instruction }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": user_prompt }]
            }],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": response_schema
            }
        });

        let mut last_err = None;
        for attempt in 0..3 {
            let resp = self
                .http
                .post(self.endpoint())
                .header("x-goog-api-key", &self.api_key)
                .json(&body)
                .send()
                .await;

            match resp {
                Ok(r) if r.status().is_success() => {
                    let parsed: GeminiResponse = r
                        .json()
                        .await
                        .context("failed to decode Gemini JSON response")?;
                    let text = parsed
                        .candidates
                        .into_iter()
                        .next()
                        .and_then(|c| c.content.parts.into_iter().next())
                        .and_then(|p| p.text)
                        .ok_or_else(|| anyhow!("Gemini returned empty candidate text"))?;
                    let val: serde_json::Value = serde_json::from_str(&text)
                        .with_context(|| format!("Gemini returned non-JSON text: {}", text))?;
                    return Ok(val);
                }
                Ok(r) if r.status().as_u16() == 429 || r.status().is_server_error() => {
                    let status = r.status();
                    let err_body = r.text().await.unwrap_or_default();
                    last_err = Some(anyhow!("Gemini HTTP {}: {}", status, err_body));
                    tokio::time::sleep(Duration::from_millis(400 * (1 << attempt))).await;
                }
                Ok(r) => {
                    let status = r.status();
                    let err_body = r.text().await.unwrap_or_default();
                    return Err(anyhow!("Gemini HTTP {}: {}", status, err_body));
                }
                Err(e) => {
                    last_err = Some(anyhow!("Gemini request error: {}", e));
                    tokio::time::sleep(Duration::from_millis(400 * (1 << attempt))).await;
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("Gemini request failed after retries")))
    }
}

#[derive(Deserialize)]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: GeminiContent,
}

#[derive(Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Deserialize)]
struct GeminiPart {
    text: Option<String>,
}

#[async_trait]
impl DecisionModel for GeminiDecisionClient {
    async fn score_boundaries(
        &self,
        window_text: &str,
        marker_ids: &[String],
    ) -> Result<HashMap<String, f64>> {
        if marker_ids.is_empty() {
            return Ok(HashMap::new());
        }

        let system = "You are a calibrated non-autoregressive boundary decision model (JEV). \
                      For each numbered marker [B#] in the text, output the probability prob_p in [0.0, 1.0] \
                      that a distinct new logical topic or section begins at marker [B#]. \
                      Avoid splitting a rule from its exception, a list from its lead-in, or a pronoun from its antecedent.";

        let questions = marker_ids
            .iter()
            .map(|id| {
                format!(
                    "- {}: Does a distinct new logical topic or section begin at marker [{}]?",
                    id, id
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!(
            "### TEXT WINDOW\n{}\n\n### BOUNDARY QUESTIONS\n{}",
            window_text, questions
        );

        let schema = json!({
            "type": "OBJECT",
            "properties": {
                "scores": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "marker_id": { "type": "STRING" },
                            "prob_p": { "type": "NUMBER" }
                        },
                        "required": ["marker_id", "prob_p"]
                    }
                }
            },
            "required": ["scores"]
        });

        let val = self.call_structured_json(system, &prompt, schema).await?;
        let mut out = HashMap::new();
        if let Some(arr) = val.get("scores").and_then(|v| v.as_array()) {
            for item in arr {
                if let (Some(id), Some(p)) = (
                    item.get("marker_id").and_then(|v| v.as_str()),
                    item.get("prob_p").and_then(|v| v.as_f64()),
                ) {
                    out.insert(id.to_string(), p.clamp(0.0, 1.0));
                }
            }
        }
        for id in marker_ids {
            out.entry(id.clone()).or_insert(0.0);
        }
        Ok(out)
    }

    async fn judge_evidence(
        &self,
        query: &str,
        shared_context: &str,
        candidates: &[CandidateInput],
    ) -> Result<Vec<EvidenceJudgment>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let system = "You are a calibrated evidence decision model (JEV) for multi-hop retrieval. \
                      Score each candidate passage with prob_p in [0.0, 1.0] indicating whether it supplies \
                      a NECESSARY FACT for answering the query (not generic topical similarity). \
                      Use each passage's heading_lineage to disambiguate scope (jurisdiction, product tier, policy year, exceptions).";

        let schema = json!({
            "type": "OBJECT",
            "properties": {
                "judgments": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "passage_id": { "type": "INTEGER" },
                            "prob_p": { "type": "NUMBER" },
                            "reason": { "type": "STRING" }
                        },
                        "required": ["passage_id", "prob_p", "reason"]
                    }
                }
            },
            "required": ["judgments"]
        });

        let mut all = Vec::with_capacity(candidates.len());
        // Batch in chunks of 25 for low latency and high scoring accuracy.
        for chunk in candidates.chunks(25) {
            let mut buf = format!(
                "### QUERY\n{}\n\n### SHARED CONTEXT\n{}\n\n### CANDIDATE PASSAGES\n",
                query,
                if shared_context.is_empty() {
                    "(none yet)"
                } else {
                    shared_context
                }
            );
            for c in chunk {
                buf.push_str(&format!(
                    "---\npassage_id: {}\nheading_lineage: {}\nheading: {}\nbody:\n{}\n",
                    c.passage_id, c.heading_lineage, c.heading, c.body
                ));
            }
            let val = self.call_structured_json(system, &buf, schema.clone()).await?;
            let mut seen = HashSet::new();
            if let Some(arr) = val.get("judgments").and_then(|v| v.as_array()) {
                for item in arr {
                    if let (Some(pid), Some(p)) = (
                        item.get("passage_id").and_then(|v| v.as_i64()),
                        item.get("prob_p").and_then(|v| v.as_f64()),
                    ) {
                        let reason = item
                            .get("reason")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        seen.insert(pid);
                        all.push(EvidenceJudgment {
                            passage_id: pid,
                            prob_p: p.clamp(0.0, 1.0),
                            reason,
                        });
                    }
                }
            }
            for c in chunk {
                if !seen.contains(&c.passage_id) {
                    all.push(EvidenceJudgment {
                        passage_id: c.passage_id,
                        prob_p: 0.0,
                        reason: "omitted by model".to_string(),
                    });
                }
            }
        }

        Ok(all)
    }

    async fn health_check(&self) -> Result<String> {
        let schema = json!({
            "type": "OBJECT",
            "properties": {
                "ok": { "type": "BOOLEAN" }
            },
            "required": ["ok"]
        });
        let val = self
            .call_structured_json(
                "Return {\"ok\": true}.",
                "Ping",
                schema,
            )
            .await?;
        let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        if ok {
            Ok(format!("Connected to Gemini ({})", self.model_id))
        } else {
            Err(anyhow!("Unexpected Gemini health check response: {}", val))
        }
    }
}

/// Deterministic offline decision model for unit tests and local preview before API key setup.
#[derive(Default)]
pub struct MockDecisionModel {
    tokenizer: Tokenizer,
}

impl MockDecisionModel {
    pub fn new() -> Self {
        Self {
            tokenizer: Tokenizer::new(),
        }
    }
}

#[async_trait]
impl DecisionModel for MockDecisionModel {
    async fn score_boundaries(
        &self,
        window_text: &str,
        marker_ids: &[String],
    ) -> Result<HashMap<String, f64>> {
        let mut scores = HashMap::new();
        for (idx, id) in marker_ids.iter().enumerate() {
            let tag = format!("[{}]", id);
            let p = if let Some(pos) = window_text.find(&tag) {
                let after = &window_text[pos + tag.len()..];
                let preview = after.trim_start().chars().take(60).collect::<String>();
                if preview.starts_with("Section")
                    || preview.starts_with("Topic")
                    || preview.starts_with("Chapter")
                    || preview.starts_with("Part")
                    || idx % 3 == 1
                {
                    0.85
                } else {
                    0.35
                }
            } else {
                0.20
            };
            scores.insert(id.clone(), p);
        }
        Ok(scores)
    }

    async fn judge_evidence(
        &self,
        query: &str,
        shared_context: &str,
        candidates: &[CandidateInput],
    ) -> Result<Vec<EvidenceJudgment>> {
        let q_tokens: HashSet<String> = self.tokenizer.tokenize(query).into_iter().collect();
        let ctx_tokens: HashSet<String> = self
            .tokenizer
            .tokenize(shared_context)
            .into_iter()
            .collect();

        let mut out = Vec::with_capacity(candidates.len());
        for c in candidates {
            let c_tokens: HashSet<String> = self
                .tokenizer
                .tokenize(&format!("{} {} {}", c.heading_lineage, c.heading, c.body))
                .into_iter()
                .collect();
            let q_overlap = q_tokens.intersection(&c_tokens).count() as f64;
            let ctx_overlap = ctx_tokens.intersection(&c_tokens).count() as f64;
            let q_ratio = if q_tokens.is_empty() {
                0.0
            } else {
                q_overlap / q_tokens.len() as f64
            };
            let ctx_boost = if ctx_tokens.is_empty() {
                0.0
            } else {
                (ctx_overlap / (ctx_tokens.len() as f64).max(1.0)).min(0.45)
            };
            let prob_p = (0.15 + q_ratio * 0.65 + ctx_boost).clamp(0.05, 0.99);
            out.push(EvidenceJudgment {
                passage_id: c.passage_id,
                prob_p,
                reason: format!(
                    "mock lexical overlap={:.2}, context_boost={:.2}",
                    q_ratio, ctx_boost
                ),
            });
        }
        Ok(out)
    }

    async fn health_check(&self) -> Result<String> {
        Ok("MockDecisionModel active (offline)".to_string())
    }
}
