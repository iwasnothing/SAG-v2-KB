use crate::storage::PassageRecord;
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryPlan {
    pub inferred_intent: String,
    pub rewritten_queries: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageContextItem {
    pub passage_id: i64,
    pub heading: String,
    pub heading_lineage: String,
    pub body: String,
    pub jev_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnswerEvaluation {
    pub candidate_answer: String,
    pub is_relevant: bool,
    pub is_complete: bool,
    pub missing_gaps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryScoreItem {
    pub from_id: i64,
    pub to_id: i64,
    pub score: u8,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadingMismatchItem {
    pub passage_id: i64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2Correctness {
    #[serde(default)]
    pub boundaries: Vec<BoundaryScoreItem>,
    #[serde(default)]
    pub heading_mismatches: Vec<HeadingMismatchItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimAuditItem {
    pub claim: String,
    pub status: String,
    #[serde(default)]
    pub passage_ids: Vec<i64>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneScoreItem {
    pub passage_id: i64,
    pub score: u8,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2Accuracy {
    #[serde(default)]
    pub claims: Vec<ClaimAuditItem>,
    #[serde(default)]
    pub standalone_scores: Vec<StandaloneScoreItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageIrrelevanceItem {
    pub passage_id: i64,
    pub noise_class: String,
    pub topic_dilution: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2Irrelevance {
    #[serde(default)]
    pub passages: Vec<PassageIrrelevanceItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2AuditReport {
    pub doc_id: String,
    pub correctness: Tier2Correctness,
    pub accuracy: Tier2Accuracy,
    pub irrelevance: Tier2Irrelevance,
}

#[async_trait]
pub trait AgenticLlm: Send + Sync {
    async fn plan_and_rewrite_query(
        &self,
        original_query: &str,
        prior_context: &str,
        surfaced_lineages: &[String],
        missing_gaps: &[String],
        loop_index: usize,
    ) -> Result<QueryPlan>;

    async fn synthesize_and_evaluate(
        &self,
        original_query: &str,
        inferred_intent: &str,
        context_passages: &[PassageContextItem],
    ) -> Result<AnswerEvaluation>;

    async fn audit_ingestion_tier2(
        &self,
        doc_id: &str,
        raw_source: &str,
        passages: &[PassageRecord],
    ) -> Result<Tier2AuditReport>;

    async fn health_check(&self) -> Result<String>;
}

#[derive(Clone)]
pub struct OpenAiCompatLlmClient {
    http: Client,
    base_url: String,
    model_id: String,
    api_key: String,
}

impl OpenAiCompatLlmClient {
    pub fn new(base_url: String, model_id: String, api_key: String) -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .expect("reqwest client");
        Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            model_id,
            api_key,
        }
    }

    fn endpoint(&self) -> String {
        if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else {
            format!("{}/chat/completions", self.base_url)
        }
    }

    async fn chat_json(&self, system_prompt: &str, user_prompt: &str) -> Result<serde_json::Value> {
        if self.base_url.trim().is_empty() || self.model_id.trim().is_empty() {
            return Err(anyhow!(
                "OpenAI-compatible LLM Base URL or Model ID is not configured."
            ));
        }

        let body = json!({
            "model": self.model_id,
            "temperature": 0.0,
            "response_format": { "type": "json_object" },
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ]
        });

        let mut req = self.http.post(self.endpoint()).json(&body);
        if !self.api_key.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.api_key.trim()));
        }

        let resp = req
            .send()
            .await
            .context("failed to send request to OpenAI-compatible LLM")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("LLM HTTP {}: {}", status, text));
        }

        let parsed: ChatCompletionResponse = resp
            .json()
            .await
            .context("failed to decode OpenAI-compatible chat response")?;
        let raw = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .ok_or_else(|| anyhow!("LLM returned empty message content"))?;
        let cleaned = strip_json_fences(&raw);
        serde_json::from_str(cleaned)
            .with_context(|| format!("failed to parse JSON from LLM output: {}", cleaned))
    }
}

fn strip_json_fences(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("```json") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else if let Some(rest) = s.strip_prefix("```") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else {
        s
    }
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

#[async_trait]
impl AgenticLlm for OpenAiCompatLlmClient {
    async fn plan_and_rewrite_query(
        &self,
        original_query: &str,
        prior_context: &str,
        surfaced_lineages: &[String],
        missing_gaps: &[String],
        loop_index: usize,
    ) -> Result<QueryPlan> {
        let system = "You are an expert agentic search planner for a lexical FTS5 Knowledge Management system. \
                      Analyze the user query, infer the underlying user intent, and generate 2-3 targeted rewritten queries \
                      enriched with synonyms, domain paraphrases, acronyms/full forms, and relevant ancestor section terms \
                      from heading_lineage when narrowing a follow-up hop. Output ONLY valid JSON: \
                      {\"inferred_intent\": \"...\", \"rewritten_queries\": [\"...\"]}.";

        let user = format!(
            "Loop Iteration: {}\nOriginal User Query: {}\nSurfaced Heading Lineages: {:?}\nMissing Gaps From Prior Loop: {:?}\nPrior Working Context Summary:\n{}",
            loop_index,
            original_query,
            surfaced_lineages,
            missing_gaps,
            if prior_context.is_empty() { "(none)" } else { prior_context }
        );

        let val = self.chat_json(system, &user).await?;
        let mut plan: QueryPlan = serde_json::from_value(val)?;
        if plan.rewritten_queries.is_empty() {
            plan.rewritten_queries.push(original_query.to_string());
        }
        Ok(plan)
    }

    async fn synthesize_and_evaluate(
        &self,
        original_query: &str,
        inferred_intent: &str,
        context_passages: &[PassageContextItem],
    ) -> Result<AnswerEvaluation> {
        let system = "You are a strict grounded-answer synthesizer and completeness auditor. \
                      Synthesize a concise answer strictly grounded in the retrieved passages, citing [passage_id]. \
                      Then evaluate: (1) is_relevant (true if passages directly address user intent without off-topic drift), \
                      (2) is_complete (true if every facet, qualifier, exception, and sub-question is verified), and \
                      (3) missing_gaps (list of concrete unverified gaps if is_complete is false). \
                      Output ONLY valid JSON: {\"candidate_answer\": \"...\", \"is_relevant\": true, \"is_complete\": true, \"missing_gaps\": []}.";

        let mut ctx_buf = String::new();
        for p in context_passages {
            ctx_buf.push_str(&format!(
                "---\n[passage_id: {}] (jev={:.2}) lineage: {} | heading: {}\n{}\n",
                p.passage_id, p.jev_score, p.heading_lineage, p.heading, p.body
            ));
        }

        let user = format!(
            "Original Query: {}\nInferred Intent: {}\n\n### RETRIEVED WORKING CONTEXT\n{}",
            original_query,
            inferred_intent,
            if ctx_buf.is_empty() { "(no passages retrieved)" } else { &ctx_buf }
        );

        let val = self.chat_json(system, &user).await?;
        let eval: AnswerEvaluation = serde_json::from_value(val)?;
        Ok(eval)
    }

    async fn audit_ingestion_tier2(
        &self,
        doc_id: &str,
        raw_source: &str,
        passages: &[PassageRecord],
    ) -> Result<Tier2AuditReport> {
        let system = "You are a strict Knowledge Management ingestion auditor evaluating how a source document \
                      was segmented into retrievable passages. Compare the ORIGINAL SOURCE against the INGESTED PASSAGES. \
                      Be objective, cite exact passage_ids, and output ONLY valid JSON matching the required schema.";

        let mut p_buf = String::new();
        for p in passages {
            p_buf.push_str(&format!(
                "---\npassage_id: {}\nheading: {}\nheading_lineage: {}\nchar_len: {}\nbody:\n{}\n",
                p.passage_id, p.heading, p.heading_lineage, p.char_len, p.body
            ));
        }

        let user = format!(
            "### ORIGINAL SOURCE (Section / Document)\n<source_document>\n{}\n</source_document>\n\n\
             ### INGESTED PASSAGES (Ordered)\n<ingested_passages>\n{}\n</ingested_passages>\n\n\
             ### AUDIT INSTRUCTIONS\n\
             1. CORRECTNESS: For every boundary (i -> i+1), score boundary_cleanliness (0=severed, 1=minor friction, 2=clean). Check if heading & heading_lineage match body.\n\
             2. ACCURACY: Extract up to 8 atomic factual claims and classify each as intact|fragmented|corrupted_or_lost. Score standalone_interpretability (0..2) with heading & heading_lineage.\n\
             3. IRRELEVANCE: Classify each passage as substantive|mixed|boilerplate and flag topic_dilution.\n\n\
             Return JSON matching: {{\"doc_id\":\"{}\",\"correctness\":{{\"boundaries\":[],\"heading_mismatches\":[]}},\"accuracy\":{{\"claims\":[],\"standalone_scores\":[]}},\"irrelevance\":{{\"passages\":[]}}}}",
            raw_source, p_buf, doc_id
        );

        let val = self.chat_json(system, &user).await?;
        let report: Tier2AuditReport = serde_json::from_value(val)?;
        Ok(report)
    }

    async fn health_check(&self) -> Result<String> {
        let val = self
            .chat_json("Return {\"ok\": true}.", "Ping")
            .await?;
        if val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            Ok(format!("Connected to LLM ({})", self.model_id))
        } else {
            Err(anyhow!("Unexpected LLM health check response: {}", val))
        }
    }
}

/// Deterministic offline LLM mock for automated tests and no-key local inspection.
#[derive(Default)]
pub struct MockAgenticLlm {
    pub complete_on_loop: usize,
}

impl MockAgenticLlm {
    pub fn new(complete_on_loop: usize) -> Self {
        Self { complete_on_loop }
    }
}

#[async_trait]
impl AgenticLlm for MockAgenticLlm {
    async fn plan_and_rewrite_query(
        &self,
        original_query: &str,
        _prior_context: &str,
        surfaced_lineages: &[String],
        missing_gaps: &[String],
        loop_index: usize,
    ) -> Result<QueryPlan> {
        let mut rewrites = vec![format!("{} waiver exemption carve-out", original_query)];
        if !missing_gaps.is_empty() {
            rewrites.push(format!("{} {}", original_query, missing_gaps.join(" ")));
        } else if let Some(lin) = surfaced_lineages.first() {
            rewrites.push(format!("{} {}", original_query, lin.replace('>', " ")));
        }
        Ok(QueryPlan {
            inferred_intent: format!(
                "Loop {} intent: verify rules, exceptions, and qualifiers for '{}'",
                loop_index, original_query
            ),
            rewritten_queries: rewrites,
        })
    }

    async fn synthesize_and_evaluate(
        &self,
        original_query: &str,
        _inferred_intent: &str,
        context_passages: &[PassageContextItem],
    ) -> Result<AnswerEvaluation> {
        let ids: Vec<String> = context_passages
            .iter()
            .take(5)
            .map(|p| format!("[{}]", p.passage_id))
            .collect();
        let has_evidence = !context_passages.is_empty();
        let is_complete = has_evidence
            && (self.complete_on_loop == 0 || context_passages.len() >= self.complete_on_loop);
        let missing_gaps = if is_complete {
            vec![]
        } else {
            vec!["Verify approval authority and exception duration".to_string()]
        };
        Ok(AnswerEvaluation {
            candidate_answer: if has_evidence {
                format!(
                    "Grounded answer for '{}' based on passages {}.",
                    original_query,
                    ids.join(", ")
                )
            } else {
                "No supporting passages found in knowledge base.".to_string()
            },
            is_relevant: has_evidence,
            is_complete,
            missing_gaps,
        })
    }

    async fn audit_ingestion_tier2(
        &self,
        doc_id: &str,
        _raw_source: &str,
        passages: &[PassageRecord],
    ) -> Result<Tier2AuditReport> {
        let mut boundaries = Vec::new();
        for win in passages.windows(2) {
            boundaries.push(BoundaryScoreItem {
                from_id: win[0].passage_id,
                to_id: win[1].passage_id,
                score: 2,
                reason: "clean structural boundary".to_string(),
            });
        }
        let standalone_scores = passages
            .iter()
            .map(|p| StandaloneScoreItem {
                passage_id: p.passage_id,
                score: 2,
                reason: "self-contained with heading_lineage".to_string(),
            })
            .collect();
        let irrelevance_passages = passages
            .iter()
            .map(|p| PassageIrrelevanceItem {
                passage_id: p.passage_id,
                noise_class: "substantive".to_string(),
                topic_dilution: false,
                reason: "substantive content".to_string(),
            })
            .collect();
        let claims = passages
            .first()
            .map(|p| {
                vec![ClaimAuditItem {
                    claim: format!("Primary fact in {}", p.heading),
                    status: "intact".to_string(),
                    passage_ids: vec![p.passage_id],
                    reason: "preserved intact".to_string(),
                }]
            })
            .unwrap_or_default();

        Ok(Tier2AuditReport {
            doc_id: doc_id.to_string(),
            correctness: Tier2Correctness {
                boundaries,
                heading_mismatches: vec![],
            },
            accuracy: Tier2Accuracy {
                claims,
                standalone_scores,
            },
            irrelevance: Tier2Irrelevance {
                passages: irrelevance_passages,
            },
        })
    }

    async fn health_check(&self) -> Result<String> {
        Ok("MockAgenticLlm active (offline)".to_string())
    }
}
