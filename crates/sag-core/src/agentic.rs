use crate::config::SagConfig;
use crate::decision::DecisionModel;
use crate::llm::{AgenticLlm, PassageContextItem};
use crate::retrieval::{search_km, RetrievalTrace, ScoredPassage, SearchRequest};
use crate::storage::SagStore;
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticSearchRequest {
    pub query: String,
    pub top_k: usize,
    pub max_rounds: usize,
    pub max_loop_count: usize,
    pub include_trace: bool,
    #[serde(default)]
    pub pinned_terms: Vec<String>,
    #[serde(default)]
    pub banned_terms: Vec<String>,
}

impl AgenticSearchRequest {
    pub fn from_config(query: impl Into<String>, cfg: &SagConfig) -> Self {
        Self {
            query: query.into(),
            top_k: cfg.retrieval_top_k,
            max_rounds: cfg.retrieval_max_rounds,
            max_loop_count: cfg.agentic_max_loop_count,
            include_trace: true,
            pinned_terms: Vec::new(),
            banned_terms: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentLoopEvaluation {
    pub is_relevant: bool,
    pub is_complete: bool,
    pub missing_gaps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentLoopTrace {
    pub loop_index: usize,
    pub inferred_intent: String,
    pub rewritten_queries: Vec<String>,
    pub inner_search_traces: Vec<RetrievalTrace>,
    pub candidate_answer: String,
    pub evaluation: AgentLoopEvaluation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticSearchTrace {
    pub original_query: String,
    pub max_loop_count: usize,
    pub agent_loops: Vec<AgentLoopTrace>,
    pub stop_reason: String,
    pub final_answer: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgenticSearchResponse {
    pub final_answer: String,
    pub stop_reason: String,
    pub passages: Vec<ScoredPassage>,
    pub trace: AgenticSearchTrace,
}

/// Outer LLM Agentic Search Loop:
/// 1. Query Planning & Rewrite (inferred intent + synonyms + heading_lineage narrowing)
/// 2. Execute inner `search_km` for each rewritten query & merge deduplicated working context
/// 3. Synthesize grounded candidate answer & evaluate Relevance + Completeness + missing_gaps
/// 4. Loop back until complete_and_relevant, no_new_evidence, or max_loop_count reached.
pub async fn agentic_search(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    llm: &dyn AgenticLlm,
    decision_model: &dyn DecisionModel,
    req: &AgenticSearchRequest,
) -> Result<AgenticSearchResponse> {
    // If max_loop_count == 0, run direct inner search_km without outer LLM loop.
    if req.max_loop_count == 0 {
        let inner_req = SearchRequest {
            query: req.query.clone(),
            top_k: req.top_k,
            max_rounds: req.max_rounds,
            include_trace: true,
            pinned_terms: req.pinned_terms.clone(),
            banned_terms: req.banned_terms.clone(),
        };
        let inner = search_km(store, config, tokenizer, decision_model, &inner_req).await?;
        let traces = inner.trace.into_iter().collect::<Vec<_>>();
        let trace = AgenticSearchTrace {
            original_query: req.query.clone(),
            max_loop_count: 0,
            agent_loops: vec![AgentLoopTrace {
                loop_index: 0,
                inferred_intent: "Direct search_km (outer agentic loop disabled)".to_string(),
                rewritten_queries: vec![req.query.clone()],
                inner_search_traces: traces,
                candidate_answer: String::new(),
                evaluation: AgentLoopEvaluation {
                    is_relevant: !inner.results.is_empty(),
                    is_complete: true,
                    missing_gaps: Vec::new(),
                },
            }],
            stop_reason: "direct_search_km".to_string(),
            final_answer: String::new(),
        };
        return Ok(AgenticSearchResponse {
            final_answer: String::new(),
            stop_reason: "direct_search_km".to_string(),
            passages: inner.results,
            trace,
        });
    }

    let mut cumulative: HashMap<i64, ScoredPassage> = HashMap::new();
    let mut visited_ids: HashSet<i64> = HashSet::new();
    let mut surfaced_lineages: Vec<String> = Vec::new();
    let mut missing_gaps: Vec<String> = Vec::new();
    let mut prior_context_summary = String::new();

    let mut agent_loops: Vec<AgentLoopTrace> = Vec::new();
    let mut final_answer = String::new();
    let mut stop_reason = "max_loop_count_reached".to_string();

    for loop_idx in 1..=req.max_loop_count {
        // Step 1: Query Planning & Rewrite (Intent + Synonyms + Lineage)
        let plan = llm
            .plan_and_rewrite_query(
                &req.query,
                &prior_context_summary,
                &surfaced_lineages,
                &missing_gaps,
                loop_idx,
            )
            .await?;

        // Step 2: Execute inner `search_km` for each planned query & merge deduplicated context
        let mut inner_traces = Vec::new();
        let mut newly_added_count = 0usize;

        for rq in &plan.rewritten_queries {
            let inner_req = SearchRequest {
                query: rq.clone(),
                top_k: req.top_k,
                max_rounds: req.max_rounds,
                include_trace: req.include_trace,
                pinned_terms: req.pinned_terms.clone(),
                banned_terms: req.banned_terms.clone(),
            };
            let resp = search_km(store, config, tokenizer, decision_model, &inner_req).await?;
            if let Some(t) = resp.trace {
                inner_traces.push(t);
            }
            for sp in resp.results {
                let pid = sp.passage.passage_id;
                if visited_ids.insert(pid) {
                    newly_added_count += 1;
                }
                if !sp.passage.heading_lineage.is_empty()
                    && !surfaced_lineages.contains(&sp.passage.heading_lineage)
                {
                    surfaced_lineages.push(sp.passage.heading_lineage.clone());
                }
                cumulative
                    .entry(pid)
                    .and_modify(|existing| {
                        if sp.jev_score > existing.jev_score {
                            existing.jev_score = sp.jev_score;
                        }
                    })
                    .or_insert(sp);
            }
        }

        // Build ranked working context
        let mut ranked_working: Vec<ScoredPassage> = cumulative.values().cloned().collect();
        ranked_working.sort_by(|a, b| {
            b.jev_score
                .partial_cmp(&a.jev_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let working_items: Vec<PassageContextItem> = ranked_working
            .iter()
            .take(req.top_k.max(12))
            .map(|sp| PassageContextItem {
                passage_id: sp.passage.passage_id,
                heading: sp.passage.heading.clone(),
                heading_lineage: sp.passage.heading_lineage.clone(),
                body: sp.passage.body.clone(),
                jev_score: sp.jev_score,
            })
            .collect();

        // Step 3: Answer Synthesis & Relevance/Completeness Evaluation
        let eval = llm
            .synthesize_and_evaluate(&req.query, &plan.inferred_intent, &working_items)
            .await?;

        final_answer = eval.candidate_answer.clone();
        missing_gaps = eval.missing_gaps.clone();
        prior_context_summary = working_items
            .iter()
            .take(6)
            .map(|p| {
                let preview: String = p.body.chars().take(240).collect();
                format!("[{}] ({}) {}", p.passage_id, p.heading_lineage, preview)
            })
            .collect::<Vec<_>>()
            .join("\n");

        let is_done = eval.is_relevant && eval.is_complete;
        agent_loops.push(AgentLoopTrace {
            loop_index: loop_idx,
            inferred_intent: plan.inferred_intent,
            rewritten_queries: plan.rewritten_queries,
            inner_search_traces: inner_traces,
            candidate_answer: eval.candidate_answer,
            evaluation: AgentLoopEvaluation {
                is_relevant: eval.is_relevant,
                is_complete: eval.is_complete,
                missing_gaps: eval.missing_gaps,
            },
        });

        // Step 4: Loop-Back & Termination
        if is_done {
            stop_reason = "complete_and_relevant".to_string();
            break;
        }
        if newly_added_count == 0 {
            stop_reason = "no_new_evidence".to_string();
            break;
        }
    }

    if stop_reason == "max_loop_count_reached" && !missing_gaps.is_empty() {
        final_answer.push_str(&format!(
            "\n\n[Unverified gaps after {} loops: {}]",
            req.max_loop_count,
            missing_gaps.join("; ")
        ));
    }

    let mut final_passages: Vec<ScoredPassage> = cumulative.into_values().collect();
    final_passages.sort_by(|a, b| {
        b.jev_score
            .partial_cmp(&a.jev_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    final_passages.truncate(req.top_k);

    let trace = AgenticSearchTrace {
        original_query: req.query.clone(),
        max_loop_count: req.max_loop_count,
        agent_loops,
        stop_reason: stop_reason.clone(),
        final_answer: final_answer.clone(),
    };

    Ok(AgenticSearchResponse {
        final_answer,
        stop_reason,
        passages: final_passages,
        trace,
    })
}
