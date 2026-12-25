use crate::config::SagConfig;
use crate::decision::{CandidateInput, DecisionModel};
use crate::storage::{PassageRecord, SagStore};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    pub top_k: usize,
    pub max_rounds: usize,
    pub include_trace: bool,
    #[serde(default)]
    pub pinned_terms: Vec<String>,
    #[serde(default)]
    pub banned_terms: Vec<String>,
}

impl SearchRequest {
    pub fn from_config(query: impl Into<String>, cfg: &SagConfig) -> Self {
        Self {
            query: query.into(),
            top_k: cfg.retrieval_top_k,
            max_rounds: cfg.retrieval_max_rounds,
            include_trace: true,
            pinned_terms: Vec::new(),
            banned_terms: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceCandidate {
    pub passage_id: i64,
    pub heading: String,
    pub heading_lineage: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_type: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggered_by_terms: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triggered_by_lineage: Option<String>,
    pub bm25_score: f64,
    pub protected: bool,
    pub jev_score_before: f64,
    pub jev_score_after: f64,
    pub selected_as_seed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgingTermTrace {
    pub term: String,
    pub idf: f64,
    pub source_passage_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageAnchorTrace {
    pub lineage_prefix: String,
    pub source_passage_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalRoundTrace {
    pub round: usize,
    pub hop_scope: String,
    pub candidates: Vec<TraceCandidate>,
    pub bridging_terms: Vec<BridgingTermTrace>,
    pub lineage_anchors: Vec<LineageAnchorTrace>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalTrace {
    pub query: String,
    pub query_terms: Vec<String>,
    pub rounds: Vec<RetrievalRoundTrace>,
    pub final_top_k: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredPassage {
    pub passage: PassageRecord,
    pub bm25_score: f64,
    pub jev_score: f64,
    pub protected: bool,
    pub hop_type: Option<String>,
    pub triggered_by_terms: Vec<String>,
    pub triggered_by_lineage: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub results: Vec<ScoredPassage>,
    pub trace: Option<RetrievalTrace>,
}

struct PoolEntry {
    passage: PassageRecord,
    bm25_score: f64,
    protected: bool,
    jev_before: f64,
    jev_after: f64,
    expanded_as_seed: bool,
    round_discovered: usize,
    hop_type: Option<String>,
    triggered_by_terms: Vec<String>,
    triggered_by_lineage: Option<String>,
}

/// Inner retrieval engine (`search_km`):
/// Iterative passage -> (bridging term + heading lineage) -> passage multi-hop loop.
/// Enforces:
/// - Round 0 BM25 weights: title=2.0, heading=2.0, heading_lineage=1.5, body=1.0
/// - Structural lineage hops via `idx_passages_doc_lineage` + lexical lineage-affinity boost
/// - Hop 1 -> Hop 2 (Round 2) strict `{heading body}` column filter (title=0, heading_lineage=0)
pub async fn search_km(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    decision_model: &dyn DecisionModel,
    req: &SearchRequest,
) -> Result<SearchResponse> {
    let query_terms = tokenizer.distinct_tokens(&req.query, config.retrieval_max_query_terms);
    let banned_set: HashSet<String> = req
        .banned_terms
        .iter()
        .map(|t| Tokenizer::fold_accents(t))
        .collect();

    let (total_passages, term_df) = store.get_corpus_stats()?;

    // Round 0: Initial BM25 recall with title=2, heading=2, heading_lineage=1.5, body=1
    let mut r0_terms = query_terms.clone();
    // Lightweight alias/sub-phrase repair: add accent-folded multi-word aliases if present
    for alias in tokenizer.extract_lexical_aliases(&req.query) {
        let folded = Tokenizer::fold_accents(&alias);
        if !r0_terms.contains(&folded) && r0_terms.len() < config.retrieval_max_query_terms {
            r0_terms.push(folded);
        }
    }

    let r0_match = build_or_match(&r0_terms);
    let r0_hits = store.search_fts_bm25(
        &r0_match,
        (2.0, 2.0, 1.5, 1.0),
        config.retrieval_initial_candidates,
    )?;

    let mut pool: HashMap<i64, PoolEntry> = HashMap::new();
    let mut visited: HashSet<i64> = HashSet::new();

    for (idx, hit) in r0_hits.into_iter().enumerate() {
        let pid = hit.passage.passage_id;
        visited.insert(pid);
        pool.insert(
            pid,
            PoolEntry {
                passage: hit.passage,
                bm25_score: hit.bm25_score,
                protected: idx < config.retrieval_protected_top_n,
                jev_before: 0.0,
                jev_after: 0.0,
                expanded_as_seed: false,
                round_discovered: 0,
                hop_type: Some("round0_bm25".to_string()),
                triggered_by_terms: Vec::new(),
                triggered_by_lineage: None,
            },
        );
    }

    // Score Round 0 candidates with Gemini JEV decision model conditioned on heading_lineage
    score_pool_entries(&req.query, "", &mut pool, None, decision_model, true).await?;

    let mut round_traces: Vec<RetrievalRoundTrace> = Vec::new();
    let mut shared_context = build_shared_context(&pool, 5);

    // Expansion rounds: 1..=max_rounds (capped at 2 per blueprint)
    let max_rounds = req.max_rounds.min(2);
    for round in 1..=max_rounds {
        // Select up to 10 high-scoring unexpanded seeds
        let mut seed_candidates: Vec<(i64, f64)> = pool
            .values()
            .filter(|e| !e.expanded_as_seed)
            .map(|e| (e.passage.passage_id, e.jev_after))
            .collect();
        seed_candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let seed_ids: Vec<i64> = seed_candidates
            .into_iter()
            .take(config.retrieval_max_seeds)
            .map(|(pid, _)| pid)
            .collect();

        if seed_ids.is_empty() {
            break;
        }

        // Extract bridging terms (up to 20) + lineage anchors from selected seeds
        let (bridging_terms, lineage_anchors) = extract_bridging_and_lineage(
            &pool,
            &seed_ids,
            &query_terms,
            &req.pinned_terms,
            &banned_set,
            total_passages,
            &term_df,
            tokenizer,
            config.retrieval_max_bridging_terms,
        );

        // Snapshot previous round's trace before expanding
        let prev_round = round - 1;
        let prev_scope = if prev_round == 0 {
            "all_fields (title=2, heading=2, heading_lineage=1.5, body=1)".to_string()
        } else {
            "lexical_bridge + lineage_hop".to_string()
        };
        if round_traces.len() == prev_round {
            round_traces.push(RetrievalRoundTrace {
                round: prev_round,
                hop_scope: prev_scope,
                candidates: snapshot_round_candidates(&pool, prev_round, &seed_ids),
                bridging_terms: bridging_terms.clone(),
                lineage_anchors: lineage_anchors.clone(),
            });
        }

        for sid in &seed_ids {
            if let Some(entry) = pool.get_mut(sid) {
                entry.expanded_as_seed = true;
            }
        }

        if bridging_terms.is_empty() && lineage_anchors.is_empty() {
            break;
        }

        // Hop 1 -> Hop 2 (round == 2) Guardrail:
        // Restrict bridging-term FTS5 activation strictly to `body` + leaf `heading` only
        // (ignoring top-level document `title` and `heading_lineage`).
        let restrict_body_leaf_only = round >= 2 && config.hop2_body_and_leaf_heading_only;

        // Track newly discovered candidates for this round
        let mut new_entries: HashMap<i64, PoolEntry> = HashMap::new();

        // A. Lexical Bridging Hop
        let seed_lineage_prefixes: HashSet<String> = lineage_anchors
            .iter()
            .map(|a| a.lineage_prefix.clone())
            .collect();
        let seed_lineage_tokens: HashSet<String> = seed_lineage_prefixes
            .iter()
            .flat_map(|p| tokenizer.tokenize(p))
            .collect();

        for bt in &bridging_terms {
            let match_expr = if restrict_body_leaf_only {
                // FTS5 column filter restricting activation to {heading body} only
                format!("{{heading body}} : {}", Tokenizer::fts5_escape(&bt.term))
            } else {
                let escaped_bt = Tokenizer::fts5_escape(&bt.term);
                if query_terms.is_empty() {
                    escaped_bt
                } else {
                    let q_or = build_or_match(&query_terms[..query_terms.len().min(12)]);
                    format!("{} AND ({} OR {})", escaped_bt, escaped_bt, q_or)
                }
            };

            let weights = if restrict_body_leaf_only {
                (0.0, 2.0, 0.0, 1.0)
            } else {
                (2.0, 2.0, 1.5, 1.0)
            };

            let hits = store.search_fts_bm25(&match_expr, weights, 15)?;
            for hit in hits {
                let pid = hit.passage.passage_id;
                if visited.contains(&pid) {
                    continue;
                }
                // Lineage-affinity boost on lexical bridging hops (Round 1)
                let mut score = hit.bm25_score;
                let mut matched_lineage: Option<String> = None;
                if !restrict_body_leaf_only && !hit.passage.heading_lineage.is_empty() {
                    if let Some(pref) = seed_lineage_prefixes
                        .iter()
                        .find(|p| hit.passage.heading_lineage.starts_with(p.as_str()))
                    {
                        score *= 1.0 + config.lineage_affinity_boost;
                        matched_lineage = Some(pref.clone());
                    } else {
                        let cand_lin_toks: HashSet<String> =
                            tokenizer.tokenize(&hit.passage.heading_lineage).into_iter().collect();
                        if !cand_lin_toks.is_disjoint(&seed_lineage_tokens) {
                            score *= 1.0 + (config.lineage_affinity_boost * 0.5);
                        }
                    }
                }

                new_entries
                    .entry(pid)
                    .and_modify(|e| {
                        if !e.triggered_by_terms.contains(&bt.term) {
                            e.triggered_by_terms.push(bt.term.clone());
                        }
                        if score > e.bm25_score {
                            e.bm25_score = score;
                        }
                        if e.triggered_by_lineage.is_none() {
                            e.triggered_by_lineage = matched_lineage.clone();
                        }
                    })
                    .or_insert_with(|| PoolEntry {
                        passage: hit.passage,
                        bm25_score: score,
                        protected: false,
                        jev_before: 0.0,
                        jev_after: 0.0,
                        expanded_as_seed: false,
                        round_discovered: round,
                        hop_type: Some(if restrict_body_leaf_only {
                            "lexical_bridge_body_leaf_only".to_string()
                        } else {
                            "lexical_bridge".to_string()
                        }),
                        triggered_by_terms: vec![bt.term.clone()],
                        triggered_by_lineage: matched_lineage,
                    });
            }
        }

        // B. Structural Lineage Hop via `idx_passages_doc_lineage` (sibling/parent/child)
        for sid in &seed_ids {
            if let Some(seed) = pool.get(sid) {
                if let Some(parent_prefix) =
                    Tokenizer::parent_lineage_prefix(&seed.passage.heading_lineage)
                {
                    let neighbors = store.fetch_lineage_neighbors(
                        &seed.passage.doc_id,
                        &parent_prefix,
                        &seed.passage.heading_lineage,
                        &visited,
                        8,
                    )?;
                    for (neighbor, hop_kind) in neighbors {
                        let pid = neighbor.passage_id;
                        new_entries
                            .entry(pid)
                            .and_modify(|e| {
                                let existing = e.hop_type.clone().unwrap_or_default();
                                if !existing.contains(&hop_kind) {
                                    e.hop_type = Some(format!("{}+{}", existing, hop_kind));
                                }
                                e.triggered_by_lineage = Some(parent_prefix.clone());
                            })
                            .or_insert_with(|| PoolEntry {
                                passage: neighbor,
                                bm25_score: 0.0,
                                protected: false,
                                jev_before: 0.0,
                                jev_after: 0.0,
                                expanded_as_seed: false,
                                round_discovered: round,
                                hop_type: Some(hop_kind),
                                triggered_by_terms: Vec::new(),
                                triggered_by_lineage: Some(parent_prefix.clone()),
                            });
                    }
                }
            }
        }

        if new_entries.is_empty() {
            break;
        }

        // Interleave & cap new candidates to 100
        let mut ranked_new: Vec<PoolEntry> = new_entries.into_values().collect();
        ranked_new.sort_by(|a, b| {
            b.bm25_score
                .partial_cmp(&a.bm25_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked_new.truncate(100);

        let new_ids: HashSet<i64> = ranked_new.iter().map(|e| e.passage.passage_id).collect();
        for entry in ranked_new {
            let pid = entry.passage.passage_id;
            visited.insert(pid);
            pool.insert(pid, entry);
        }

        // Score newly added candidates first (jev_score_before)
        score_pool_entries(
            &req.query,
            &shared_context,
            &mut pool,
            Some(&new_ids),
            decision_model,
            true,
        )
        .await?;

        // Refresh shared_context with top evidence (including heading_lineage) and rescore pool (jev_score_after)
        shared_context = build_shared_context(&pool, 6);
        score_pool_entries(&req.query, &shared_context, &mut pool, None, decision_model, false)
            .await?;

        let scope_label = if restrict_body_leaf_only {
            "Hop 1->2: body + leaf heading only (title=0, heading_lineage=0) + structural lineage"
                .to_string()
        } else {
            "lexical_bridge (lineage-boosted) + structural lineage hop".to_string()
        };
        round_traces.push(RetrievalRoundTrace {
            round,
            hop_scope: scope_label,
            candidates: snapshot_round_candidates(&pool, round, &[]),
            bridging_terms: Vec::new(),
            lineage_anchors: Vec::new(),
        });
    }

    // Ensure Round 0 trace exists even if max_rounds == 0 or no seeds expanded
    if round_traces.is_empty() {
        round_traces.push(RetrievalRoundTrace {
            round: 0,
            hop_scope: "all_fields (title=2, heading=2, heading_lineage=1.5, body=1)".to_string(),
            candidates: snapshot_round_candidates(&pool, 0, &[]),
            bridging_terms: Vec::new(),
            lineage_anchors: Vec::new(),
        });
    }

    // Rank final candidates: protected top-5 cannot be evicted below their JEV rank floor
    let mut ranked: Vec<&PoolEntry> = pool.values().collect();
    ranked.sort_by(|a, b| {
        b.jev_after
            .partial_cmp(&a.jev_after)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.bm25_score
                    .partial_cmp(&a.bm25_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    // Guarantee protected passages are retained if top_k >= protected count
    let mut final_list: Vec<&PoolEntry> = ranked.iter().copied().take(req.top_k).collect();
    let mut final_ids: HashSet<i64> = final_list.iter().map(|e| e.passage.passage_id).collect();
    for entry in &ranked {
        if entry.protected && !final_ids.contains(&entry.passage.passage_id) && !final_list.is_empty()
        {
            if let Some(pos) = final_list.iter().rposition(|e| !e.protected) {
                final_ids.remove(&final_list[pos].passage.passage_id);
                final_list[pos] = entry;
                final_ids.insert(entry.passage.passage_id);
            }
        }
    }

    let final_top_k: Vec<i64> = final_list.iter().map(|e| e.passage.passage_id).collect();
    let results: Vec<ScoredPassage> = final_list
        .into_iter()
        .map(|e| ScoredPassage {
            passage: e.passage.clone(),
            bm25_score: e.bm25_score,
            jev_score: e.jev_after,
            protected: e.protected,
            hop_type: e.hop_type.clone(),
            triggered_by_terms: e.triggered_by_terms.clone(),
            triggered_by_lineage: e.triggered_by_lineage.clone(),
        })
        .collect();

    let trace = if req.include_trace {
        Some(RetrievalTrace {
            query: req.query.clone(),
            query_terms,
            rounds: round_traces,
            final_top_k,
        })
    } else {
        None
    };

    Ok(SearchResponse { results, trace })
}

async fn score_pool_entries(
    query: &str,
    shared_context: &str,
    pool: &mut HashMap<i64, PoolEntry>,
    subset: Option<&HashSet<i64>>,
    decision_model: &dyn DecisionModel,
    is_initial_score: bool,
) -> Result<()> {
    let inputs: Vec<CandidateInput> = pool
        .values()
        .filter(|e| subset.is_none_or(|s| s.contains(&e.passage.passage_id)))
        .map(|e| CandidateInput {
            passage_id: e.passage.passage_id,
            heading: e.passage.heading.clone(),
            heading_lineage: e.passage.heading_lineage.clone(),
            body: e.passage.body.clone(),
        })
        .collect();

    if inputs.is_empty() {
        return Ok(());
    }

    let judgments = decision_model
        .judge_evidence(query, shared_context, &inputs)
        .await?;
    for j in judgments {
        if let Some(entry) = pool.get_mut(&j.passage_id) {
            if is_initial_score {
                entry.jev_before = j.prob_p;
                entry.jev_after = j.prob_p;
            } else {
                entry.jev_after = j.prob_p;
            }
        }
    }
    Ok(())
}

fn build_shared_context(pool: &HashMap<i64, PoolEntry>, top_n: usize) -> String {
    let mut entries: Vec<&PoolEntry> = pool.values().collect();
    entries.sort_by(|a, b| {
        b.jev_after
            .partial_cmp(&a.jev_after)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    entries
        .into_iter()
        .take(top_n)
        .map(|e| {
            let preview: String = e.passage.body.chars().take(400).collect();
            format!(
                "[passage_id={}] lineage={} | heading={}: {}",
                e.passage.passage_id, e.passage.heading_lineage, e.passage.heading, preview
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[allow(clippy::too_many_arguments)]
fn extract_bridging_and_lineage(
    pool: &HashMap<i64, PoolEntry>,
    seed_ids: &[i64],
    query_terms: &[String],
    pinned_terms: &[String],
    banned_set: &HashSet<String>,
    total_passages: usize,
    term_df: &HashMap<String, usize>,
    tokenizer: &Tokenizer,
    max_terms: usize,
) -> (Vec<BridgingTermTrace>, Vec<LineageAnchorTrace>) {
    let q_set: HashSet<&str> = query_terms.iter().map(|s| s.as_str()).collect();
    let mut term_scores: HashMap<String, (f64, f64, Vec<i64>)> = HashMap::new(); // term -> (score, idf, source_pids)
    let mut anchor_map: HashMap<String, Vec<i64>> = HashMap::new();

    for &sid in seed_ids {
        let Some(entry) = pool.get(&sid) else {
            continue;
        };

        // Lineage anchor profiling (parent & grandparent prefixes)
        if let Some(parent) = Tokenizer::parent_lineage_prefix(&entry.passage.heading_lineage) {
            anchor_map.entry(parent).or_default().push(sid);
        }
        if let Some(gp) = Tokenizer::grandparent_lineage_prefix(&entry.passage.heading_lineage) {
            anchor_map.entry(gp).or_default().push(sid);
        }

        // Split body into sentences for query-overlap co-occurrence boost
        let sentences: Vec<&str> = entry
            .passage
            .body
            .split(['.', '!', '?', '\n'])
            .filter(|s| !s.trim().is_empty())
            .collect();

        let mut tf_map: HashMap<String, f64> = HashMap::new();
        for sent in sentences {
            let toks = tokenizer.tokenize(sent);
            let overlaps_query = toks.iter().any(|t| q_set.contains(t.as_str()));
            let weight = if overlaps_query { 2.0 } else { 1.0 };
            for t in toks {
                if q_set.contains(t.as_str()) || banned_set.contains(&t) {
                    continue;
                }
                *tf_map.entry(t).or_insert(0.0) += weight;
            }
        }

        for (term, local_prominence) in tf_map {
            let df = term_df.get(&term).copied().unwrap_or(1);
            let idf = SagStore::compute_idf(total_passages, df);
            let score = local_prominence * idf * (0.5 + entry.jev_after);
            term_scores
                .entry(term)
                .and_modify(|(s, _, pids)| {
                    *s += score;
                    if !pids.contains(&sid) {
                        pids.push(sid);
                    }
                })
                .or_insert((score, idf, vec![sid]));
        }
    }

    // Inject user-pinned terms with top priority
    for pt in pinned_terms {
        let norm = Tokenizer::fold_accents(pt);
        if !norm.is_empty() && !banned_set.contains(&norm) {
            let df = term_df.get(&norm).copied().unwrap_or(1);
            let idf = SagStore::compute_idf(total_passages, df);
            term_scores.insert(norm, (1e9, idf, seed_ids.to_vec()));
        }
    }

    let mut ranked_terms: Vec<(String, f64, f64, Vec<i64>)> = term_scores
        .into_iter()
        .map(|(t, (s, idf, pids))| (t, s, idf, pids))
        .collect();
    ranked_terms.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked_terms.truncate(max_terms);

    let bridging = ranked_terms
        .into_iter()
        .map(|(term, _, idf, source_passage_ids)| BridgingTermTrace {
            term,
            idf,
            source_passage_ids,
        })
        .collect();

    let anchors = anchor_map
        .into_iter()
        .map(|(lineage_prefix, source_passage_ids)| LineageAnchorTrace {
            lineage_prefix,
            source_passage_ids,
        })
        .collect();

    (bridging, anchors)
}

fn snapshot_round_candidates(
    pool: &HashMap<i64, PoolEntry>,
    round: usize,
    seed_ids: &[i64],
) -> Vec<TraceCandidate> {
    let seed_set: HashSet<i64> = seed_ids.iter().copied().collect();
    let mut out: Vec<TraceCandidate> = pool
        .values()
        .filter(|e| e.round_discovered == round)
        .map(|e| TraceCandidate {
            passage_id: e.passage.passage_id,
            heading: e.passage.heading.clone(),
            heading_lineage: e.passage.heading_lineage.clone(),
            hop_type: e.hop_type.clone(),
            triggered_by_terms: e.triggered_by_terms.clone(),
            triggered_by_lineage: e.triggered_by_lineage.clone(),
            bm25_score: e.bm25_score,
            protected: e.protected,
            jev_score_before: e.jev_before,
            jev_score_after: e.jev_after,
            selected_as_seed: seed_set.contains(&e.passage.passage_id) || e.expanded_as_seed,
        })
        .collect();
    out.sort_by(|a, b| {
        b.jev_score_after
            .partial_cmp(&a.jev_score_after)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

fn build_or_match(terms: &[String]) -> String {
    terms
        .iter()
        .filter(|t| !t.trim().is_empty())
        .map(|t| Tokenizer::fts5_escape(t))
        .collect::<Vec<_>>()
        .join(" OR ")
}
