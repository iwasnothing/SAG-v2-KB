use crate::retrieval::RetrievalTrace;
use crate::storage::{BoundaryAuditRow, PassageRecord, SagStore};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusTreePassage {
    pub passage_id: i64,
    pub block_id: String,
    pub heading: String,
    pub heading_lineage: String,
    pub status: String,
    pub char_len: usize,
    pub guardrail_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusTreeDocument {
    pub doc_id: String,
    pub title: String,
    pub source_uri: String,
    pub total_chars: usize,
    pub passages: Vec<CorpusTreePassage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AliasGraphNode {
    pub id: String,
    pub label: String,
    pub char_len: usize,
    pub passage_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AliasGraphEdge {
    pub source: String,
    pub target: String,
    pub shared_terms: Vec<String>,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AliasGraph {
    pub nodes: Vec<AliasGraphNode>,
    pub edges: Vec<AliasGraphEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageContextResponse {
    pub passage: PassageRecord,
    pub source_uri: String,
    pub prev_neighbor: Option<PassageRecord>,
    pub next_neighbor: Option<PassageRecord>,
    pub boundary_audits: Vec<BoundaryAuditRow>,
    pub lexical_aliases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenTestCase {
    pub name: String,
    pub query: String,
    pub expected_passage_ids: Vec<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenDiagnosticItem {
    pub passage_id: i64,
    pub badge: String,
    pub diagnosis: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenDiffReport {
    pub case_name: String,
    pub query: String,
    pub hits: usize,
    pub distractors: usize,
    pub misses: usize,
    pub items: Vec<GoldenDiagnosticItem>,
}

/// Build the hierarchical corpus tree grouped by `documents.title` and `passages.heading_lineage`.
pub fn build_corpus_tree(store: &SagStore) -> Result<Vec<CorpusTreeDocument>> {
    let docs = store.list_documents()?;
    let mut out = Vec::with_capacity(docs.len());
    for d in docs {
        let passages = store.list_passages(Some(&d.doc_id))?;
        let p_cnt = passages.len();
        let total_chars: usize = passages.iter().map(|p| p.char_len).sum();
        let items = passages
            .into_iter()
            .map(|p| {
                let guardrail_ok =
                    p_cnt == 1 || (p.char_len >= 400 && p.char_len <= 3000);
                CorpusTreePassage {
                    passage_id: p.passage_id,
                    block_id: p.block_id,
                    heading: p.heading,
                    heading_lineage: p.heading_lineage,
                    status: p.status,
                    char_len: p.char_len,
                    guardrail_ok,
                }
            })
            .collect();
        out.push(CorpusTreeDocument {
            doc_id: d.doc_id,
            title: d.title,
            source_uri: d.source_uri,
            total_chars,
            passages: items,
        });
    }
    Ok(out)
}

/// Project the implicit `passages_fts` hypergraph into a document-level Lexical Alias Network
/// without embeddings, filtered by `min_idf`, `min_shared`, and optional `ego_doc_id`.
pub fn build_alias_graph(
    store: &SagStore,
    tokenizer: &Tokenizer,
    min_idf: f64,
    min_shared: usize,
    ego_doc_id: Option<&str>,
) -> Result<AliasGraph> {
    let docs = store.list_documents()?;
    let (total_passages, term_df) = store.get_corpus_stats()?;

    let mut doc_terms: HashMap<String, HashSet<String>> = HashMap::new();
    let mut nodes = Vec::new();

    for d in &docs {
        let passages = store.list_passages(Some(&d.doc_id))?;
        let total_chars: usize = passages.iter().map(|p| p.char_len).sum();
        let mut high_idf_set = HashSet::new();
        for p in &passages {
            for t in tokenizer.tokenize(&p.body) {
                let df = term_df.get(&t).copied().unwrap_or(1);
                let idf = SagStore::compute_idf(total_passages, df);
                if idf >= min_idf {
                    high_idf_set.insert(t);
                }
            }
            for alias in tokenizer.extract_lexical_aliases(&p.body) {
                high_idf_set.insert(alias.to_lowercase());
            }
        }
        doc_terms.insert(d.doc_id.clone(), high_idf_set);
        nodes.push(AliasGraphNode {
            id: d.doc_id.clone(),
            label: d.title.clone(),
            char_len: total_chars,
            passage_count: passages.len(),
        });
    }

    let mut edges = Vec::new();
    for i in 0..docs.len() {
        for j in (i + 1)..docs.len() {
            let a = &docs[i].doc_id;
            let b = &docs[j].doc_id;
            if let (Some(ta), Some(tb)) = (doc_terms.get(a), doc_terms.get(b)) {
                let mut shared: Vec<String> = ta.intersection(tb).cloned().collect();
                shared.sort();
                if shared.len() >= min_shared {
                    edges.push(AliasGraphEdge {
                        source: a.clone(),
                        target: b.clone(),
                        weight: shared.len() as f64,
                        shared_terms: shared.into_iter().take(8).collect(),
                    });
                }
            }
        }
    }

    if let Some(ego) = ego_doc_id {
        let mut keep_nodes: HashSet<String> = HashSet::new();
        keep_nodes.insert(ego.to_string());
        for e in &edges {
            if e.source == ego {
                keep_nodes.insert(e.target.clone());
            } else if e.target == ego {
                keep_nodes.insert(e.source.clone());
            }
        }
        nodes.retain(|n| keep_nodes.contains(&n.id));
        edges.retain(|e| keep_nodes.contains(&e.source) && keep_nodes.contains(&e.target));
    }

    Ok(AliasGraph { nodes, edges })
}

/// Load passage details, `passage_id - 1` / `+ 1` same-document neighbors, `source_uri`,
/// lexical aliases, and `phase_b_boundary_audit` profile.
pub fn get_passage_context(
    store: &SagStore,
    tokenizer: &Tokenizer,
    passage_id: i64,
) -> Result<Option<PassageContextResponse>> {
    let Some(passage) = store.get_passage(passage_id)? else {
        return Ok(None);
    };
    let doc = store.get_document(&passage.doc_id)?;
    let source_uri = doc.map(|d| d.source_uri).unwrap_or_default();

    let prev_neighbor = store
        .get_passage(passage_id - 1)?
        .filter(|p| p.doc_id == passage.doc_id);
    let next_neighbor = store
        .get_passage(passage_id + 1)?
        .filter(|p| p.doc_id == passage.doc_id);

    let boundary_audits = store.get_boundary_audits(&passage.doc_id, &passage.block_id)?;
    let lexical_aliases = tokenizer.extract_lexical_aliases(&passage.body);

    Ok(Some(PassageContextResponse {
        passage,
        source_uri,
        prev_neighbor,
        next_neighbor,
        boundary_audits,
        lexical_aliases,
    }))
}

/// Automated Golden-Set Diff Classifier matching Blueprint Part III §4.2.
pub fn evaluate_golden_case(trace: &RetrievalTrace, golden: &GoldenTestCase) -> GoldenDiffReport {
    let expected_set: HashSet<i64> = golden.expected_passage_ids.iter().copied().collect();
    let final_set: HashSet<i64> = trace.final_top_k.iter().copied().collect();
    let all_candidates: HashSet<i64> = trace
        .rounds
        .iter()
        .flat_map(|r| r.candidates.iter().map(|c| c.passage_id))
        .collect();
    let r0_candidates: HashSet<i64> = trace
        .rounds
        .first()
        .map(|r| r.candidates.iter().map(|c| c.passage_id).collect())
        .unwrap_or_default();

    let mut items = Vec::new();
    let mut hits = 0usize;
    let mut distractors = 0usize;
    let mut misses = 0usize;

    for &pid in &trace.final_top_k {
        if expected_set.contains(&pid) {
            hits += 1;
            items.push(GoldenDiagnosticItem {
                passage_id: pid,
                badge: "HIT".to_string(),
                diagnosis: "Ground-truth passage reached Final Top-K.".to_string(),
            });
        } else {
            distractors += 1;
            items.push(GoldenDiagnosticItem {
                passage_id: pid,
                badge: "DISTRACTOR".to_string(),
                diagnosis: "Non-ground-truth passage ranked in Top-K.".to_string(),
            });
        }
    }

    for &exp_id in &golden.expected_passage_ids {
        if final_set.contains(&exp_id) {
            continue;
        }
        misses += 1;
        if all_candidates.contains(&exp_id) {
            items.push(GoldenDiagnosticItem {
                passage_id: exp_id,
                badge: "MISS: Rescore Eviction".to_string(),
                diagnosis: "Expected passage was retrieved as a candidate, but JEV scored it too low during shared-context rescoring.".to_string(),
            });
        } else if all_candidates.contains(&(exp_id - 1)) || all_candidates.contains(&(exp_id + 1)) {
            items.push(GoldenDiagnosticItem {
                passage_id: exp_id,
                badge: "MISS: Severed Fact".to_string(),
                diagnosis: "Adjacent passage was retrieved; expected claim may span a boundary cut (inspect Phase B Boundary Strip).".to_string(),
            });
        } else if !r0_candidates.is_empty() && trace.rounds.len() > 1 {
            items.push(GoldenDiagnosticItem {
                passage_id: exp_id,
                badge: "MISS: Hop / Bridging".to_string(),
                diagnosis: "First-hop seeds were found, but neither a bridging term nor heading_lineage hop reached this passage.".to_string(),
            });
        } else {
            items.push(GoldenDiagnosticItem {
                passage_id: exp_id,
                badge: "MISS: Round 0 Recall".to_string(),
                diagnosis: "Expected passage never appeared in initial 100 BM25 candidates (tokenization/alias gap).".to_string(),
            });
        }
    }

    GoldenDiffReport {
        case_name: golden.name.clone(),
        query: golden.query.clone(),
        hits,
        distractors,
        misses,
        items,
    }
}
