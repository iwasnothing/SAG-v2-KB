use crate::config::SagConfig;
use crate::decision::DecisionModel;
use crate::storage::{BoundaryAuditRow, DocumentRecord, EnrichmentJob, NewPassage, SagStore};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};
use chrono::Utc;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use walkdir::{DirEntry, WalkDir};

static MARKER_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\s*\[B\d+\]\s*").unwrap());
static MD_HEADING_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(#{1,6})\s+(.+?)\s*$").unwrap());
static HR_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^\s*(?:---+|___+|\*\*\*+)\s*$").unwrap());
static SENTENCE_END_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?:[.!?。！？]+)\s+").unwrap());
static HTML_TITLE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title>").unwrap());

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuralBlock {
    pub heading: String,
    pub heading_lineage: String,
    pub body: String,
    /// True for cleanly bounded structural units (Markdown tables, fenced code blocks)
    /// that commit directly as `final` without invoking Phase B.
    pub is_bounded_structural_unit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct IngestDocSummary {
    pub doc_id: String,
    pub source_uri: String,
    pub title: String,
    pub converted_to_md: bool,
    pub skipped_unchanged: bool,
    pub skipped_binary: bool,
    pub final_passages: usize,
    pub provisional_passages: usize,
    pub queued_phase_b_jobs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FolderIngestSummary {
    pub folder: String,
    pub files_scanned: usize,
    pub files_converted_to_md: usize,
    pub files_skipped_binary: usize,
    pub docs_ingested: usize,
    pub docs_skipped_unchanged: usize,
    pub total_final_passages: usize,
    pub total_provisional_passages: usize,
    pub total_phase_b_queued: usize,
    pub errors: Vec<String>,
}

pub fn doc_id_for_uri(source_uri: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(source_uri.as_bytes());
    let hex = format!("{:x}", hasher.finalize());
    format!("doc_{}", &hex[..16])
}

pub fn content_sha256(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

fn should_descend(entry: &DirEntry) -> bool {
    if entry.depth() == 0 {
        return true;
    }
    let name = entry.file_name().to_string_lossy();
    if entry.file_type().is_dir() {
        return !matches!(
            name.as_ref(),
            ".git" | "target" | "node_modules" | ".venv" | "__pycache__" | ".idea" | ".vscode"
        ) && !name.starts_with('.');
    }
    true
}

fn is_ignored_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if name.starts_with('.') {
        return true;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    matches!(
        ext.as_str(),
        "db" | "db-wal"
            | "db-shm"
            | "sqlite"
            | "sqlite3"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "ico"
            | "mp3"
            | "mp4"
            | "wav"
            | "mov"
            | "avi"
            | "zip"
            | "tar"
            | "gz"
            | "7z"
            | "exe"
            | "dll"
            | "so"
            | "dylib"
            | "wasm"
            | "lock"
    )
}

/// Recursively scan all files under the workspace folder, automatically converting any
/// non-`.md`/`.txt` document to Markdown (via `anydoc`, `htmd`, or UTF-8 text wrapping)
/// before running structure-first Phase A ingestion.
pub fn ingest_folder(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    folder: &Path,
) -> Result<FolderIngestSummary> {
    let mut summary = FolderIngestSummary {
        folder: folder.display().to_string(),
        ..Default::default()
    };

    if !folder.exists() {
        anyhow::bail!("Ingestion folder does not exist: {}", folder.display());
    }

    for entry in WalkDir::new(folder)
        .follow_links(true)
        .into_iter()
        .filter_entry(should_descend)
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if is_ignored_file(path) {
            summary.files_skipped_binary += 1;
            continue;
        }

        summary.files_scanned += 1;
        match ingest_file(store, config, tokenizer, path) {
            Ok(doc_sum) => {
                if doc_sum.skipped_binary {
                    summary.files_skipped_binary += 1;
                } else if doc_sum.skipped_unchanged {
                    summary.docs_skipped_unchanged += 1;
                } else {
                    summary.docs_ingested += 1;
                    if doc_sum.converted_to_md {
                        summary.files_converted_to_md += 1;
                    }
                    summary.total_final_passages += doc_sum.final_passages;
                    summary.total_provisional_passages += doc_sum.provisional_passages;
                    summary.total_phase_b_queued += doc_sum.queued_phase_b_jobs;
                }
            }
            Err(e) => {
                summary.errors.push(format!("{}: {}", path.display(), e));
            }
        }
    }

    Ok(summary)
}

/// Automatically convert any non-`.md`/`.txt` file to Markdown before Phase A structural parsing:
/// - `.md` / `.markdown` / `.txt`: read directly as UTF-8
/// - `.html` / `.htm` / `.xhtml`: converted to Markdown via `htmd` (stripping script/style/nav/footer)
/// - Office / PDF / eBook / CSV (`.pdf`, `.docx`, `.doc`, `.odt`, `.rtf`, `.xlsx`, `.xls`, `.ods`,
///   `.csv`, `.pptx`, `.ppt`, `.odp`, `.epub`, or magic-byte detected): converted via `anydoc`
/// - Any other valid UTF-8 text/code/config file: wrapped cleanly as Markdown
/// - Unrecognized binary files: skipped cleanly (`Ok(None)`)
pub fn convert_file_to_markdown(path: &Path) -> Result<Option<(String, String, bool)>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let default_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled")
        .to_string();

    if matches!(ext.as_str(), "md" | "markdown" | "txt") {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read text/md file {}", path.display()))?;
        return Ok(Some((default_title, raw, false)));
    }

    if matches!(ext.as_str(), "html" | "htm" | "xhtml") {
        let raw_html = fs::read_to_string(path)
            .with_context(|| format!("failed to read HTML file {}", path.display()))?;
        let title = HTML_TITLE_RE
            .captures(&raw_html)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or(default_title);
        let converter = htmd::HtmlToMarkdown::builder()
            .skip_tags(vec!["script", "style", "nav", "footer", "noscript"])
            .build();
        let md = converter
            .convert(&raw_html)
            .with_context(|| format!("htmd conversion failed for {}", path.display()))?;
        return Ok(Some((title, md, true)));
    }

    // Try `anydoc` for PDF, DOCX, DOC, ODT, RTF, XLSX, XLS, ODS, CSV, PPTX, PPT, ODP, EPUB
    // (or any file whose magic bytes match a supported document format).
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read file {}", path.display()))?;
    let anydoc_fmt = anydoc::Format::from_bytes(&bytes)
        .or_else(|| anydoc::Format::from_extension(&ext));
    if let Some(fmt) = anydoc_fmt {
        let md = anydoc::to_markdown_bytes(&bytes, Some(fmt))
            .with_context(|| format!("anydoc conversion failed for {}", path.display()))?;
        return Ok(Some((default_title, md, true)));
    }

    // Fallback for other UTF-8 text/code/config files (skip binary files containing NUL bytes)
    if bytes.contains(&0) {
        return Ok(None);
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return Ok(None);
    };
    if text.trim().is_empty() {
        return Ok(None);
    }
    let md = if ext.is_empty() {
        format!("# {}\n\n{}\n", default_title, text)
    } else {
        format!("# {}\n\n```{}\n{}\n```\n", default_title, ext, text.trim_end())
    };
    Ok(Some((default_title, md, true)))
}

/// Ingest a single local file, auto-converting non-`.md`/`.txt` formats into Markdown first.
pub fn ingest_file(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    path: &Path,
) -> Result<IngestDocSummary> {
    let source_uri = path.to_string_lossy().to_string();
    let Some((default_title, markdown, converted_to_md)) = convert_file_to_markdown(path)? else {
        return Ok(IngestDocSummary {
            doc_id: doc_id_for_uri(&source_uri),
            source_uri,
            skipped_binary: true,
            ..Default::default()
        });
    };

    let mut sum = ingest_markdown_fast(
        store,
        config,
        tokenizer,
        &source_uri,
        &default_title,
        &markdown,
    )?;
    sum.converted_to_md = converted_to_md;
    Ok(sum)
}

/// Phase A fast-path entry point for raw Markdown/text documents.
pub fn ingest_markdown_fast(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    source_uri: &str,
    default_title: &str,
    raw_text: &str,
) -> Result<IngestDocSummary> {
    let (title, blocks) = parse_markdown_structure(raw_text, default_title);
    ingest_blocks_phase_a(store, config, tokenizer, source_uri, &title, raw_text, blocks)
}

/// Deterministic Markdown structural splitter capturing leaf `heading`, full `heading_lineage`,
/// fenced code blocks (balanced backticks), Markdown tables (header preserved), and horizontal rules.
pub fn parse_markdown_structure(raw: &str, default_title: &str) -> (String, Vec<StructuralBlock>) {
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut doc_title = default_title.to_string();
    let mut found_h1 = false;
    let mut blocks: Vec<StructuralBlock> = Vec::new();
    let mut current_lines: Vec<String> = Vec::new();

    let flush_prose = |lines: &mut Vec<String>,
                       stack: &[(usize, String)],
                       title: &str,
                       out: &mut Vec<StructuralBlock>| {
        let text = lines.join("\n").trim().to_string();
        lines.clear();
        if text.is_empty() {
            return;
        }
        let (heading, lineage) = current_heading_and_lineage(stack, title);
        out.push(StructuralBlock {
            heading,
            heading_lineage: lineage,
            body: text,
            is_bounded_structural_unit: false,
        });
    };

    let all_lines: Vec<&str> = raw.lines().collect();
    let mut i = 0;
    while i < all_lines.len() {
        let line = all_lines[i];
        let trimmed = line.trim();

        // Fenced code block: keep intact as a bounded structural unit
        if trimmed.starts_with("```") {
            flush_prose(&mut current_lines, &heading_stack, &doc_title, &mut blocks);
            let mut fence_lines = vec![line.to_string()];
            i += 1;
            while i < all_lines.len() {
                fence_lines.push(all_lines[i].to_string());
                if all_lines[i].trim().starts_with("```") {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let (heading, lineage) = current_heading_and_lineage(&heading_stack, &doc_title);
            blocks.push(StructuralBlock {
                heading,
                heading_lineage: lineage,
                body: fence_lines.join("\n"),
                is_bounded_structural_unit: true,
            });
            continue;
        }

        // Markdown heading
        if let Some(caps) = MD_HEADING_RE.captures(line) {
            flush_prose(&mut current_lines, &heading_stack, &doc_title, &mut blocks);
            let level = caps.get(1).map(|m| m.as_str().len()).unwrap_or(1);
            let text = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("").to_string();
            if level == 1 && !found_h1 && !text.is_empty() {
                doc_title = text.clone();
                found_h1 = true;
            }
            while heading_stack.last().is_some_and(|(l, _)| *l >= level) {
                heading_stack.pop();
            }
            heading_stack.push((level, text));
            i += 1;
            continue;
        }

        // Horizontal rule splits sections
        if HR_RE.is_match(line) {
            flush_prose(&mut current_lines, &heading_stack, &doc_title, &mut blocks);
            i += 1;
            continue;
        }

        // Markdown table: header row + delimiter row (`| --- |`) + body rows
        if line.contains('|')
            && i + 1 < all_lines.len()
            && is_markdown_table_delimiter(all_lines[i + 1])
        {
            flush_prose(&mut current_lines, &heading_stack, &doc_title, &mut blocks);
            let mut table_lines = vec![line.to_string(), all_lines[i + 1].to_string()];
            i += 2;
            while i < all_lines.len() && all_lines[i].contains('|') && !all_lines[i].trim().is_empty()
            {
                table_lines.push(all_lines[i].to_string());
                i += 1;
            }
            let (heading, lineage) = current_heading_and_lineage(&heading_stack, &doc_title);
            blocks.push(StructuralBlock {
                heading,
                heading_lineage: lineage,
                body: table_lines.join("\n"),
                is_bounded_structural_unit: true,
            });
            continue;
        }

        current_lines.push(line.to_string());
        i += 1;
    }

    flush_prose(&mut current_lines, &heading_stack, &doc_title, &mut blocks);
    (doc_title, blocks)
}

fn is_markdown_table_delimiter(line: &str) -> bool {
    let t = line.trim();
    t.contains('|') && t.contains("---") && t.chars().all(|c| "|:- \t".contains(c))
}

fn current_heading_and_lineage(stack: &[(usize, String)], doc_title: &str) -> (String, String) {
    if stack.is_empty() {
        return (doc_title.to_string(), doc_title.to_string());
    }
    let leaf = stack.last().map(|(_, h)| h.clone()).unwrap_or_default();
    let mut parts: Vec<String> = stack.iter().map(|(_, h)| h.clone()).collect();
    if !doc_title.is_empty()
        && parts
            .first()
            .is_none_or(|first| first.to_lowercase() != doc_title.to_lowercase())
    {
        parts.insert(0, doc_title.to_string());
    }
    (leaf, parts.join(" > "))
}

/// Structure- & Size-Gated Phase A Routing:
/// 1. Coalesce undersized (< 400 chars) blocks with next sibling under same parent heading_lineage.
/// 2. Structured / sweet-spot (400..=2,500 chars OR bounded structural unit) -> commit directly as `final` (zero model calls).
/// 3. Long, flat unstructured blocks (> 2,500 chars) -> slice via 2,200-char provisional merger + enqueue for Phase B.
fn ingest_blocks_phase_a(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    source_uri: &str,
    title: &str,
    raw_text: &str,
    raw_blocks: Vec<StructuralBlock>,
) -> Result<IngestDocSummary> {
    let doc_id = doc_id_for_uri(source_uri);
    let hash = content_sha256(raw_text);

    // Idempotency check: skip if identical source_uri + content_hash already stored
    if let Some(existing) = store.get_document(&doc_id)? {
        if existing.content_hash == hash {
            return Ok(IngestDocSummary {
                doc_id,
                source_uri: source_uri.to_string(),
                title: existing.title,
                skipped_unchanged: true,
                ..Default::default()
            });
        }
    }

    // Step 1: Coalesce undersized (< phase_a_min_chars) blocks with next sibling under same parent lineage
    // (including small code examples/tables so short snippets stay attached to their explanation).
    let mut coalesced: Vec<StructuralBlock> = Vec::new();
    let mut pending: Option<StructuralBlock> = None;

    for blk in raw_blocks {
        if let Some(mut prev) = pending.take() {
            let prev_parent = Tokenizer::parent_lineage_prefix(&prev.heading_lineage)
                .unwrap_or_else(|| prev.heading_lineage.clone());
            let cur_parent = Tokenizer::parent_lineage_prefix(&blk.heading_lineage)
                .unwrap_or_else(|| blk.heading_lineage.clone());

            let combined_len = prev.body.chars().count() + blk.body.chars().count() + 2;
            if prev_parent == cur_parent && combined_len <= config.phase_a_max_chars {
                prev.body = format!("{}\n\n{}", prev.body, blk.body);
                prev.is_bounded_structural_unit =
                    prev.is_bounded_structural_unit && blk.is_bounded_structural_unit;
                if prev.body.chars().count() < config.phase_a_min_chars {
                    pending = Some(prev);
                } else {
                    coalesced.push(prev);
                }
            } else {
                coalesced.push(prev);
                if blk.body.chars().count() < config.phase_a_min_chars {
                    pending = Some(blk);
                } else {
                    coalesced.push(blk);
                }
            }
        } else if blk.body.chars().count() < config.phase_a_min_chars {
            pending = Some(blk);
        } else {
            coalesced.push(blk);
        }
    }
    if let Some(last) = pending {
        // Merge into last coalesced block if under same doc/parent and within max_cap
        let merged = if let Some(prev) = coalesced.last_mut() {
            let combined_len = prev.body.chars().count() + last.body.chars().count() + 2;
            if combined_len <= config.phase_b_max_chars {
                prev.body = format!("{}\n\n{}", prev.body, last.body);
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            coalesced.push(last);
        }
    }

    // Second pass: merge any remaining stray < 400-char block with an adjacent block if total <= phase_b_max_chars
    let mut normalized: Vec<StructuralBlock> = Vec::new();
    for blk in coalesced {
        if blk.body.chars().count() < config.phase_a_min_chars {
            if let Some(prev) = normalized.last_mut() {
                if prev.body.chars().count() + blk.body.chars().count() + 2 <= config.phase_b_max_chars
                {
                    prev.body = format!("{}\n\n{}", prev.body, blk.body);
                    continue;
                }
            }
        }
        normalized.push(blk);
    }
    let coalesced = normalized;

    // Step 2: Size- & Structure-Gated Routing
    let mut passages: Vec<NewPassage> = Vec::new();
    let mut owned_jobs: Vec<(String, String, String, String)> = Vec::new();
    let mut final_count = 0usize;
    let mut provisional_count = 0usize;

    for (idx, blk) in coalesced.into_iter().enumerate() {
        let block_id = format!("blk_{:04}", idx);
        let char_len = blk.body.chars().count();

        if char_len <= config.phase_a_max_chars {
            // Fast-path: commit directly as `final` with zero decision-model invocation
            passages.push(NewPassage {
                doc_id: doc_id.clone(),
                block_id,
                title: title.to_string(),
                heading: blk.heading,
                heading_lineage: blk.heading_lineage,
                body: blk.body,
                status: "final".to_string(),
            });
            final_count += 1;
        } else if blk.is_bounded_structural_unit {
            // Oversized Markdown table or fenced code block: split deterministically while preserving
            // table header rows or balanced triple-backtick fences (zero decision-model calls).
            let chunks = split_oversized_structural_unit(&blk.body, config.phase_a_max_chars);
            for chunk in chunks {
                passages.push(NewPassage {
                    doc_id: doc_id.clone(),
                    block_id: block_id.clone(),
                    title: title.to_string(),
                    heading: blk.heading.clone(),
                    heading_lineage: blk.heading_lineage.clone(),
                    body: chunk,
                    status: "final".to_string(),
                });
                final_count += 1;
            }
        } else {
            // Long, flat unstructured block (> 2,500 chars): slice provisionally & enqueue Phase B
            let slices = provisional_paragraph_slice(&blk.body, config.provisional_chunk_chars);
            for slice in slices {
                passages.push(NewPassage {
                    doc_id: doc_id.clone(),
                    block_id: block_id.clone(),
                    title: title.to_string(),
                    heading: blk.heading.clone(),
                    heading_lineage: blk.heading_lineage.clone(),
                    body: slice,
                    status: "provisional".to_string(),
                });
                provisional_count += 1;
            }
            owned_jobs.push((block_id, blk.body, blk.heading, blk.heading_lineage));
        }
    }

    let doc = DocumentRecord {
        doc_id: doc_id.clone(),
        source_uri: source_uri.to_string(),
        title: title.to_string(),
        updated_at: Utc::now().timestamp(),
        content_hash: hash,
    };

    let job_refs: Vec<(&str, &str, &str, &str)> = owned_jobs
        .iter()
        .map(|(b, r, h, l)| (b.as_str(), r.as_str(), h.as_str(), l.as_str()))
        .collect();

    store.upsert_document_phase_a(&doc, &passages, &job_refs, tokenizer)?;

    Ok(IngestDocSummary {
        doc_id,
        source_uri: source_uri.to_string(),
        title: title.to_string(),
        converted_to_md: false,
        skipped_unchanged: false,
        skipped_binary: false,
        final_passages: final_count,
        provisional_passages: provisional_count,
        queued_phase_b_jobs: owned_jobs.len(),
    })
}

/// Deterministically split oversized Markdown tables (repeating header + delimiter on each chunk)
/// or oversized fenced code blocks (preserving balanced triple-backtick fences on each chunk).
fn split_oversized_structural_unit(body: &str, max_chars: usize) -> Vec<String> {
    let lines: Vec<&str> = body.lines().collect();
    if lines.len() >= 3 && lines[0].trim_start().starts_with("```") {
        let open_fence = lines[0];
        let close_fence = "```";
        let inner_end = if lines.last().is_some_and(|l| l.trim() == "```") {
            lines.len() - 1
        } else {
            lines.len()
        };
        let mut out = Vec::new();
        let mut cur = format!("{}\n", open_fence);
        let overhead = open_fence.len() + close_fence.len() + 4;
        for line in &lines[1..inner_end] {
            if cur.chars().count() + line.chars().count() + overhead > max_chars
                && cur.lines().count() > 1
            {
                cur.push_str(close_fence);
                out.push(cur);
                cur = format!("{}\n", open_fence);
            }
            cur.push_str(line);
            cur.push('\n');
        }
        cur.push_str(close_fence);
        out.push(cur);
        return out;
    }

    if lines.len() >= 3 && lines[0].contains('|') && is_markdown_table_delimiter(lines[1]) {
        let header = format!("{}\n{}\n", lines[0], lines[1]);
        let mut out = Vec::new();
        let mut cur = header.clone();
        for row in &lines[2..] {
            if cur.chars().count() + row.chars().count() + 2 > max_chars && cur.lines().count() > 2
            {
                out.push(cur.trim_end().to_string());
                cur = header.clone();
            }
            cur.push_str(row);
            cur.push('\n');
        }
        if cur.lines().count() > 2 {
            out.push(cur.trim_end().to_string());
        }
        return out;
    }

    provisional_paragraph_slice(body, max_chars)
}

/// SAG2 2,200-char paragraph merger for immediate provisional searchability.
fn provisional_paragraph_slice(text: &str, target_chars: usize) -> Vec<String> {
    let paragraphs: Vec<&str> = text
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();

    if paragraphs.len() <= 1 {
        return hard_char_slice(text, target_chars);
    }

    let mut out = Vec::new();
    let mut cur = String::new();
    for p in paragraphs {
        if !cur.is_empty() && cur.chars().count() + p.chars().count() + 2 > target_chars {
            out.push(cur.trim().to_string());
            cur.clear();
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(p);
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn hard_char_slice(text: &str, target_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= target_chars {
        return vec![text.to_string()];
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + target_chars).min(chars.len());
        if end < chars.len() {
            // Try to break at whitespace
            if let Some(ws) = (start..end).rev().find(|&i| chars[i].is_whitespace()) {
                if ws > start + target_chars / 2 {
                    end = ws;
                }
            }
        }
        let chunk: String = chars[start..end].iter().collect();
        if !chunk.trim().is_empty() {
            out.push(chunk.trim().to_string());
        }
        start = end;
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
    }
    out
}

/// Phase B: Process one queued long, flat unstructured block using windowed [B#] marker injection,
/// batched DecisionModel scoring, guardrailed splitting, marker sanitization, and atomic hot-swap.
pub async fn process_phase_b_job(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    decision_model: &dyn DecisionModel,
    job: &EnrichmentJob,
) -> Result<usize> {
    // 1. Split raw_text into candidate units (paragraphs, or 3-sentence groups for walls of text)
    let units = extract_marker_units(&job.raw_text);
    if units.len() <= 1 {
        let slices = hard_char_slice(&job.raw_text, (config.phase_b_max_chars * 80) / 100);
        let finals: Vec<NewPassage> = slices
            .into_iter()
            .map(|body| NewPassage {
                doc_id: job.doc_id.clone(),
                block_id: job.block_id.clone(),
                title: job.title.clone(),
                heading: job.heading.clone(),
                heading_lineage: job.heading_lineage.clone(),
                body: strip_markers(&body),
                status: "final".to_string(),
            })
            .collect();
        let count = finals.len();
        store.commit_phase_b_swap(job, &finals, &[], tokenizer)?;
        return Ok(count);
    }

    // Compute char offsets for each marker B1..Bn (between unit i-1 and unit i)
    let mut marker_offsets: Vec<(String, usize)> = Vec::new();
    let mut offset = units[0].chars().count();
    for (idx, u) in units.iter().enumerate().skip(1) {
        marker_offsets.push((format!("B{}", idx), offset));
        offset += 2 + u.chars().count();
    }

    // 2. Windowed slicing (approx 4 chars/token -> 16K-32K tokens, ~10% overlap) with edge-distance tie-breaking
    let window_chars = (config.phase_b_window_tokens * 4).max(8000);
    let overlap_chars = ((window_chars as f64) * config.phase_b_overlap_ratio) as usize;
    let step_chars = window_chars.saturating_sub(overlap_chars).max(4000);

    let mut best_scores: HashMap<String, (f64, usize)> = HashMap::new(); // marker_id -> (prob_p, dist_from_edge)

    let mut win_start_unit = 0;
    while win_start_unit < units.len() {
        let mut win_end_unit = win_start_unit;
        let mut acc_chars = 0usize;
        while win_end_unit < units.len() {
            acc_chars += units[win_end_unit].chars().count() + 2;
            win_end_unit += 1;
            if acc_chars >= window_chars {
                break;
            }
        }

        // Build marked window text
        let mut marked = String::new();
        let mut win_markers: Vec<(String, usize)> = Vec::new();
        for u_idx in win_start_unit..win_end_unit {
            if u_idx > win_start_unit {
                let marker_id = format!("B{}", u_idx);
                let local_pos = marked.chars().count();
                marked.push_str(&format!("\n\n[{}] ", marker_id));
                win_markers.push((marker_id, local_pos));
            }
            marked.push_str(&units[u_idx]);
        }

        let total_win_len = marked.chars().count();
        let ids: Vec<String> = win_markers.iter().map(|(id, _)| id.clone()).collect();
        if !ids.is_empty() {
            let scored = decision_model.score_boundaries(&marked, &ids).await?;
            for (id, local_pos) in win_markers {
                let p = *scored.get(&id).unwrap_or(&0.0);
                let dist_from_edge = local_pos.min(total_win_len.saturating_sub(local_pos));
                best_scores
                    .entry(id)
                    .and_modify(|(cur_p, cur_dist)| {
                        if dist_from_edge > *cur_dist {
                            *cur_p = p;
                            *cur_dist = dist_from_edge;
                        }
                    })
                    .or_insert((p, dist_from_edge));
            }
        }

        if win_end_unit >= units.len() {
            break;
        }
        // Advance start by step_chars
        let mut advanced = 0usize;
        let mut next_start = win_start_unit;
        while next_start < win_end_unit && advanced < step_chars {
            advanced += units[next_start].chars().count() + 2;
            next_start += 1;
        }
        win_start_unit = next_start.max(win_start_unit + 1);
    }

    // 3. Guardrailed splitting
    let probs: Vec<f64> = (1..units.len())
        .map(|i| best_scores.get(&format!("B{}", i)).map(|(p, _)| *p).unwrap_or(0.0))
        .collect();

    // Primary cuts: local probability peaks where p >= threshold
    let mut cut_flags = vec![false; probs.len()];
    let mut cut_reasons = vec![String::new(); probs.len()];
    for i in 0..probs.len() {
        let p = probs[i];
        let left_ok = i == 0 || p >= probs[i - 1];
        let right_ok = i + 1 == probs.len() || p >= probs[i + 1];
        if p >= config.phase_b_peak_threshold && left_ok && right_ok {
            cut_flags[i] = true;
            cut_reasons[i] = format!("peak>={:.2}", config.phase_b_peak_threshold);
        }
    }

    // Max-cap guardrail (3,000 chars): recursively split oversized spans at highest-p internal marker
    enforce_max_cap(&units, &probs, &mut cut_flags, &mut cut_reasons, config.phase_b_max_chars);

    // Min-floor guardrail (400 chars): merge undersized spans across lower-p adjacent boundary
    enforce_min_floor(&units, &probs, &mut cut_flags, &mut cut_reasons, config.phase_b_min_chars);

    // Build final segments + sanitize any [B#] markers + fallback 80% hard cap if a single unit > max_cap
    let mut final_passages = Vec::new();
    let mut seg_start = 0usize;
    for i in 0..=cut_flags.len() {
        let is_cut = i == cut_flags.len() || cut_flags[i];
        if is_cut {
            let raw_seg = units[seg_start..=i].join("\n\n");
            let clean_seg = strip_markers(&raw_seg);
            if clean_seg.chars().count() > config.phase_b_max_chars {
                let hard_cap = (config.phase_b_max_chars * 80) / 100;
                for sub in hard_char_slice(&clean_seg, hard_cap) {
                    final_passages.push(NewPassage {
                        doc_id: job.doc_id.clone(),
                        block_id: job.block_id.clone(),
                        title: job.title.clone(),
                        heading: job.heading.clone(),
                        heading_lineage: job.heading_lineage.clone(),
                        body: strip_markers(&sub),
                        status: "final".to_string(),
                    });
                }
            } else if !clean_seg.trim().is_empty() {
                final_passages.push(NewPassage {
                    doc_id: job.doc_id.clone(),
                    block_id: job.block_id.clone(),
                    title: job.title.clone(),
                    heading: job.heading.clone(),
                    heading_lineage: job.heading_lineage.clone(),
                    body: clean_seg,
                    status: "final".to_string(),
                });
            }
            seg_start = i + 1;
        }
    }

    let audits: Vec<BoundaryAuditRow> = marker_offsets
        .into_iter()
        .enumerate()
        .map(|(i, (marker_id, char_offset))| BoundaryAuditRow {
            audit_id: 0,
            doc_id: job.doc_id.clone(),
            block_id: job.block_id.clone(),
            marker_id,
            char_offset,
            prob_p: probs.get(i).copied().unwrap_or(0.0),
            cut_applied: cut_flags.get(i).copied().unwrap_or(false),
            cut_reason: cut_reasons.get(i).cloned().unwrap_or_default(),
        })
        .collect();

    let count = final_passages.len();
    store.commit_phase_b_swap(job, &final_passages, &audits, tokenizer)?;
    Ok(count)
}

/// Drain all pending Phase B jobs from `enrichment_queue`.
pub async fn drain_phase_b_queue(
    store: &SagStore,
    config: &SagConfig,
    tokenizer: &Tokenizer,
    decision_model: &dyn DecisionModel,
) -> Result<usize> {
    let mut processed = 0usize;
    while let Some(job) = store.claim_next_enrichment_job()? {
        match process_phase_b_job(store, config, tokenizer, decision_model, &job).await {
            Ok(_) => processed += 1,
            Err(e) => {
                let _ = store.mark_enrichment_failed(job.job_id, &e.to_string());
                return Err(e);
            }
        }
    }
    Ok(processed)
}

fn extract_marker_units(raw: &str) -> Vec<String> {
    let paras: Vec<String> = raw
        .split("\n\n")
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();

    if paras.len() >= 3 {
        return paras;
    }

    // Dense wall of text: split every 3 sentences
    let mut sentences: Vec<String> = Vec::new();
    let mut last = 0usize;
    for m in SENTENCE_END_RE.find_iter(raw) {
        let seg = raw[last..m.end()].trim();
        if !seg.is_empty() {
            sentences.push(seg.to_string());
        }
        last = m.end();
    }
    let tail = raw[last..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }

    if sentences.len() <= 3 {
        return paras;
    }

    sentences
        .chunks(3)
        .map(|c| c.join(" "))
        .collect()
}

fn enforce_max_cap(
    units: &[String],
    probs: &[f64],
    cut_flags: &mut [bool],
    cut_reasons: &mut [String],
    max_chars: usize,
) {
    loop {
        let mut changed = false;
        let mut start = 0usize;
        for i in 0..=cut_flags.len() {
            let is_cut = i == cut_flags.len() || cut_flags[i];
            if is_cut {
                let span_len: usize = units[start..=i]
                    .iter()
                    .map(|u| u.chars().count() + 2)
                    .sum();
                if span_len > max_chars && i > start {
                    // Pick highest-p internal marker in start..i
                    if let Some((best_idx, _)) = (start..i)
                        .map(|m| (m, probs[m]))
                        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        cut_flags[best_idx] = true;
                        cut_reasons[best_idx] = format!("max_cap_{}", max_chars);
                        changed = true;
                        break;
                    }
                }
                start = i + 1;
            }
        }
        if !changed {
            break;
        }
    }
}

fn enforce_min_floor(
    units: &[String],
    probs: &[f64],
    cut_flags: &mut [bool],
    cut_reasons: &mut [String],
    min_chars: usize,
) {
    loop {
        let mut changed = false;
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut start = 0usize;
        for i in 0..=cut_flags.len() {
            let is_cut = i == cut_flags.len() || cut_flags[i];
            if is_cut {
                let len: usize = units[start..=i]
                    .iter()
                    .map(|u| u.chars().count())
                    .sum::<usize>()
                    + (i - start) * 2;
                spans.push((start, i, len));
                start = i + 1;
            }
        }
        if spans.len() <= 1 {
            break;
        }
        for (idx, &(s, e, len)) in spans.iter().enumerate() {
            if len < min_chars {
                let left_cut = if idx > 0 { Some(s - 1) } else { None };
                let right_cut = if idx + 1 < spans.len() { Some(e) } else { None };
                let merge_cut = match (left_cut, right_cut) {
                    (Some(l), Some(r)) => {
                        if probs[l] <= probs[r] {
                            Some(l)
                        } else {
                            Some(r)
                        }
                    }
                    (Some(l), None) => Some(l),
                    (None, Some(r)) => Some(r),
                    (None, None) => None,
                };
                if let Some(mc) = merge_cut {
                    cut_flags[mc] = false;
                    cut_reasons[mc] = format!("merged_min_{}", min_chars);
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

pub fn strip_markers(text: &str) -> String {
    MARKER_RE.replace_all(text, " ").trim().to_string()
}
