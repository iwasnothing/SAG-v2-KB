use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRecord {
    pub doc_id: String,
    pub source_uri: String,
    pub title: String,
    pub updated_at: i64,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageRecord {
    pub passage_id: i64,
    pub doc_id: String,
    pub block_id: String,
    pub title: String,
    pub heading: String,
    pub heading_lineage: String,
    pub body: String,
    pub status: String,
    pub char_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewPassage {
    pub doc_id: String,
    pub block_id: String,
    pub title: String,
    pub heading: String,
    pub heading_lineage: String,
    pub body: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrichmentJob {
    pub job_id: i64,
    pub doc_id: String,
    pub block_id: String,
    pub title: String,
    pub raw_text: String,
    pub heading: String,
    pub heading_lineage: String,
    pub state: String,
    pub error_msg: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryAuditRow {
    pub audit_id: i64,
    pub doc_id: String,
    pub block_id: String,
    pub marker_id: String,
    pub char_offset: usize,
    pub prob_p: f64,
    pub cut_applied: bool,
    pub cut_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct QueueHealth {
    pub pending: usize,
    pub processing: usize,
    pub done: usize,
    pub failed: usize,
    pub wal_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtsHit {
    pub passage: PassageRecord,
    pub bm25_score: f64,
}

#[derive(Clone)]
pub struct SagStore {
    db_path: PathBuf,
    write_conn: Arc<Mutex<Connection>>,
}

impl SagStore {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open SQLite DB at {}", db_path.display()))?;
        Self::configure_conn(&conn)?;
        Self::init_schema(&conn)?;
        Ok(Self {
            db_path,
            write_conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn configure_conn(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        Ok(())
    }

    /// Open a concurrent read-only WAL connection for non-blocking UI / API / audit reads.
    pub fn open_read_conn(&self) -> Result<Connection> {
        let conn = Connection::open_with_flags(
            &self.db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch("PRAGMA busy_timeout = 5000;")?;
        Ok(conn)
    }

    fn init_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS documents (
                doc_id       TEXT PRIMARY KEY,
                source_uri   TEXT NOT NULL,
                title        TEXT NOT NULL DEFAULT '',
                updated_at   INTEGER NOT NULL,
                content_hash TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS passages (
                passage_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                block_id        TEXT NOT NULL,
                title           TEXT NOT NULL DEFAULT '',
                heading         TEXT NOT NULL DEFAULT '',
                heading_lineage TEXT NOT NULL DEFAULT '',
                body            TEXT NOT NULL,
                status          TEXT NOT NULL CHECK (status IN ('provisional', 'final')),
                char_len        INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_passages_doc_lineage
                ON passages(doc_id, heading_lineage);
            CREATE INDEX IF NOT EXISTS idx_passages_doc_block
                ON passages(doc_id, block_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
                title,
                heading,
                heading_lineage,
                body,
                content='passages',
                content_rowid='passage_id'
            );

            CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
                INSERT INTO passages_fts(rowid, title, heading, heading_lineage, body)
                VALUES (new.passage_id, new.title, new.heading, new.heading_lineage, new.body);
            END;

            CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
                INSERT INTO passages_fts(passages_fts, rowid, title, heading, heading_lineage, body)
                VALUES ('delete', old.passage_id, old.title, old.heading, old.heading_lineage, old.body);
            END;

            CREATE TRIGGER IF NOT EXISTS passages_au AFTER UPDATE ON passages BEGIN
                INSERT INTO passages_fts(passages_fts, rowid, title, heading, heading_lineage, body)
                VALUES ('delete', old.passage_id, old.title, old.heading, old.heading_lineage, old.body);
                INSERT INTO passages_fts(rowid, title, heading, heading_lineage, body)
                VALUES (new.passage_id, new.title, new.heading, new.heading_lineage, new.body);
            END;

            CREATE TABLE IF NOT EXISTS enrichment_queue (
                job_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id          TEXT NOT NULL,
                block_id        TEXT NOT NULL,
                title           TEXT NOT NULL DEFAULT '',
                raw_text        TEXT NOT NULL,
                heading         TEXT NOT NULL DEFAULT '',
                heading_lineage TEXT NOT NULL DEFAULT '',
                state           TEXT NOT NULL DEFAULT 'pending',
                error_msg       TEXT
            );

            CREATE TABLE IF NOT EXISTS term_df (
                term TEXT PRIMARY KEY,
                df   INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS corpus_stats (
                key TEXT PRIMARY KEY,
                val REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS phase_b_boundary_audit (
                audit_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id      TEXT NOT NULL,
                block_id    TEXT NOT NULL,
                marker_id   TEXT NOT NULL,
                char_offset INTEGER NOT NULL,
                prob_p      REAL NOT NULL,
                cut_applied INTEGER NOT NULL CHECK (cut_applied IN (0, 1)),
                cut_reason  TEXT NOT NULL DEFAULT ''
            );",
        )?;
        Ok(())
    }

    pub fn get_document(&self, doc_id: &str) -> Result<Option<DocumentRecord>> {
        let conn = self.open_read_conn()?;
        let row = conn
            .query_row(
                "SELECT doc_id, source_uri, title, updated_at, content_hash
                 FROM documents WHERE doc_id = ?1",
                params![doc_id],
                |r| {
                    Ok(DocumentRecord {
                        doc_id: r.get(0)?,
                        source_uri: r.get(1)?,
                        title: r.get(2)?,
                        updated_at: r.get(3)?,
                        content_hash: r.get(4)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_documents(&self) -> Result<Vec<DocumentRecord>> {
        let conn = self.open_read_conn()?;
        let mut stmt = conn.prepare(
            "SELECT doc_id, source_uri, title, updated_at, content_hash
             FROM documents ORDER BY title ASC, doc_id ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(DocumentRecord {
                    doc_id: r.get(0)?,
                    source_uri: r.get(1)?,
                    title: r.get(2)?,
                    updated_at: r.get(3)?,
                    content_hash: r.get(4)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Replace a document and all of its Phase A passages + enrichment queue entries atomically.
    pub fn upsert_document_phase_a(
        &self,
        doc: &DocumentRecord,
        passages: &[NewPassage],
        queue_jobs: &[(&str, &str, &str, &str)], // (block_id, raw_text, heading, heading_lineage)
        tokenizer: &Tokenizer,
    ) -> Result<Vec<i64>> {
        let mut conn = self.write_conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        // Delete existing passages/jobs/audits for idempotent re-ingest.
        tx.execute("DELETE FROM passages WHERE doc_id = ?1", params![doc.doc_id])?;
        tx.execute(
            "DELETE FROM enrichment_queue WHERE doc_id = ?1",
            params![doc.doc_id],
        )?;
        tx.execute(
            "DELETE FROM phase_b_boundary_audit WHERE doc_id = ?1",
            params![doc.doc_id],
        )?;

        tx.execute(
            "INSERT INTO documents(doc_id, source_uri, title, updated_at, content_hash)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(doc_id) DO UPDATE SET
                source_uri = excluded.source_uri,
                title = excluded.title,
                updated_at = excluded.updated_at,
                content_hash = excluded.content_hash",
            params![
                doc.doc_id,
                doc.source_uri,
                doc.title,
                doc.updated_at,
                doc.content_hash
            ],
        )?;

        let mut inserted_ids = Vec::with_capacity(passages.len());
        for p in passages {
            let char_len = p.body.chars().count() as i64;
            tx.execute(
                "INSERT INTO passages(doc_id, block_id, title, heading, heading_lineage, body, status, char_len)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    p.doc_id,
                    p.block_id,
                    p.title,
                    p.heading,
                    p.heading_lineage,
                    p.body,
                    p.status,
                    char_len
                ],
            )?;
            inserted_ids.push(tx.last_insert_rowid());
        }

        for (block_id, raw_text, heading, heading_lineage) in queue_jobs {
            tx.execute(
                "INSERT INTO enrichment_queue(doc_id, block_id, title, raw_text, heading, heading_lineage, state)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'pending')",
                params![doc.doc_id, block_id, doc.title, raw_text, heading, heading_lineage],
            )?;
        }

        Self::rebuild_stats_tx(&tx, tokenizer)?;
        tx.commit()?;
        Ok(inserted_ids)
    }

    /// Claim the next pending Phase B enrichment job.
    pub fn claim_next_enrichment_job(&self) -> Result<Option<EnrichmentJob>> {
        let mut conn = self.write_conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let job = tx
            .query_row(
                "SELECT job_id, doc_id, block_id, title, raw_text, heading, heading_lineage, state, error_msg
                 FROM enrichment_queue
                 WHERE state = 'pending'
                 ORDER BY job_id ASC
                 LIMIT 1",
                [],
                |r| {
                    Ok(EnrichmentJob {
                        job_id: r.get(0)?,
                        doc_id: r.get(1)?,
                        block_id: r.get(2)?,
                        title: r.get(3)?,
                        raw_text: r.get(4)?,
                        heading: r.get(5)?,
                        heading_lineage: r.get(6)?,
                        state: r.get(7)?,
                        error_msg: r.get(8)?,
                    })
                },
            )
            .optional()?;

        if let Some(mut j) = job {
            tx.execute(
                "UPDATE enrichment_queue SET state = 'processing' WHERE job_id = ?1",
                params![j.job_id],
            )?;
            j.state = "processing".to_string();
            tx.commit()?;
            Ok(Some(j))
        } else {
            tx.commit()?;
            Ok(None)
        }
    }

    pub fn mark_enrichment_failed(&self, job_id: i64, error_msg: &str) -> Result<()> {
        let conn = self.write_conn.lock().unwrap();
        conn.execute(
            "UPDATE enrichment_queue SET state = 'failed', error_msg = ?2 WHERE job_id = ?1",
            params![job_id, error_msg],
        )?;
        Ok(())
    }

    /// Atomic Phase B hot-swap inside a single BEGIN IMMEDIATE transaction:
    /// deletes provisional passages for (doc_id, block_id), inserts final logical segments
    /// inheriting heading_lineage, records boundary audit rows, marks job 'done', updates stats.
    pub fn commit_phase_b_swap(
        &self,
        job: &EnrichmentJob,
        final_passages: &[NewPassage],
        audits: &[BoundaryAuditRow],
        tokenizer: &Tokenizer,
    ) -> Result<Vec<i64>> {
        let mut conn = self.write_conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        tx.execute(
            "DELETE FROM passages WHERE doc_id = ?1 AND block_id = ?2 AND status = 'provisional'",
            params![job.doc_id, job.block_id],
        )?;

        tx.execute(
            "DELETE FROM phase_b_boundary_audit WHERE doc_id = ?1 AND block_id = ?2",
            params![job.doc_id, job.block_id],
        )?;

        let mut inserted_ids = Vec::with_capacity(final_passages.len());
        for p in final_passages {
            let char_len = p.body.chars().count() as i64;
            tx.execute(
                "INSERT INTO passages(doc_id, block_id, title, heading, heading_lineage, body, status, char_len)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'final', ?7)",
                params![
                    p.doc_id,
                    p.block_id,
                    p.title,
                    p.heading,
                    p.heading_lineage,
                    p.body,
                    char_len
                ],
            )?;
            inserted_ids.push(tx.last_insert_rowid());
        }

        for a in audits {
            tx.execute(
                "INSERT INTO phase_b_boundary_audit(doc_id, block_id, marker_id, char_offset, prob_p, cut_applied, cut_reason)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    a.doc_id,
                    a.block_id,
                    a.marker_id,
                    a.char_offset as i64,
                    a.prob_p,
                    if a.cut_applied { 1 } else { 0 },
                    a.cut_reason
                ],
            )?;
        }

        tx.execute(
            "UPDATE enrichment_queue SET state = 'done', error_msg = NULL WHERE job_id = ?1",
            params![job.job_id],
        )?;

        Self::rebuild_stats_tx(&tx, tokenizer)?;
        tx.commit()?;
        Ok(inserted_ids)
    }

    fn rebuild_stats_tx(tx: &rusqlite::Transaction<'_>, tokenizer: &Tokenizer) -> Result<()> {
        let mut df_map: HashMap<String, i64> = HashMap::new();
        let mut total_passages: i64 = 0;
        let mut total_chars: i64 = 0;
        {
            let mut stmt = tx.prepare("SELECT heading, heading_lineage, body, char_len FROM passages")?;
            let mut rows = stmt.query([])?;
            while let Some(r) = rows.next()? {
                total_passages += 1;
                let heading: String = r.get(0)?;
                let lineage: String = r.get(1)?;
                let body: String = r.get(2)?;
                let char_len: i64 = r.get(3)?;
                total_chars += char_len;
                let mut seen = HashSet::new();
                for t in tokenizer.tokenize(&format!("{} {} {}", heading, lineage, body)) {
                    if seen.insert(t.clone()) {
                        *df_map.entry(t).or_insert(0) += 1;
                    }
                }
            }
        }

        tx.execute("DELETE FROM term_df", [])?;
        {
            let mut ins = tx.prepare("INSERT INTO term_df(term, df) VALUES (?1, ?2)")?;
            for (term, df) in df_map {
                ins.execute(params![term, df])?;
            }
        }

        let avg_len = if total_passages > 0 {
            total_chars as f64 / total_passages as f64
        } else {
            0.0
        };
        tx.execute(
            "INSERT INTO corpus_stats(key, val) VALUES ('total_passages', ?1)
             ON CONFLICT(key) DO UPDATE SET val = excluded.val",
            params![total_passages as f64],
        )?;
        tx.execute(
            "INSERT INTO corpus_stats(key, val) VALUES ('avg_char_len', ?1)
             ON CONFLICT(key) DO UPDATE SET val = excluded.val",
            params![avg_len],
        )?;
        Ok(())
    }

    pub fn get_corpus_stats(&self) -> Result<(usize, HashMap<String, usize>)> {
        let conn = self.open_read_conn()?;
        let total: f64 = conn
            .query_row(
                "SELECT val FROM corpus_stats WHERE key = 'total_passages'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0.0);
        let mut stmt = conn.prepare("SELECT term, df FROM term_df")?;
        let mut df_map = HashMap::new();
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let term: String = r.get(0)?;
            let df: i64 = r.get(1)?;
            df_map.insert(term, df as usize);
        }
        Ok((total as usize, df_map))
    }

    pub fn compute_idf(total_passages: usize, df: usize) -> f64 {
        let n = (total_passages as f64).max(1.0);
        let d = (df as f64).max(0.0);
        ((n - d + 0.5) / (d + 0.5) + 1.0).ln().max(0.0)
    }

    /// Execute an FTS5 BM25 query with explicit column weights:
    /// (title_w, heading_w, heading_lineage_w, body_w).
    pub fn search_fts_bm25(
        &self,
        match_expr: &str,
        weights: (f64, f64, f64, f64),
        limit: usize,
    ) -> Result<Vec<FtsHit>> {
        if match_expr.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.open_read_conn()?;
        let sql = "SELECT p.passage_id, p.doc_id, p.block_id, p.title, p.heading, p.heading_lineage,
                          p.body, p.status, p.char_len,
                          -bm25(passages_fts, ?2, ?3, ?4, ?5) AS score
                   FROM passages_fts
                   JOIN passages p ON p.passage_id = passages_fts.rowid
                   WHERE passages_fts MATCH ?1
                   ORDER BY score DESC
                   LIMIT ?6";
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map(
                params![
                    match_expr,
                    weights.0,
                    weights.1,
                    weights.2,
                    weights.3,
                    limit as i64
                ],
                |r| {
                    Ok(FtsHit {
                        passage: PassageRecord {
                            passage_id: r.get(0)?,
                            doc_id: r.get(1)?,
                            block_id: r.get(2)?,
                            title: r.get(3)?,
                            heading: r.get(4)?,
                            heading_lineage: r.get(5)?,
                            body: r.get(6)?,
                            status: r.get(7)?,
                            char_len: r.get::<_, i64>(8)? as usize,
                        },
                        bm25_score: r.get::<_, f64>(9)?.max(0.0),
                    })
                },
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Fetch unvisited structural lineage neighbors (sibling, parent, child) within the same doc
    /// using the composite index `idx_passages_doc_lineage`.
    pub fn fetch_lineage_neighbors(
        &self,
        doc_id: &str,
        parent_prefix: &str,
        current_lineage: &str,
        exclude_ids: &HashSet<i64>,
        limit: usize,
    ) -> Result<Vec<(PassageRecord, String)>> {
        if parent_prefix.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.open_read_conn()?;
        let like_pattern = format!("{}%", parent_prefix);
        let mut stmt = conn.prepare(
            "SELECT passage_id, doc_id, block_id, title, heading, heading_lineage, body, status, char_len
             FROM passages
             WHERE doc_id = ?1
               AND (heading_lineage = ?2 OR heading_lineage LIKE ?3)
             ORDER BY passage_id ASC",
        )?;
        let mut out = Vec::new();
        let rows = stmt.query_map(params![doc_id, parent_prefix, like_pattern], |r| {
            Ok(PassageRecord {
                passage_id: r.get(0)?,
                doc_id: r.get(1)?,
                block_id: r.get(2)?,
                title: r.get(3)?,
                heading: r.get(4)?,
                heading_lineage: r.get(5)?,
                body: r.get(6)?,
                status: r.get(7)?,
                char_len: r.get::<_, i64>(8)? as usize,
            })
        })?;
        for r in rows {
            let p = r?;
            if exclude_ids.contains(&p.passage_id) {
                continue;
            }
            let hop_kind = if p.heading_lineage == parent_prefix {
                "lineage_parent".to_string()
            } else if !current_lineage.is_empty()
                && p.heading_lineage.starts_with(current_lineage)
                && p.heading_lineage.len() > current_lineage.len()
            {
                "lineage_child".to_string()
            } else {
                "lineage_sibling".to_string()
            };
            out.push((p, hop_kind));
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    pub fn get_passage(&self, passage_id: i64) -> Result<Option<PassageRecord>> {
        let conn = self.open_read_conn()?;
        let row = conn
            .query_row(
                "SELECT passage_id, doc_id, block_id, title, heading, heading_lineage, body, status, char_len
                 FROM passages WHERE passage_id = ?1",
                params![passage_id],
                |r| {
                    Ok(PassageRecord {
                        passage_id: r.get(0)?,
                        doc_id: r.get(1)?,
                        block_id: r.get(2)?,
                        title: r.get(3)?,
                        heading: r.get(4)?,
                        heading_lineage: r.get(5)?,
                        body: r.get(6)?,
                        status: r.get(7)?,
                        char_len: r.get::<_, i64>(8)? as usize,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_passages(&self, doc_id: Option<&str>) -> Result<Vec<PassageRecord>> {
        let conn = self.open_read_conn()?;
        let mut out = Vec::new();
        if let Some(did) = doc_id {
            let mut stmt = conn.prepare(
                "SELECT passage_id, doc_id, block_id, title, heading, heading_lineage, body, status, char_len
                 FROM passages WHERE doc_id = ?1 ORDER BY passage_id ASC",
            )?;
            let rows = stmt.query_map(params![did], Self::map_passage)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT passage_id, doc_id, block_id, title, heading, heading_lineage, body, status, char_len
                 FROM passages ORDER BY doc_id ASC, passage_id ASC",
            )?;
            let rows = stmt.query_map([], Self::map_passage)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    fn map_passage(r: &rusqlite::Row<'_>) -> rusqlite::Result<PassageRecord> {
        Ok(PassageRecord {
            passage_id: r.get(0)?,
            doc_id: r.get(1)?,
            block_id: r.get(2)?,
            title: r.get(3)?,
            heading: r.get(4)?,
            heading_lineage: r.get(5)?,
            body: r.get(6)?,
            status: r.get(7)?,
            char_len: r.get::<_, i64>(8)? as usize,
        })
    }

    pub fn get_boundary_audits(&self, doc_id: &str, block_id: &str) -> Result<Vec<BoundaryAuditRow>> {
        let conn = self.open_read_conn()?;
        let mut stmt = conn.prepare(
            "SELECT audit_id, doc_id, block_id, marker_id, char_offset, prob_p, cut_applied, cut_reason
             FROM phase_b_boundary_audit
             WHERE doc_id = ?1 AND block_id = ?2
             ORDER BY char_offset ASC",
        )?;
        let rows = stmt
            .query_map(params![doc_id, block_id], |r| {
                Ok(BoundaryAuditRow {
                    audit_id: r.get(0)?,
                    doc_id: r.get(1)?,
                    block_id: r.get(2)?,
                    marker_id: r.get(3)?,
                    char_offset: r.get::<_, i64>(4)? as usize,
                    prob_p: r.get(5)?,
                    cut_applied: r.get::<_, i64>(6)? != 0,
                    cut_reason: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn get_queue_health(&self) -> Result<QueueHealth> {
        let conn = self.open_read_conn()?;
        let mut h = QueueHealth {
            wal_ok: true,
            ..Default::default()
        };
        let mut stmt = conn.prepare("SELECT state, COUNT(*) FROM enrichment_queue GROUP BY state")?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let state: String = r.get(0)?;
            let count: i64 = r.get(1)?;
            match state.as_str() {
                "pending" => h.pending = count as usize,
                "processing" => h.processing = count as usize,
                "done" => h.done = count as usize,
                "failed" => h.failed = count as usize,
                _ => {}
            }
        }
        Ok(h)
    }
}

/// Companion telemetry database (`eval_telemetry.db`) for 2-Tier Quality Gate history.
#[derive(Clone)]
pub struct EvalTelemetryStore {
    conn: Arc<Mutex<Connection>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRunRecord {
    pub run_id: String,
    pub pipeline_ver: String,
    pub tier: String,
    pub judge_model: Option<String>,
    pub started_at: i64,
    pub passed: bool,
    pub summary_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalDocResultRecord {
    pub run_id: String,
    pub doc_id: String,
    pub coverage_ratio: Option<f64>,
    pub guardrail_pct: Option<f64>,
    pub severed_rate: Option<f64>,
    pub intact_claim_pct: Option<f64>,
    pub noise_pct: Option<f64>,
    pub raw_report_json: String,
}

impl EvalTelemetryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             CREATE TABLE IF NOT EXISTS eval_runs (
                 run_id       TEXT PRIMARY KEY,
                 pipeline_ver TEXT NOT NULL,
                 tier         TEXT NOT NULL CHECK (tier IN ('tier1', 'tier2')),
                 judge_model  TEXT,
                 started_at   INTEGER NOT NULL,
                 passed       INTEGER NOT NULL CHECK (passed IN (0, 1)),
                 summary_json TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS eval_doc_results (
                 run_id           TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
                 doc_id           TEXT NOT NULL,
                 coverage_ratio   REAL,
                 guardrail_pct    REAL,
                 severed_rate     REAL,
                 intact_claim_pct REAL,
                 noise_pct        REAL,
                 raw_report_json  TEXT NOT NULL,
                 PRIMARY KEY (run_id, doc_id)
             );",
        )?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn record_run(&self, run: &EvalRunRecord, docs: &[EvalDocResultRecord]) -> Result<()> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO eval_runs(run_id, pipeline_ver, tier, judge_model, started_at, passed, summary_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                run.run_id,
                run.pipeline_ver,
                run.tier,
                run.judge_model,
                run.started_at,
                if run.passed { 1 } else { 0 },
                run.summary_json
            ],
        )?;
        for d in docs {
            tx.execute(
                "INSERT INTO eval_doc_results(run_id, doc_id, coverage_ratio, guardrail_pct, severed_rate, intact_claim_pct, noise_pct, raw_report_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    d.run_id,
                    d.doc_id,
                    d.coverage_ratio,
                    d.guardrail_pct,
                    d.severed_rate,
                    d.intact_claim_pct,
                    d.noise_pct,
                    d.raw_report_json
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn list_recent_runs(&self, limit: usize) -> Result<Vec<EvalRunRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT run_id, pipeline_ver, tier, judge_model, started_at, passed, summary_json
             FROM eval_runs ORDER BY started_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(EvalRunRecord {
                    run_id: r.get(0)?,
                    pipeline_ver: r.get(1)?,
                    tier: r.get(2)?,
                    judge_model: r.get(3)?,
                    started_at: r.get(4)?,
                    passed: r.get::<_, i64>(5)? != 0,
                    summary_json: r.get(6)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}
