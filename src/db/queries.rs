use anyhow::{Context, Result};
use rusqlite::{params, Connection};
use std::collections::HashMap;

use crate::indexer::parser::ParsedSession;

/// Search result from BM25 (FTS5) query
#[derive(Debug, Clone)]
pub struct FtsResult {
    pub session_id: String,
    #[allow(dead_code)]
    pub rank: f64,
}

/// Search result from vector similarity query
#[derive(Debug, Clone)]
pub struct VecResult {
    pub session_id: String,
    #[allow(dead_code)]
    pub distance: f64,
}

/// The RFC3339 instant `days` before now, or `None` when the window reaches
/// past the representable range of a `DateTime` and so excludes nothing.
fn days_cutoff(days: u32) -> Option<String> {
    chrono::Duration::try_days(days as i64)
        .and_then(|window| chrono::Utc::now().checked_sub_signed(window))
        .map(|cutoff| cutoff.to_rfc3339())
}

/// Restricts a search to a subset of sessions.
///
/// Applied inside the FTS and vector queries rather than to their output, so
/// candidate generation is already scoped and per-modality limits are spent
/// only on eligible sessions.
#[derive(Debug, Clone, Default)]
pub struct SessionFilter {
    /// Only sessions created within the last N days.
    pub days: Option<u32>,
    /// Only sessions whose project_path contains this substring.
    pub project: Option<String>,
}

impl SessionFilter {
    pub fn is_active(&self) -> bool {
        self.days.is_some() || self.project.is_some()
    }

    /// Builds a `session_id IN (SELECT ...)` clause, or `None` when nothing is
    /// excluded — in which case `params` and `next_idx` are left untouched.
    ///
    /// Binds are appended to `params`; `next_idx` tracks the next free `?N`
    /// slot so this composes with the caller's own parameters. Predicates
    /// mirror `list_sessions` so both commands scope identically.
    fn id_clause(
        &self,
        next_idx: &mut usize,
        params: &mut Vec<Box<dyn rusqlite::types::ToSql>>,
    ) -> Option<String> {
        let mut predicates = String::new();

        // A window too large to represent excludes nothing, so it adds no predicate.
        if let Some(cutoff) = self.days.and_then(days_cutoff) {
            predicates.push_str(&format!(" AND created_at >= ?{}", next_idx));
            params.push(Box::new(cutoff));
            *next_idx += 1;
        }

        if let Some(project) = &self.project {
            predicates.push_str(&format!(" AND project_path LIKE ?{}", next_idx));
            params.push(Box::new(format!("%{}%", project)));
            *next_idx += 1;
        }

        if predicates.is_empty() {
            return None;
        }

        Some(format!(
            "session_id IN (SELECT session_id FROM sessions WHERE 1=1{})",
            predicates
        ))
    }
}

/// Full session row from the database
#[derive(Debug, Clone, serde::Serialize)]
pub struct SessionRow {
    pub session_id: String,
    pub project_path: String,
    pub first_prompt: Option<String>,
    pub summary: Option<String>,
    pub slug: Option<String>,
    pub git_branch: Option<String>,
    pub message_count: Option<i64>,
    pub created_at: String,
    pub modified_at: String,
    pub full_text: String,
}

/// Upserts a session into the sessions table
pub fn upsert_session(
    conn: &Connection,
    session: &ParsedSession,
    file_mtime: i64,
    indexed_at: &str,
) -> Result<()> {
    // Delete first to trigger FTS cleanup, then insert
    conn.execute(
        "DELETE FROM sessions WHERE session_id = ?1",
        params![session.session_id],
    )?;

    conn.execute(
        "INSERT INTO sessions (
            session_id, project_path, first_prompt, summary, slug,
            git_branch, message_count, created_at, modified_at,
            file_mtime, indexed_at, full_text
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            session.session_id,
            session.project_path,
            session.first_prompt,
            session.summary,
            session.slug,
            session.git_branch,
            session.message_count as i64,
            session.created_at,
            session.modified_at,
            file_mtime,
            indexed_at,
            session.full_text,
        ],
    )
    .context("Failed to insert session")?;

    Ok(())
}

/// Upserts a vector embedding for a session
pub fn upsert_embedding(conn: &Connection, session_id: &str, embedding: &[f32]) -> Result<()> {
    let bytes = embedding_to_bytes(embedding);
    conn.execute(
        "INSERT OR REPLACE INTO session_embeddings (session_id, embedding) VALUES (?1, ?2)",
        params![session_id, bytes],
    )
    .context("Failed to insert embedding")?;

    Ok(())
}

/// Deletes all chunks for a session (triggers FTS cleanup via trigger)
pub fn delete_session_chunks(conn: &Connection, session_id: &str) -> Result<()> {
    conn.execute(
        "DELETE FROM chunks WHERE session_id = ?1",
        params![session_id],
    )?;
    Ok(())
}

/// Inserts a single chunk and returns its chunk_id
pub fn insert_chunk(
    conn: &Connection,
    session_id: &str,
    chunk_index: i32,
    text: &str,
) -> Result<i64> {
    conn.execute(
        "INSERT INTO chunks (session_id, chunk_index, text) VALUES (?1, ?2, ?3)",
        params![session_id, chunk_index, text],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Deletes all chunk embeddings for a session
pub fn delete_session_chunk_embeddings(conn: &Connection, session_id: &str) -> Result<()> {
    conn.execute(
        "DELETE FROM chunk_embeddings WHERE session_id = ?1",
        params![session_id],
    )?;
    Ok(())
}

/// Inserts a chunk embedding
pub fn upsert_chunk_embedding(
    conn: &Connection,
    chunk_id: i64,
    session_id: &str,
    embedding: &[f32],
) -> Result<()> {
    let bytes = embedding_to_bytes(embedding);
    conn.execute(
        "INSERT OR REPLACE INTO chunk_embeddings (chunk_id, session_id, embedding) VALUES (?1, ?2, ?3)",
        params![chunk_id, session_id, bytes],
    )?;
    Ok(())
}

/// Gets the best matching chunk text for a session given a FTS5 query
pub fn get_best_matching_chunk(
    conn: &Connection,
    fts_query: &str,
    session_id: &str,
) -> Result<Option<String>> {
    let mut stmt = conn.prepare(
        "SELECT c.text
         FROM chunks_fts f
         JOIN chunks c ON c.chunk_id = f.rowid
         WHERE chunks_fts MATCH ?1 AND f.session_id = ?2
         ORDER BY f.rank
         LIMIT 1",
    )?;

    let result = stmt
        .query_row(params![fts_query, session_id], |row| {
            row.get::<_, String>(0)
        })
        .optional()?;

    Ok(result)
}

/// Gets the stored file_mtime for a session (for staleness detection)
pub fn get_session_mtime(conn: &Connection, session_id: &str) -> Result<Option<i64>> {
    let mut stmt = conn.prepare("SELECT file_mtime FROM sessions WHERE session_id = ?1")?;
    let result = stmt
        .query_row(params![session_id], |row| row.get(0))
        .optional()?;
    Ok(result)
}

/// BM25 full-text search using FTS5.
/// Uses chunk-based search if chunks are available, falls back to session-level.
pub fn fts_search(
    conn: &Connection,
    query: &str,
    limit: usize,
    filter: &SessionFilter,
) -> Result<Vec<FtsResult>> {
    let has_chunks: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM chunks LIMIT 1)",
            [],
            |row| row.get(0),
        )
        .unwrap_or(false);

    let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = vec![Box::new(query.to_string())];
    let mut param_idx = 2;

    let mut sql = if has_chunks {
        // Search chunks, group by session_id (best rank per session)
        String::from(
            "SELECT session_id, MIN(rank) as best_rank
             FROM chunks_fts
             WHERE chunks_fts MATCH ?1",
        )
    } else {
        // Fall back to session-level search
        String::from(
            "SELECT session_id, rank
             FROM sessions_fts
             WHERE sessions_fts MATCH ?1",
        )
    };

    if let Some(clause) = filter.id_clause(&mut param_idx, &mut param_values) {
        sql.push_str(" AND ");
        sql.push_str(&clause);
    }

    if has_chunks {
        sql.push_str(" GROUP BY session_id ORDER BY best_rank");
    } else {
        sql.push_str(" ORDER BY rank");
    }
    sql.push_str(&format!(" LIMIT ?{}", param_idx));
    param_values.push(Box::new(limit as i64));

    let mut stmt = conn.prepare(&sql)?;
    let params_refs: Vec<&dyn rusqlite::types::ToSql> =
        param_values.iter().map(|p| p.as_ref()).collect();

    let rows = stmt.query_map(params_refs.as_slice(), |row| {
        Ok(FtsResult {
            session_id: row.get(0)?,
            rank: row.get(1)?,
        })
    })?;

    let mut results = Vec::new();
    for row in rows {
        match row {
            Ok(r) => results.push(r),
            Err(e) => log::warn!("FTS query row error: {}", e),
        }
    }

    Ok(results)
}

/// Builds `SELECT session_id, embedding FROM <table>` scoped by `filter`.
/// `table` is always a literal from the caller, never user input.
fn embedding_query(
    table: &str,
    filter: &SessionFilter,
) -> (String, Vec<Box<dyn rusqlite::types::ToSql>>) {
    let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
    let mut param_idx = 1;

    let mut sql = format!("SELECT session_id, embedding FROM {}", table);
    if let Some(clause) = filter.id_clause(&mut param_idx, &mut param_values) {
        sql.push_str(" WHERE ");
        sql.push_str(&clause);
    }

    (sql, param_values)
}

/// Vector similarity search — loads embeddings and computes cosine similarity in Rust.
/// Uses chunk embeddings if available, falls back to session embeddings.
pub fn vec_search(
    conn: &Connection,
    query_embedding: &[f32],
    limit: usize,
    filter: &SessionFilter,
) -> Result<Vec<VecResult>> {
    let has_chunk_embeddings: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM chunk_embeddings LIMIT 1)",
            [],
            |row| row.get(0),
        )
        .unwrap_or(false);

    if has_chunk_embeddings {
        let (sql, param_values) = embedding_query("chunk_embeddings", filter);
        let mut stmt = conn.prepare(&sql)?;
        let params_refs: Vec<&dyn rusqlite::types::ToSql> =
            param_values.iter().map(|p| p.as_ref()).collect();

        let rows = stmt.query_map(params_refs.as_slice(), |row| {
            let session_id: String = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            Ok((session_id, blob))
        })?;

        // Compute similarity for each chunk, keep best per session
        let mut best_per_session: HashMap<String, f64> = HashMap::new();
        for row in rows {
            match row {
                Ok((session_id, blob)) => {
                    let embedding = bytes_to_embedding(&blob);
                    let sim = cosine_similarity(query_embedding, &embedding);
                    let entry = best_per_session.entry(session_id).or_insert(f64::MIN);
                    if sim > *entry {
                        *entry = sim;
                    }
                }
                Err(e) => log::warn!("Vec chunk query row error: {}", e),
            }
        }

        let mut scored: Vec<(String, f64)> = best_per_session.into_iter().collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);

        return Ok(scored
            .into_iter()
            .map(|(session_id, sim)| VecResult {
                session_id,
                distance: 1.0 - sim,
            })
            .collect());
    }

    // Fall back to session-level embeddings
    let (sql, param_values) = embedding_query("session_embeddings", filter);
    let mut stmt = conn.prepare(&sql)?;
    let params_refs: Vec<&dyn rusqlite::types::ToSql> =
        param_values.iter().map(|p| p.as_ref()).collect();

    let rows = stmt.query_map(params_refs.as_slice(), |row| {
        let session_id: String = row.get(0)?;
        let blob: Vec<u8> = row.get(1)?;
        Ok((session_id, blob))
    })?;

    let mut scored: Vec<(String, f64)> = Vec::new();
    for row in rows {
        match row {
            Ok((session_id, blob)) => {
                let embedding = bytes_to_embedding(&blob);
                let sim = cosine_similarity(query_embedding, &embedding);
                scored.push((session_id, sim));
            }
            Err(e) => log::warn!("Vec query row error: {}", e),
        }
    }

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit);

    Ok(scored
        .into_iter()
        .map(|(session_id, sim)| VecResult {
            session_id,
            distance: 1.0 - sim,
        })
        .collect())
}

/// Gets a full session row by ID
pub fn get_session(conn: &Connection, session_id: &str) -> Result<Option<SessionRow>> {
    let mut stmt = conn.prepare(
        "SELECT session_id, project_path, first_prompt, summary, slug,
                git_branch, message_count, created_at, modified_at, full_text
         FROM sessions
         WHERE session_id = ?1",
    )?;

    let result = stmt
        .query_row(params![session_id], |row| {
            Ok(SessionRow {
                session_id: row.get(0)?,
                project_path: row.get(1)?,
                first_prompt: row.get(2)?,
                summary: row.get(3)?,
                slug: row.get(4)?,
                git_branch: row.get(5)?,
                message_count: row.get(6)?,
                created_at: row.get(7)?,
                modified_at: row.get(8)?,
                full_text: row.get(9)?,
            })
        })
        .optional()?;

    Ok(result)
}

/// Lists sessions with optional filtering
pub fn list_sessions(
    conn: &Connection,
    days: Option<u32>,
    project: Option<&str>,
    limit: usize,
) -> Result<Vec<SessionRow>> {
    let mut sql = String::from(
        "SELECT session_id, project_path, first_prompt, summary, slug,
                git_branch, message_count, created_at, modified_at, full_text
         FROM sessions WHERE 1=1",
    );

    let mut param_values: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
    let mut param_idx = 1;

    if let Some(cutoff) = days.and_then(days_cutoff) {
        sql.push_str(&format!(" AND created_at >= ?{}", param_idx));
        param_values.push(Box::new(cutoff));
        param_idx += 1;
    }

    if let Some(project) = project {
        sql.push_str(&format!(" AND project_path LIKE ?{}", param_idx));
        param_values.push(Box::new(format!("%{}%", project)));
        param_idx += 1;
    }

    sql.push_str(&format!(" ORDER BY modified_at DESC LIMIT ?{}", param_idx));
    param_values.push(Box::new(limit as i64));

    let mut stmt = conn.prepare(&sql)?;
    let params_refs: Vec<&dyn rusqlite::types::ToSql> =
        param_values.iter().map(|p| p.as_ref()).collect();
    let rows = stmt.query_map(params_refs.as_slice(), |row| {
        Ok(SessionRow {
            session_id: row.get(0)?,
            project_path: row.get(1)?,
            first_prompt: row.get(2)?,
            summary: row.get(3)?,
            slug: row.get(4)?,
            git_branch: row.get(5)?,
            message_count: row.get(6)?,
            created_at: row.get(7)?,
            modified_at: row.get(8)?,
            full_text: row.get(9)?,
        })
    })?;

    let mut results = Vec::new();
    for row in rows {
        results.push(row?);
    }

    Ok(results)
}

/// Converts f32 slice to little-endian bytes for storage
fn embedding_to_bytes(embedding: &[f32]) -> Vec<u8> {
    embedding.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Converts little-endian bytes back to f32 slice
fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Computes cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Trait extension for optional query results
trait OptionalResult<T> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error>;
}

impl<T> OptionalResult<T> for std::result::Result<T, rusqlite::Error> {
    fn optional(self) -> Result<Option<T>, rusqlite::Error> {
        match self {
            Ok(val) => Ok(Some(val)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e),
        }
    }
}
