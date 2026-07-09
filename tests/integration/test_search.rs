use ccsearch::db::queries::SessionFilter;
use std::path::PathBuf;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

/// Helper to set up a test database with fixture data
fn setup_test_db() -> ccsearch::db::Database {
    let db = ccsearch::db::Database::open_in_memory().unwrap();

    let index_path = fixture_path("sessions-index.json");
    let entries = ccsearch::indexer::parser::parse_session_index(&index_path).unwrap();

    let session_files = [
        "sample-session.jsonl",
        "sample-session-2.jsonl",
        "sample-session-3.jsonl",
    ];

    for (entry, filename) in entries.iter().zip(session_files.iter()) {
        let jsonl_path = fixture_path(filename);
        let parsed = ccsearch::indexer::parser::parse_conversation_jsonl(&jsonl_path).unwrap();

        let session = ccsearch::indexer::parser::ParsedSession {
            session_id: entry.session_id.clone(),
            project_path: entry
                .project_path
                .clone()
                .unwrap_or_else(|| "/test".to_string()),
            first_prompt: parsed.first_prompt,
            summary: entry.summary.clone(),
            slug: entry.slug.clone(),
            git_branch: entry.git_branch.clone(),
            message_count: parsed.message_count,
            created_at: entry
                .created_at
                .clone()
                .unwrap_or_else(|| "2026-02-15T10:00:00Z".to_string()),
            modified_at: entry
                .last_activity_at
                .clone()
                .unwrap_or_else(|| "2026-02-15T10:00:00Z".to_string()),
            full_text: parsed.full_text,
        };

        let now = chrono::Utc::now().to_rfc3339();
        db.upsert_session(&session, 0, &now).unwrap();
    }

    db
}

/// Inserts a minimal session so filter tests can vary project and created_at.
/// All fixture sessions share one project and are dated Feb 2026.
fn insert_session(
    db: &ccsearch::db::Database,
    session_id: &str,
    project_path: &str,
    created_at: &str,
    full_text: &str,
) {
    let session = ccsearch::indexer::parser::ParsedSession {
        session_id: session_id.to_string(),
        project_path: project_path.to_string(),
        first_prompt: None,
        summary: None,
        slug: None,
        git_branch: None,
        message_count: 1,
        created_at: created_at.to_string(),
        modified_at: created_at.to_string(),
        full_text: full_text.to_string(),
    };

    let now = chrono::Utc::now().to_rfc3339();
    db.upsert_session(&session, 0, &now).unwrap();
}

const OTHER_PROJECT_SESSION: &str = "99999999-aaaa-bbbb-cccc-dddddddddddd";

/// Adds one session in a different project, created just now.
///
/// Its text mentions "authentication" once and is padded with filler: BM25
/// normalizes by document length, so this ranks *below* the auth fixture.
/// The filter tests rely on that ordering.
fn insert_other_project_session(db: &ccsearch::db::Database) {
    let full_text = format!("A note about authentication. {}", "filler ".repeat(500));
    insert_session(
        db,
        OTHER_PROJECT_SESSION,
        "/Users/user/projects/other",
        &chrono::Utc::now().to_rfc3339(),
        &full_text,
    );
}

const WEBAPP_SESSION: &str = "11111111-aaaa-bbbb-cccc-dddddddddddd";

/// A database whose sessions carry chunks, so `fts_search` takes its chunk
/// branch — the one the indexer produces in practice.
///
/// One old webapp session with a short, dense chunk, and one session created
/// just now in another project with a long, sparse chunk. BM25 normalizes by
/// document length, so the webapp chunk outranks the other one.
fn setup_chunked_db() -> ccsearch::db::Database {
    let db = ccsearch::db::Database::open_in_memory().unwrap();

    let webapp_text = "authentication bug in the login flow";
    insert_session(
        &db,
        WEBAPP_SESSION,
        "/Users/user/projects/webapp",
        "2026-02-15T10:00:00Z",
        webapp_text,
    );
    db.insert_chunk(WEBAPP_SESSION, 0, webapp_text).unwrap();

    let other_text = format!("A note about authentication. {}", "filler ".repeat(500));
    insert_session(
        &db,
        OTHER_PROJECT_SESSION,
        "/Users/user/projects/other",
        &chrono::Utc::now().to_rfc3339(),
        &other_text,
    );
    db.insert_chunk(OTHER_PROJECT_SESSION, 0, &other_text)
        .unwrap();

    db
}

#[test]
fn test_fts_search_auth() {
    let db = setup_test_db();

    let results = db
        .fts_search("authentication", 10, &SessionFilter::default())
        .unwrap();
    assert!(
        !results.is_empty(),
        "Should find results for 'authentication'"
    );
    assert_eq!(
        results[0].session_id, "abc12345-1111-2222-3333-444455556666",
        "Auth session should be top result"
    );
}

#[test]
fn test_fts_search_dark_mode() {
    let db = setup_test_db();

    let results = db
        .fts_search("\"dark mode\"", 10, &SessionFilter::default())
        .unwrap();
    assert!(!results.is_empty(), "Should find results for 'dark mode'");
    assert_eq!(
        results[0].session_id, "def67890-aaaa-bbbb-cccc-ddddeeeeffff",
        "Settings session should be top result for dark mode"
    );
}

#[test]
fn test_fts_search_database() {
    let db = setup_test_db();

    let results = db
        .fts_search("database", 10, &SessionFilter::default())
        .unwrap();
    assert!(!results.is_empty(), "Should find results for 'database'");

    // The DB refactor session should appear in results
    let ids: Vec<&str> = results.iter().map(|r| r.session_id.as_str()).collect();
    assert!(
        ids.contains(&"ghi11111-2222-3333-4444-555566667777"),
        "DB refactor session should be in results"
    );
}

#[test]
fn test_fts_search_no_results() {
    let db = setup_test_db();

    let results = db
        .fts_search("\"zzzznonexistent1234\"", 10, &SessionFilter::default())
        .unwrap();
    assert!(results.is_empty(), "Should return no results for gibberish");
}

#[test]
fn test_list_sessions() {
    let db = setup_test_db();

    let sessions = db.list_sessions(None, None, 100).unwrap();
    assert_eq!(sessions.len(), 3, "Should have 3 sessions");
}

#[test]
fn test_list_sessions_with_project_filter() {
    let db = setup_test_db();

    let sessions = db.list_sessions(None, Some("webapp"), 100).unwrap();
    assert_eq!(sessions.len(), 3, "All sessions are from webapp project");

    let sessions = db.list_sessions(None, Some("nonexistent"), 100).unwrap();
    assert!(sessions.is_empty(), "No sessions for nonexistent project");
}

#[test]
fn test_get_session() {
    let db = setup_test_db();

    let session = db
        .get_session("abc12345-1111-2222-3333-444455556666")
        .unwrap();
    assert!(session.is_some());

    let session = session.unwrap();
    assert_eq!(
        session.summary.as_deref(),
        Some("Fix authentication bug in login flow")
    );
    assert_eq!(session.git_branch.as_deref(), Some("fix/auth-bug"));
}

#[test]
fn test_upsert_replaces_existing() {
    let db = setup_test_db();

    // Get original
    let orig = db
        .get_session("abc12345-1111-2222-3333-444455556666")
        .unwrap()
        .unwrap();
    assert_eq!(
        orig.summary.as_deref(),
        Some("Fix authentication bug in login flow")
    );

    // Upsert with new data
    let session = ccsearch::indexer::parser::ParsedSession {
        session_id: "abc12345-1111-2222-3333-444455556666".to_string(),
        project_path: "/test".to_string(),
        first_prompt: Some("Updated prompt".to_string()),
        summary: Some("Updated summary".to_string()),
        slug: None,
        git_branch: None,
        message_count: 1,
        created_at: "2026-02-15T10:00:00Z".to_string(),
        modified_at: "2026-02-15T10:00:00Z".to_string(),
        full_text: "Updated text".to_string(),
    };

    let now = chrono::Utc::now().to_rfc3339();
    db.upsert_session(&session, 999, &now).unwrap();

    // Verify updated
    let updated = db
        .get_session("abc12345-1111-2222-3333-444455556666")
        .unwrap()
        .unwrap();
    assert_eq!(updated.summary.as_deref(), Some("Updated summary"));

    // FTS should also be updated
    let results = db
        .fts_search("\"Updated summary\"", 10, &SessionFilter::default())
        .unwrap();
    assert!(!results.is_empty());
}


#[test]
fn test_fts_search_unfiltered_is_unchanged() {
    let db = setup_test_db();
    insert_other_project_session(&db);

    // An inactive filter must behave exactly like no filter at all.
    let all = db
        .fts_search("authentication", 10, &SessionFilter::default())
        .unwrap();
    assert_eq!(all.len(), 2, "Both auth-mentioning sessions should match");
    assert_eq!(
        all[0].session_id, "abc12345-1111-2222-3333-444455556666",
        "Auth fixture should still outrank the sparse note"
    );
}

#[test]
fn test_fts_search_filters() {
    let db = setup_test_db();
    insert_other_project_session(&db);

    let scoped = |days, project: Option<&str>| {
        let filter = SessionFilter {
            days,
            project: project.map(str::to_string),
        };
        db.fts_search("authentication", 10, &filter).unwrap()
    };

    // Project: substring match against project_path.
    let results = scoped(None, Some("other"));
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, OTHER_PROJECT_SESSION);
    assert!(scoped(None, Some("nonexistent")).is_empty());
    assert!(scoped(None, Some("webapp"))
        .iter()
        .all(|r| r.session_id != OTHER_PROJECT_SESSION));

    // Days: fixtures are dated Feb 2026, the extra session was created just now.
    let results = scoped(Some(1), None);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, OTHER_PROJECT_SESSION);
    assert_eq!(scoped(Some(36500), None).len(), 2, "A 100-year window is all");

    // Both predicates must hold, exercising the ?2/?3 bind ordering.
    let results = scoped(Some(1), Some("other"));
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].session_id, OTHER_PROJECT_SESSION);
    assert!(
        scoped(Some(1), Some("webapp")).is_empty(),
        "No recent webapp sessions exist"
    );
}

/// The point of filtering inside the query rather than on its output: a session
/// that ranks below the LIMIT globally must still surface once it is the only
/// candidate in scope. Post-filtering would return nothing here.
#[test]
fn test_fts_search_filter_applies_before_limit() {
    let db = setup_test_db();
    insert_other_project_session(&db);

    // Globally, the auth fixture takes the single available slot.
    let top = db
        .fts_search("authentication", 1, &SessionFilter::default())
        .unwrap();
    assert_eq!(
        top[0].session_id, "abc12345-1111-2222-3333-444455556666",
        "Precondition: the 'other' session is not the global top hit"
    );

    // Scoped to 'other', the same limit must yield that session, not nothing.
    let filter = SessionFilter {
        project: Some("other".to_string()),
        ..Default::default()
    };
    let scoped = db.fts_search("authentication", 1, &filter).unwrap();
    assert_eq!(
        scoped.len(),
        1,
        "Filter must scope candidate generation, not truncate its output"
    );
    assert_eq!(scoped[0].session_id, OTHER_PROJECT_SESSION);
}

/// The indexer always writes chunks, so the chunk branch of `fts_search` --
/// which splices the filter between the MATCH and the GROUP BY -- is the one
/// real searches take. Its SQL differs from the session-level fallback, so
/// check the spliced clause parses and scopes there too.
#[test]
fn test_fts_search_chunk_branch_respects_filter() {
    let db = setup_chunked_db();

    let all = db
        .fts_search("authentication", 10, &SessionFilter::default())
        .unwrap();
    assert_eq!(all.len(), 2, "Unfiltered chunk search sees both sessions");
    assert_eq!(
        all[0].session_id, WEBAPP_SESSION,
        "Precondition: the dense webapp chunk outranks the sparse note"
    );

    let filter = SessionFilter {
        project: Some("other".to_string()),
        ..Default::default()
    };
    let scoped = db.fts_search("authentication", 10, &filter).unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].session_id, OTHER_PROJECT_SESSION);

    // The webapp session is dated 2026-02-15; only the other one is recent.
    let filter = SessionFilter {
        days: Some(1),
        ..Default::default()
    };
    let scoped = db.fts_search("authentication", 10, &filter).unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].session_id, OTHER_PROJECT_SESSION);
}

/// Both `vec_search` branches share one filtered SELECT, so covering the
/// session-level one covers the clause for chunk embeddings too.
#[test]
fn test_vec_search_respects_filter() {
    let db = setup_test_db();
    insert_other_project_session(&db);

    // The exact vectors do not matter here, only that scoping reaches them.
    db.upsert_embedding("abc12345-1111-2222-3333-444455556666", &[1.0, 0.0, 0.0])
        .unwrap();
    db.upsert_embedding(OTHER_PROJECT_SESSION, &[0.0, 1.0, 0.0])
        .unwrap();

    let query = [1.0, 0.0, 0.0];

    let all = db.vec_search(&query, 10, &SessionFilter::default()).unwrap();
    assert_eq!(all.len(), 2, "Unfiltered vector search sees both");

    let filter = SessionFilter {
        project: Some("other".to_string()),
        ..Default::default()
    };
    let scoped = db.vec_search(&query, 10, &filter).unwrap();
    assert_eq!(scoped.len(), 1, "Project filter reaches the vector path");
    assert_eq!(scoped[0].session_id, OTHER_PROJECT_SESSION);

    let filter = SessionFilter {
        days: Some(1),
        ..Default::default()
    };
    let scoped = db.vec_search(&query, 10, &filter).unwrap();
    assert_eq!(scoped.len(), 1, "Days filter reaches the vector path");
    assert_eq!(scoped[0].session_id, OTHER_PROJECT_SESSION);
}

/// `Utc::now() - Duration::days(u32::MAX)` falls outside the range chrono can
/// represent. A window that wide excludes nothing, so it must drop the cutoff
/// rather than panic.
#[test]
fn test_days_filter_beyond_representable_range() {
    let db = setup_test_db();
    insert_other_project_session(&db);

    let filter = SessionFilter {
        days: Some(u32::MAX),
        ..Default::default()
    };
    let results = db.fts_search("authentication", 10, &filter).unwrap();
    assert_eq!(results.len(), 2, "An unbounded window matches everything");

    let sessions = db.list_sessions(Some(u32::MAX), None, 100).unwrap();
    assert_eq!(sessions.len(), 4, "list_sessions scopes the same way");
}
