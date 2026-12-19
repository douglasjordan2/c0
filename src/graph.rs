use anyhow::{Result, anyhow};
use chrono::{DateTime, Utc};
use neo4rs::{Graph, query};
use std::collections::{HashMap, HashSet};
use std::env;
use std::time::Duration;

const DEFAULT_NEO4J_URI: &str = "bolt://localhost:7687";
const NEO4J_CONNECT_TIMEOUT_SECS: u64 = 5;

#[derive(Debug, Clone, Default)]
pub struct TemporalQuery {
    pub as_of: Option<DateTime<Utc>>,
    pub include_expired: bool,
}

impl TemporalQuery {
    pub fn build_where_clause(&self, node_alias: &str) -> String {
        if self.include_expired {
            return String::new();
        }

        let as_of_dt = self
            .as_of
            .map_or_else(|| "datetime()".to_string(), |dt| dt.to_rfc3339());
        let as_of_expr = if self.as_of.is_some() {
            format!("datetime('{as_of_dt}')")
        } else {
            "datetime()".to_string()
        };

        format!(
            "({node_alias}.valid_at IS NULL OR {node_alias}.valid_at <= {as_of_expr}) AND \
             ({node_alias}.invalid_at IS NULL OR {node_alias}.invalid_at > {as_of_expr}) AND \
             ({node_alias}.expired_at IS NULL OR {node_alias}.expired_at > {as_of_expr})"
        )
    }

    pub fn build_and_clause(&self, node_alias: &str) -> String {
        let clause = self.build_where_clause(node_alias);
        if clause.is_empty() {
            String::new()
        } else {
            format!(" AND {clause}")
        }
    }
}

fn select_neo4j_target() -> Option<crate::config::Neo4jTarget> {
    crate::config::project_neo4j_target().or_else(|| {
        if env::var("NEO4J_URI").is_err() {
            crate::config::home_neo4j_target()
        } else {
            None
        }
    })
}

fn neo4j_config() -> Result<(String, String, String)> {
    if let Some(target) = select_neo4j_target() {
        let user = target.user.clone().unwrap_or_else(|| "neo4j".to_string());
        let password = target.password()?.unwrap_or_default();
        return Ok((target.uri, user, password));
    }
    let uri = env::var("NEO4J_URI").unwrap_or_else(|_| DEFAULT_NEO4J_URI.to_string());
    let user = env::var("NEO4J_USER").unwrap_or_default();
    let password = env::var("NEO4J_PASSWORD").unwrap_or_default();
    Ok((uri, user, password))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Neo4jLocation {
    pub uri: String,
    pub origin: String,
}

impl std::fmt::Display for Neo4jLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (from {})", self.uri, self.origin)
    }
}

fn describe_neo4j_location(
    target: Option<&crate::config::Neo4jTarget>,
    env_uri: Option<&str>,
) -> Neo4jLocation {
    if let Some(target) = target {
        let origin = target.source.as_ref().map_or_else(
            || ".c0/config.toml".to_string(),
            |p| p.display().to_string(),
        );
        return Neo4jLocation {
            uri: target.uri.clone(),
            origin,
        };
    }
    match env_uri {
        Some(uri) => Neo4jLocation {
            uri: uri.to_string(),
            origin: "NEO4J_URI".to_string(),
        },
        None => Neo4jLocation {
            uri: DEFAULT_NEO4J_URI.to_string(),
            origin: "built-in default".to_string(),
        },
    }
}

pub fn neo4j_location() -> Neo4jLocation {
    let target = select_neo4j_target();
    let env_uri = env::var("NEO4J_URI").ok();
    describe_neo4j_location(target.as_ref(), env_uri.as_deref())
}

pub async fn active_patch_namespaces(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Vec<String>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch {name: $name})
                 WHERE p.namespace IN $namespaces AND p.invalid_at IS NULL
                 RETURN DISTINCT p.namespace AS namespace",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;
    let mut found = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(ns) = row.get::<String>("namespace") {
            found.push(ns);
        }
    }
    Ok(found)
}

#[derive(Debug, Clone)]
pub struct Patch {
    pub name: String,
    pub file: Option<String>,
    pub content: Option<String>,
    pub namespace: String,
    pub url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SemanticTrigger {
    pub name: String,
    pub description: String,
    pub namespace: String,
    pub threshold: Option<f32>,
    pub similarity: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct LiveSource {
    pub name: String,
    pub url: String,
    pub source_type: String,
    pub namespace: String,
    pub last_indexed: Option<String>,
    pub linked_concept: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Session {
    pub session_id: String,
    pub slug: Option<String>,
    pub cwd: String,
    pub namespace: String,
    pub first_prompt: String,
    pub summary: Option<String>,
    pub git_branch: Option<String>,
    pub created_at: String,
    pub ended_at: Option<String>,
    pub message_count: Option<i64>,
    pub is_sidechain: bool,
}

#[derive(Debug, Clone)]
pub struct InvalidationRecord {
    pub name: String,
    pub invalid_at: Option<String>,
    pub invalidated_by: Option<String>,
    pub reason: Option<String>,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone, Default)]
pub struct Turn {
    pub turn_id: String,
    pub session_id: String,
    pub namespace: String,
    pub role: String,
    pub text: String,
    pub model: Option<String>,
    pub timestamp: String,
    pub parent_turn_id: Option<String>,
    pub is_sidechain: bool,
    pub git_branch: Option<String>,
    pub cwd: Option<String>,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub cache_creation_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub tool_use_count: i64,
    pub tool_use_names: Vec<String>,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct Reflection {
    pub reflection_id: String,
    pub turn_id: String,
    pub session_id: String,
    pub namespace: String,
    pub text: String,
    pub signature: Option<String>,
    pub timestamp: String,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct ToolCallRecord {
    pub tool_call_id: String,
    pub turn_id: String,
    pub session_id: String,
    pub namespace: String,
    pub name: String,
    pub input_json: String,
    pub timestamp: String,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct FileTouch {
    pub path: String,
    pub action: String,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct BashCall {
    pub cmd: String,
    pub description: Option<String>,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct ToolResultBackfill {
    pub tool_call_id: String,
    pub is_error: bool,
    pub error_text: Option<String>,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone, Default)]
pub struct SessionAggregates {
    pub total_turns: i64,
    pub total_text_chars: i64,
    pub total_thinking_chars: i64,
    pub total_input_tokens: i64,
    pub total_output_tokens: i64,
    pub total_tool_calls: i64,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone)]
pub struct EnrichmentTurn {
    pub role: String,
    pub text: String,
    pub tool_use_count: i64,
    pub embedding: Option<Vec<f32>>,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone, Default)]
pub struct EnrichmentInputs {
    pub summary: Option<String>,
    pub turns: Vec<EnrichmentTurn>,
    pub reflections: Vec<String>,
    pub files: Vec<String>,
    pub commands: Vec<String>,
}

pub async fn connect() -> Result<Graph> {
    let (uri, user, password) = neo4j_config()?;
    connect_to(&uri, &user, &password).await
}

pub async fn connect_to(uri: &str, user: &str, password: &str) -> Result<Graph> {
    let probe = tokio::time::timeout(Duration::from_secs(NEO4J_CONNECT_TIMEOUT_SECS), async {
        let graph = Graph::new(uri, user, password).await?;
        ping(&graph).await?;
        Ok::<Graph, anyhow::Error>(graph)
    })
    .await;

    match probe {
        Ok(Ok(graph)) => Ok(graph),
        Ok(Err(e)) => Err(anyhow!(unreachable_message(
            uri,
            NEO4J_CONNECT_TIMEOUT_SECS,
            &ProbeFailure::Rejected(e.to_string()),
        ))),
        Err(_) => Err(anyhow!(unreachable_message(
            uri,
            NEO4J_CONNECT_TIMEOUT_SECS,
            &ProbeFailure::TimedOut,
        ))),
    }
}

pub(crate) enum ProbeFailure {
    TimedOut,
    Rejected(String),
}

pub(crate) fn unreachable_message(uri: &str, timeout_secs: u64, failure: &ProbeFailure) -> String {
    match failure {
        ProbeFailure::TimedOut => format!(
            "Neo4j at {uri} did not respond within {timeout_secs}s. Check that it is running: cd ~/c0 && docker compose up -d"
        ),
        ProbeFailure::Rejected(err) => format!("Neo4j at {uri} is unavailable: {err}"),
    }
}

pub async fn ping(graph: &Graph) -> Result<()> {
    graph.run(query("RETURN 1")).await?;
    Ok(())
}

pub async fn add_concept(
    graph: &Graph,
    name: &str,
    namespace: &str,
    description: Option<&str>,
    source: Option<&str>,
    url: Option<&str>,
    embedding: Option<&[f32]>,
    valid_at: Option<DateTime<Utc>>,
) -> Result<()> {
    let valid_at_clause = valid_at.map_or_else(
        || "datetime()".to_string(),
        |dt| format!("datetime('{}')", dt.to_rfc3339()),
    );

    let cypher = if embedding.is_some() {
        format!(
            "MERGE (c:Concept {{name: $name, namespace: $namespace}})
             ON CREATE SET c.description = $description, c.source = $source, c.url = $url, c.embedding = $embedding,
                           c.created_at = datetime(), c.updated_at = datetime(), c.valid_at = {valid_at_clause}, c.invalid_at = null, c.expired_at = null
             ON MATCH SET c.embedding = $embedding,
                          c.description = CASE WHEN $description = '' THEN c.description ELSE $description END,
                          c.source = CASE WHEN $source = '' THEN c.source ELSE $source END,
                          c.url = CASE WHEN $url = '' THEN c.url ELSE $url END,
                          c.updated_at = datetime()"
        )
    } else {
        format!(
            "MERGE (c:Concept {{name: $name, namespace: $namespace}})
             ON CREATE SET c.description = $description, c.source = $source, c.url = $url,
                           c.created_at = datetime(), c.updated_at = datetime(), c.valid_at = {valid_at_clause}, c.invalid_at = null, c.expired_at = null
             ON MATCH SET c.description = CASE WHEN $description = '' THEN c.description ELSE $description END,
                          c.source = CASE WHEN $source = '' THEN c.source ELSE $source END,
                          c.url = CASE WHEN $url = '' THEN c.url ELSE $url END,
                          c.updated_at = datetime()"
        )
    };

    let embedding_vec: Vec<f64> = embedding
        .map(|e| e.iter().map(|&x| f64::from(x)).collect())
        .unwrap_or_default();

    let q = query(&cypher)
        .param("name", name)
        .param("namespace", namespace)
        .param("description", description.unwrap_or(""))
        .param("source", source.unwrap_or(""))
        .param("url", url.unwrap_or(""))
        .param("embedding", embedding_vec);

    graph.run(q).await?;
    Ok(())
}

pub async fn update_concept_embedding(
    graph: &Graph,
    name: &str,
    namespace: &str,
    embedding: &[f32],
) -> Result<bool> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name, namespace: $namespace})
             SET c.embedding = $embedding
             RETURN c.name AS name",
            )
            .param("name", name)
            .param("namespace", namespace)
            .param("embedding", embedding_vec),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

pub async fn update_concept_description(
    graph: &Graph,
    name: &str,
    namespace: &str,
    description: &str,
    embedding: &[f32],
) -> Result<bool> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name, namespace: $namespace})
             SET c.description = $description, c.embedding = $embedding, c.updated_at = datetime()
             RETURN c.name AS name",
            )
            .param("name", name)
            .param("namespace", namespace)
            .param("description", description)
            .param("embedding", embedding_vec),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

/// Update a concept's description without touching its embedding. Used when the
/// embedding sidecar (Ollama) is unavailable: knowledge capture must not be
/// blocked by a transient outage — `c0 backfill embeddings` can fill the
/// embedding in later.
pub async fn update_concept_description_text_only(
    graph: &Graph,
    name: &str,
    namespace: &str,
    description: &str,
) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name, namespace: $namespace})
             SET c.description = $description, c.updated_at = datetime()
             RETURN c.name AS name",
            )
            .param("name", name)
            .param("namespace", namespace)
            .param("description", description),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

pub async fn get_concept_description(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Option<String>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name})
             WHERE c.namespace IN $namespaces
             RETURN c.description AS description",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let desc: String = row.get("description").unwrap_or_default();
        if desc.is_empty() {
            Ok(None)
        } else {
            Ok(Some(desc))
        }
    } else {
        Ok(None)
    }
}

pub async fn get_concept_embedding(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Option<Vec<f32>>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name})
             WHERE c.namespace IN $namespaces AND c.embedding IS NOT NULL
             RETURN c.embedding AS embedding",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let embedding: Vec<f64> = row.get("embedding").unwrap_or_default();
        if embedding.is_empty() {
            Ok(None)
        } else {
            Ok(Some(embedding.iter().map(|&x| x as f32).collect()))
        }
    } else {
        Ok(None)
    }
}

pub async fn get_concepts_without_embeddings(
    graph: &Graph,
    namespaces: &[String],
) -> Result<Vec<(String, String)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept)
             WHERE c.namespace IN $namespaces
               AND c.embedding IS NULL
             RETURN c.name AS name, c.namespace AS namespace",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut concepts = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let namespace: String = row.get("namespace").unwrap_or_default();
        concepts.push((name, namespace));
    }
    Ok(concepts)
}

/// Neo4j has no way to bind a relationship type as a query parameter, so
/// `relate` must interpolate `rel_type` into the Cypher text. Restrict it to
/// a plain Cypher identifier (ASCII letter/underscore start, then
/// alphanumeric/underscore) before that happens, or a crafted value like
/// `X]->(n) DETACH DELETE n //` could break out of the relationship-type
/// position and run arbitrary Cypher.
fn validate_rel_type(rel_type: &str) -> Result<()> {
    let mut chars = rel_type.chars();
    let starts_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');

    if !starts_ok || !rest_ok || rel_type.len() > 64 {
        anyhow::bail!(
            "Invalid relationship type '{rel_type}': must start with a letter or \
             underscore, contain only letters, digits, and underscores, and be \
             64 characters or fewer."
        );
    }
    Ok(())
}

/// Relationship types whose *target* node is a `KnowledgePatch` rather than a
/// `Concept`. `relate` must MATCH the target with the right label, so these
/// rel-types take the KnowledgePatch-target Cypher branch. Everything else is
/// concept -> concept.
///
/// - `HAS_PATCH`:    concept -> patch (a concept owns a patch).
/// - `DISCUSSED_IN`: concept -> patch (a concept was discussed in a transcript
///   patch; created by extract indexing at `main.rs` ~3088).
///
/// Keep this list in sync with any new concept -> patch rel-types; a rel-type
/// missing here silently matches `(b:Concept)`, finds nothing, and fails with
/// "source and/or target not found".
pub const PATCH_TARGET_RELS: &[&str] = &["HAS_PATCH", "DISCUSSED_IN"];

/// True when `rel_type`'s target node is a `KnowledgePatch` (not a `Concept`).
fn targets_patch(rel_type: &str) -> bool {
    PATCH_TARGET_RELS.contains(&rel_type)
}

pub(crate) fn split_qualified<'a>(name: &'a str, default: &[String]) -> (&'a str, Vec<String>) {
    if let Some((ns, bare)) = name.split_once(':')
        && !ns.is_empty()
        && !bare.is_empty()
        && !ns.chars().any(char::is_whitespace)
        && !bare.starts_with(char::is_whitespace)
    {
        return (bare, vec![ns.to_string()]);
    }
    (name, default.to_vec())
}

pub async fn relate(
    graph: &Graph,
    from: &str,
    rel_type: &str,
    to: &str,
    namespaces: &[String],
) -> Result<()> {
    validate_rel_type(rel_type)?;

    let (from_name, from_ns) = split_qualified(from, namespaces);
    let (to_name, to_ns) = split_qualified(to, namespaces);

    // Use MERGE, not CREATE: running the same `relate` twice (the normal
    // hook/script usage mode) must not accrete duplicate edges.
    let cypher = if targets_patch(rel_type) {
        format!(
            "MATCH (a:Concept {{name: $from}}), (b:KnowledgePatch {{name: $to}}) \
             WHERE a.namespace IN $from_ns AND (b.namespace IS NULL OR b.namespace IN $to_ns) \
             MERGE (a)-[:{rel_type}]->(b) RETURN count(*) AS created"
        )
    } else {
        format!(
            "MATCH (a:Concept {{name: $from}}), (b:Concept {{name: $to}}) \
             WHERE a.namespace IN $from_ns AND b.namespace IN $to_ns \
             MERGE (a)-[:{rel_type}]->(b) RETURN count(*) AS created"
        )
    };
    let mut result = graph
        .execute(
            query(&cypher)
                .param("from", from_name)
                .param("to", to_name)
                .param("from_ns", from_ns.clone())
                .param("to_ns", to_ns.clone()),
        )
        .await?;

    let created = match result.next().await? {
        Some(row) => row.get::<i64>("created").unwrap_or(0),
        None => 0,
    };
    if created == 0 {
        let target_kind = if targets_patch(rel_type) {
            "patch"
        } else {
            "concept"
        };
        return Err(anyhow!(
            "Could not create relationship '{from}' -[{rel_type}]-> '{to}': \
             the source concept was not found in namespaces {from_ns:?} and/or the \
             target {target_kind} was not found in namespaces {to_ns:?} on {graph_uri}. \
             Create both first (e.g. `c0 add concept`), or qualify an endpoint as \
             `<namespace>:<name>`.",
            graph_uri = neo4j_location().uri
        ));
    }
    Ok(())
}

/// Relationship types that are graph bookkeeping / session plumbing rather than
/// knowledge, and so must never be traversed by `walk`. Invalidation and
/// supersession have dedicated chain commands; the rest are session structure
/// that concepts link into via `MENTIONED_IN` and would otherwise leak the
/// entire 100k+-node session layer into walk output.
pub const WALK_DENY_RELS: &[&str] = &[
    "INVALIDATED_BY",
    "SUPERSEDES",
    "MENTIONED_IN",
    "HAS_TURN",
    "HAS_TOOL_CALL",
    "CALLED",
    "IN_SESSION",
    "HAS_SESSION",
];

/// Default cap on the number of related nodes a single walk returns. Overridable
/// via the `--limit` flag; the unbounded depth-2/3 expansion this replaces was a
/// latency/memory risk on dense graphs.
pub const WALK_DEFAULT_LIMIT: i64 = 200;

pub const WALK_SYMMETRIC_RELS: &[&str] = &["RELATED_TO", "RELATES_TO", "SAME_AS"];

pub fn symmetric_inbound_cypher(temporal_clause: &str) -> String {
    let rels = WALK_SYMMETRIC_RELS.join("|");
    format!(
        "MATCH (start:Concept {{name: $start}})<-[:{rels}]-(connected:Concept) \
         WHERE start.namespace IN $namespaces AND connected.namespace IN $namespaces{temporal_clause} \
         RETURN DISTINCT connected.name AS name \
         LIMIT $limit"
    )
}

pub fn merge_symmetric_connections(
    primary: Vec<String>,
    inbound: Vec<String>,
    limit: usize,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in primary.into_iter().chain(inbound) {
        if out.len() >= limit {
            break;
        }
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

pub async fn traverse_symmetric_inbound(
    graph: &Graph,
    start: &str,
    namespaces: &[String],
    temporal: &TemporalQuery,
    limit: i64,
) -> Result<Vec<String>> {
    let cypher = symmetric_inbound_cypher(&temporal.build_and_clause("connected"));
    let mut result = graph
        .execute(
            query(&cypher)
                .param("start", start)
                .param("namespaces", namespaces.to_vec())
                .param("limit", limit),
        )
        .await?;

    let mut names = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(name) = row.get::<String>("name") {
            names.push(name);
        }
    }
    Ok(names)
}

// Constrain the traversal to knowledge labels and exclude bookkeeping edges,
// and cap the result set. A bare `-[*1..depth]->(connected)` matches any
// label over any relationship type with no cap, which both leaks non-knowledge
// nodes into walks and is a latency risk on a dense graph.
pub fn traverse_cypher(depth: u32, temporal_clause: &str) -> String {
    format!(
        "MATCH (start:Concept {{name: $start}})-[rels*1..{depth}]->(connected) \
         WHERE start.namespace IN $namespaces AND connected.namespace IN $namespaces \
         AND (connected:Concept OR connected:KnowledgePatch) \
         AND none(r IN rels WHERE type(r) IN $deny_rels){temporal_clause} \
         WITH connected.name AS name \
         WITH DISTINCT name \
         RETURN name \
         LIMIT $limit"
    )
}

pub fn dedupe_names(names: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(names.len());
    for name in names {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

pub async fn traverse_temporal(
    graph: &Graph,
    start: &str,
    depth: u32,
    namespaces: &[String],
    temporal: &TemporalQuery,
    limit: i64,
) -> Result<Vec<String>> {
    let cypher = traverse_cypher(depth, &temporal.build_and_clause("connected"));
    let deny_rels: Vec<String> = WALK_DENY_RELS.iter().map(|s| (*s).to_string()).collect();
    let mut result = graph
        .execute(
            query(&cypher)
                .param("start", start)
                .param("namespaces", namespaces.to_vec())
                .param("deny_rels", deny_rels)
                .param("limit", limit),
        )
        .await?;

    let mut names = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(name) = row.get::<String>("name") {
            names.push(name);
        }
    }
    Ok(dedupe_names(names))
}

pub async fn find_pattern(graph: &Graph, pattern: &str) -> Result<Vec<String>> {
    let mut result = graph.execute(query(pattern)).await?;

    let mut output = Vec::new();
    while let Some(row) = result.next().await? {
        let row_str = format!("{row:?}");
        output.push(row_str);
    }
    Ok(output)
}

/// Expand `~` and resolve a patch file path to absolute form (against the
/// current working directory if relative). Does not require the file to exist,
/// so it is safe to call before the file is written.
pub fn absolutize_patch_path(f: &str) -> String {
    let expanded = shellexpand::tilde(f).to_string();
    let p = std::path::Path::new(&expanded);
    if p.is_absolute() {
        expanded
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p).to_string_lossy().to_string())
            .unwrap_or(expanded)
    }
}

pub async fn add_patch(
    graph: &Graph,
    name: &str,
    corrects: Option<&str>,
    file: Option<&str>,
    content: Option<&str>,
    namespace: &str,
    source: Option<&str>,
    url: Option<&str>,
    valid_at: Option<DateTime<Utc>>,
) -> Result<()> {
    // Absolutize the patch file path so the patch resolves from any CWD or
    // machine. Storing a relative/tilde path in the shared graph renders the
    // patch empty when walked from a different directory or host.
    let abs_file = file.map(absolutize_patch_path);

    // Resolve the --corrects target up front so we never create an orphaned
    // patch. Normally the target is a Concept (the patch corrects that concept).
    // As a fallback we accept another KnowledgePatch name (e.g. correcting a
    // memory/topology patch): the new patch inherits that patch's anchor
    // concepts so the correction surfaces wherever the corrected patch does.
    // If the target resolves to neither, we error instead of silently leaving
    // the patch unanchored.
    let corrects_anchors: Vec<String> = if let Some(target) = corrects {
        let ns_list = vec!["global".to_string(), namespace.to_string()];
        let mut anchors: Vec<String> = Vec::new();

        let mut concept_match = graph
            .execute(
                query(
                    "MATCH (c:Concept {name: $target})
                 WHERE c.namespace IN $namespaces
                 RETURN DISTINCT c.name AS name",
                )
                .param("target", target)
                .param("namespaces", ns_list.clone()),
            )
            .await?;
        while let Some(row) = concept_match.next().await? {
            let n: String = row.get("name").unwrap_or_default();
            if !n.is_empty() {
                anchors.push(n);
            }
        }

        if anchors.is_empty() {
            // Fallback: the target may be another KnowledgePatch.
            let mut patch_anchors = graph
                .execute(
                    query(
                        "MATCH (c:Concept)-[:HAS_PATCH|DISCUSSED_IN]->(:KnowledgePatch {name: $target})
                     WHERE c.namespace IN $namespaces
                     RETURN DISTINCT c.name AS name",
                    )
                    .param("target", target)
                    .param("namespaces", ns_list.clone()),
                )
                .await?;
            while let Some(row) = patch_anchors.next().await? {
                let n: String = row.get("name").unwrap_or_default();
                if !n.is_empty() {
                    anchors.push(n);
                }
            }
        }

        if anchors.is_empty() {
            anyhow::bail!(
                "--corrects target '{target}' matched no Concept and no anchored \
                 KnowledgePatch in namespaces {ns_list:?}; refusing to create an \
                 unanchored patch. Pass an existing concept name, or a patch name \
                 to inherit its anchors."
            );
        }
        anchors
    } else {
        Vec::new()
    };

    let mut params = vec![
        ("name", name.to_string()),
        ("namespace", namespace.to_string()),
    ];
    // MERGE on identity (name, namespace); everything else is SET so re-running
    // updates in place instead of creating duplicate empty shells.
    let mut sets = vec![
        "p.invalid_at = null".to_string(),
        "p.expired_at = null".to_string(),
    ];

    // Inline a durable copy of the body. The --file live re-read still wins at
    // render time (keeping refresh semantics), but persisting the content means
    // the patch survives the source file moving or being deleted, and makes
    // file-only patches searchable — the fulltext index covers p.content, not
    // the file on disk. Explicit --content always takes precedence.
    let inlined: Option<String> = match content {
        Some(c) => Some(c.to_string()),
        None => abs_file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok()),
    };

    if let Some(f) = &abs_file {
        params.push(("file", f.clone()));
        sets.push("p.patch_file = $file".to_string());
    }
    if let Some(c) = &inlined {
        params.push(("content", c.clone()));
        sets.push("p.content = $content".to_string());
    }
    if let Some(s) = source {
        params.push(("source", s.to_string()));
        sets.push("p.source = $source".to_string());
    }
    if let Some(u) = url {
        params.push(("url", u.to_string()));
        sets.push("p.url = $url".to_string());
    }

    let valid_at_str = valid_at.map_or_else(
        || "datetime()".to_string(),
        |dt| format!("datetime('{}')", dt.to_rfc3339()),
    );
    sets.push(format!("p.valid_at = {valid_at_str}"));

    let cypher = format!(
        "MERGE (p:KnowledgePatch {{name: $name, namespace: $namespace}})
         ON CREATE SET p.created_at = datetime()
         SET {}",
        sets.join(", ")
    );
    let mut q = query(&cypher);
    for (k, v) in &params {
        q = q.param(k, v.as_str());
    }
    graph.run(q).await?;

    if !corrects_anchors.is_empty() {
        graph
            .run(
                query(
                    "MATCH (p:KnowledgePatch {name: $patch})
                 MATCH (c:Concept)
                 WHERE c.name IN $anchors AND c.namespace IN $namespaces
                 MERGE (c)-[:HAS_PATCH]->(p)
                 MERGE (p)-[:CORRECTS]->(c)",
                )
                .param("patch", name)
                .param("anchors", corrects_anchors.clone())
                .param(
                    "namespaces",
                    vec!["global".to_string(), namespace.to_string()],
                ),
            )
            .await?;
    }

    Ok(())
}

pub async fn link_patch(
    graph: &Graph,
    patch: &str,
    concept: &str,
    namespaces: &[String],
) -> Result<()> {
    graph
        .run(
            query(
                "MATCH (c:Concept {name: $concept}), (p:KnowledgePatch {name: $patch})
             WHERE c.namespace IN $namespaces
             MERGE (c)-[:HAS_PATCH]->(p)",
            )
            .param("concept", concept)
            .param("patch", patch)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchOwner {
    pub concept: String,
    pub namespace: String,
    pub patch_count: usize,
}

pub fn namespace_rank(namespace: &str, namespaces: &[String]) -> usize {
    namespaces
        .iter()
        .position(|ns| ns == namespace)
        .unwrap_or(usize::MAX)
}

pub fn preferred_patch_owner(owners: &[PatchOwner], namespaces: &[String]) -> Option<String> {
    owners
        .iter()
        .min_by_key(|owner| {
            (
                namespace_rank(&owner.namespace, namespaces),
                owner.patch_count,
                owner.concept.as_str(),
            )
        })
        .map(|owner| owner.concept.clone())
}

pub fn patch_by_name_cypher(temporal_clause: &str) -> String {
    format!(
        "MATCH (p:KnowledgePatch {{name: $name}})
         WHERE (p.namespace IS NULL OR p.namespace IN $namespaces){temporal_clause}
         RETURN p.name AS name, p.patch_file AS file, p.content AS content,
                COALESCE(p.namespace, 'global') AS namespace, p.url AS url"
    )
}

pub fn patch_owner_cypher(temporal_clause: &str) -> String {
    format!(
        "MATCH (c:Concept)-[:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch {{name: $name}})
         WHERE c.namespace IN $namespaces AND (p.namespace IS NULL OR p.namespace IN $namespaces){temporal_clause}
         RETURN c.name AS name, c.namespace AS namespace,
                count{{ (c)-[:HAS_PATCH|DISCUSSED_IN]->(:KnowledgePatch) }} AS patch_count
         UNION
         MATCH (c:Concept)<-[:CORRECTS]-(p:KnowledgePatch {{name: $name}})
         WHERE c.namespace IN $namespaces AND (p.namespace IS NULL OR p.namespace IN $namespaces){temporal_clause}
         RETURN c.name AS name, c.namespace AS namespace,
                count{{ (c)-[:HAS_PATCH|DISCUSSED_IN]->(:KnowledgePatch) }} AS patch_count"
    )
}

pub async fn patch_by_name(
    graph: &Graph,
    patch_name: &str,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Option<Patch>> {
    let cypher = patch_by_name_cypher(&temporal.build_and_clause("p"));

    let mut result = graph
        .execute(
            query(&cypher)
                .param("name", patch_name)
                .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut found: Vec<Patch> = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        found.push(Patch {
            name,
            file: row.get("file").ok(),
            content: row.get("content").ok(),
            namespace,
            url: row.get("url").ok(),
        });
    }

    Ok(found
        .into_iter()
        .min_by_key(|patch| namespace_rank(&patch.namespace, namespaces)))
}

pub async fn concept_for_patch_name(
    graph: &Graph,
    patch_name: &str,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Option<String>> {
    let cypher = patch_owner_cypher(&temporal.build_and_clause("p"));

    let mut result = graph
        .execute(
            query(&cypher)
                .param("name", patch_name)
                .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut owners = Vec::new();
    while let Some(row) = result.next().await? {
        if let (Ok(concept), Ok(namespace)) =
            (row.get::<String>("name"), row.get::<String>("namespace"))
        {
            let patch_count = row.get::<i64>("patch_count").unwrap_or(0).max(0) as usize;
            owners.push(PatchOwner {
                concept,
                namespace,
                patch_count,
            });
        }
    }

    Ok(preferred_patch_owner(&owners, namespaces))
}

pub async fn get_patches_temporal(
    graph: &Graph,
    concept: &str,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Vec<Patch>> {
    let temporal_clause = temporal.build_and_clause("p");

    let cypher = format!(
        "MATCH (c:Concept {{name: $name}})-[:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch)
         WHERE c.namespace IN $namespaces AND (p.namespace IS NULL OR p.namespace IN $namespaces){temporal_clause}
         RETURN p.name AS name, p.patch_file AS file, p.content AS content,
                COALESCE(p.namespace, 'global') AS namespace, p.url AS url,
                p.invalid_at AS invalid_at, p.expired_at AS expired_at
         UNION
         MATCH (c:Concept {{name: $name}})<-[:CORRECTS]-(p:KnowledgePatch)
         WHERE c.namespace IN $namespaces AND (p.namespace IS NULL OR p.namespace IN $namespaces){temporal_clause}
         RETURN p.name AS name, p.patch_file AS file, p.content AS content,
                COALESCE(p.namespace, 'global') AS namespace, p.url AS url,
                p.invalid_at AS invalid_at, p.expired_at AS expired_at"
    );

    let mut result = graph
        .execute(
            query(&cypher)
                .param("name", concept)
                .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut patches = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let file: Option<String> = row.get("file").ok();
        let content: Option<String> = row.get("content").ok();
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let url: Option<String> = row.get("url").ok();
        patches.push(Patch {
            name,
            file,
            content,
            namespace,
            url,
        });
    }
    Ok(patches)
}

pub async fn list_patches(
    graph: &Graph,
    namespaces: &[String],
) -> Result<Vec<(String, Option<String>, Option<String>, String)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch)
             WHERE p.namespace IS NULL OR p.namespace IN $namespaces
             OPTIONAL MATCH (p)-[:CORRECTS]->(c:Concept)
             RETURN p.name AS name, p.patch_file AS file, c.name AS corrects,
                    COALESCE(p.namespace, 'global') AS namespace",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut patches = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let file: Option<String> = row.get("file").ok();
        let corrects: Option<String> = row.get("corrects").ok();
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        patches.push((name, file, corrects, namespace));
    }
    Ok(patches)
}

/// Exact-name existence check for a concept within the given namespaces.
/// Unlike `search_concepts` (a substring match), this matches `name` exactly.
pub async fn concept_exists(graph: &Graph, name: &str, namespaces: &[String]) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name}) WHERE c.namespace IN $namespaces
                 RETURN c.name AS name LIMIT 1",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;
    Ok(result.next().await?.is_some())
}

pub async fn search_concepts(
    graph: &Graph,
    term: &str,
    namespaces: &[String],
) -> Result<Vec<String>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept)
             WHERE toLower(c.name) CONTAINS toLower($term) AND c.namespace IN $namespaces
             OPTIONAL MATCH (c)-[:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch)
             RETURN c.name AS name, count(p) AS patch_count
             ORDER BY patch_count DESC, size(c.name)",
            )
            .param("term", term)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut names = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(name) = row.get::<String>("name") {
            names.push(name);
        }
    }
    Ok(names)
}

pub async fn migrate_add_global_namespace(graph: &Graph) -> Result<u64> {
    graph
        .run(query(
            "MATCH (n) WHERE n.namespace IS NULL SET n.namespace = 'global'",
        ))
        .await?;
    Ok(0)
}

pub async fn count_nodes_without_namespace(graph: &Graph) -> Result<u64> {
    let mut result = graph
        .execute(query(
            "MATCH (n) WHERE n.namespace IS NULL RETURN count(n) AS count",
        ))
        .await?;

    if let Some(row) = result.next().await? {
        let count: i64 = row.get("count").unwrap_or(0);
        return Ok(count as u64);
    }
    Ok(0)
}

pub async fn count_nodes_without_temporal(graph: &Graph) -> Result<u64> {
    let mut result = graph
        .execute(query(
            "MATCH (n)
             WHERE (n:Concept OR n:KnowledgePatch) AND n.valid_at IS NULL
             RETURN count(n) AS count",
        ))
        .await?;

    if let Some(row) = result.next().await? {
        let count: i64 = row.get("count").unwrap_or(0);
        return Ok(count as u64);
    }
    Ok(0)
}

pub async fn migrate_add_temporal_fields(graph: &Graph) -> Result<u64> {
    graph
        .run(query(
            "MATCH (n)
         WHERE (n:Concept OR n:KnowledgePatch) AND n.valid_at IS NULL
         SET n.created_at = COALESCE(n.created_at, datetime()),
             n.valid_at = datetime(),
             n.invalid_at = null,
             n.expired_at = null",
        ))
        .await?;

    graph
        .run(query(
            "CREATE INDEX concept_valid_at IF NOT EXISTS FOR (c:Concept) ON (c.valid_at)",
        ))
        .await?;

    graph
        .run(query(
            "CREATE INDEX concept_invalid_at IF NOT EXISTS FOR (c:Concept) ON (c.invalid_at)",
        ))
        .await?;

    graph
        .run(query(
            "CREATE INDEX patch_valid_at IF NOT EXISTS FOR (p:KnowledgePatch) ON (p.valid_at)",
        ))
        .await?;

    Ok(0)
}

pub async fn invalidate_concept(
    graph: &Graph,
    name: &str,
    namespace: &str,
    invalid_at: Option<DateTime<Utc>>,
    invalidated_by: Option<&str>,
    reason: Option<&str>,
    namespaces: &[String],
) -> Result<Option<String>> {
    let invalid_at_clause = invalid_at.map_or_else(
        || "datetime()".to_string(),
        |dt| format!("datetime('{}')", dt.to_rfc3339()),
    );

    let cypher = format!(
        "MATCH (c:Concept {{name: $name, namespace: $namespace}})
         WHERE c.invalid_at IS NULL
         SET c.invalid_at = {invalid_at_clause}
         RETURN c.name AS name, toString(c.invalid_at) AS invalid_at"
    );

    let mut result = graph
        .execute(
            query(&cypher)
                .param("name", name)
                .param("namespace", namespace),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let invalid_at_str: String = row.get("invalid_at").unwrap_or_default();

        if let Some(by_name) = invalidated_by {
            let target_exists = graph
                .execute(
                    query(
                        "MATCH (target)
                     WHERE target.name = $by_name
                       AND (target:Concept OR target:Event OR target:KnowledgePatch)
                       AND (target.namespace IN $namespaces OR target.namespace IS NULL)
                     RETURN target.name AS name
                     LIMIT 1",
                    )
                    .param("by_name", by_name)
                    .param("namespaces", namespaces.to_vec()),
                )
                .await?
                .next()
                .await?
                .is_some();

            if target_exists {
                // The attribution target is a real node — link to it so the
                // causal audit trail is traversable.
                graph
                    .run(
                        query(
                            "MATCH (c:Concept {name: $name, namespace: $namespace})
                     MATCH (target)
                     WHERE target.name = $by_name
                       AND (target:Concept OR target:Event OR target:KnowledgePatch)
                       AND (target.namespace IN $namespaces OR target.namespace IS NULL)
                     MERGE (c)-[:INVALIDATED_BY]->(target)",
                        )
                        .param("name", name)
                        .param("namespace", namespace)
                        .param("by_name", by_name)
                        .param("namespaces", namespaces.to_vec()),
                    )
                    .await?;
            } else {
                // The target is freetext that doesn't resolve to an existing
                // node. Record it as a property on the invalidated node instead
                // of minting an Event, which would otherwise surface in `walk`
                // traversals as if it were knowledge.
                graph
                    .run(
                        query(
                            "MATCH (c:Concept {name: $name, namespace: $namespace})
                     SET c.invalidated_by_name = $by_name,
                         c.invalidated_reason = $reason",
                        )
                        .param("name", name)
                        .param("namespace", namespace)
                        .param("by_name", by_name)
                        .param("reason", reason.unwrap_or("")),
                    )
                    .await?;
            }
        }

        Ok(Some(invalid_at_str))
    } else {
        Ok(None)
    }
}

pub async fn invalidate_patch(
    graph: &Graph,
    name: &str,
    namespace: &str,
    invalid_at: Option<DateTime<Utc>>,
    invalidated_by: Option<&str>,
    reason: Option<&str>,
    namespaces: &[String],
) -> Result<Option<String>> {
    let invalid_at_clause = invalid_at.map_or_else(
        || "datetime()".to_string(),
        |dt| format!("datetime('{}')", dt.to_rfc3339()),
    );

    let cypher = format!(
        "MATCH (p:KnowledgePatch {{name: $name}})
         WHERE (p.namespace IS NULL OR p.namespace = $namespace) AND p.invalid_at IS NULL
         SET p.invalid_at = {invalid_at_clause}
         RETURN p.name AS name, toString(p.invalid_at) AS invalid_at"
    );

    let mut result = graph
        .execute(
            query(&cypher)
                .param("name", name)
                .param("namespace", namespace),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let invalid_at_str: String = row.get("invalid_at").unwrap_or_default();

        if let Some(by_name) = invalidated_by {
            let target_exists = graph
                .execute(
                    query(
                        "MATCH (target)
                     WHERE target.name = $by_name
                       AND (target:Concept OR target:Event OR target:KnowledgePatch)
                       AND (target.namespace IN $namespaces OR target.namespace IS NULL)
                     RETURN target.name AS name
                     LIMIT 1",
                    )
                    .param("by_name", by_name)
                    .param("namespaces", namespaces.to_vec()),
                )
                .await?
                .next()
                .await?
                .is_some();

            if target_exists {
                graph
                    .run(
                        query(
                            "MATCH (p:KnowledgePatch {name: $name})
                     WHERE p.namespace IS NULL OR p.namespace = $namespace
                     MATCH (target)
                     WHERE target.name = $by_name
                       AND (target:Concept OR target:Event OR target:KnowledgePatch)
                       AND (target.namespace IN $namespaces OR target.namespace IS NULL)
                     MERGE (p)-[:INVALIDATED_BY]->(target)",
                        )
                        .param("name", name)
                        .param("namespace", namespace)
                        .param("by_name", by_name)
                        .param("namespaces", namespaces.to_vec()),
                    )
                    .await?;
            } else {
                // Unresolved freetext attribution: store on the patch node
                // instead of minting a walk-polluting Event (see invalidate_concept).
                graph
                    .run(
                        query(
                            "MATCH (p:KnowledgePatch {name: $name})
                     WHERE p.namespace IS NULL OR p.namespace = $namespace
                     SET p.invalidated_by_name = $by_name,
                         p.invalidated_reason = $reason",
                        )
                        .param("name", name)
                        .param("namespace", namespace)
                        .param("by_name", by_name)
                        .param("reason", reason.unwrap_or("")),
                    )
                    .await?;
            }
        }

        Ok(Some(invalid_at_str))
    } else {
        Ok(None)
    }
}

pub async fn supersede_concept(
    graph: &Graph,
    old_name: &str,
    new_name: &str,
    namespaces: &[String],
    expired_at: Option<DateTime<Utc>>,
) -> Result<bool> {
    let expired_at_clause = expired_at.map_or_else(
        || "datetime()".to_string(),
        |dt| format!("datetime('{}')", dt.to_rfc3339()),
    );

    let cypher = format!(
        "MATCH (old:Concept {{name: $old_name}}), (new:Concept {{name: $new_name}})
         WHERE old.namespace IN $namespaces AND new.namespace IN $namespaces
           AND old.expired_at IS NULL
         SET old.expired_at = {expired_at_clause}
         MERGE (new)-[:SUPERSEDES]->(old)
         RETURN old.name AS old_name, new.name AS new_name"
    );

    let mut result = graph
        .execute(
            query(&cypher)
                .param("old_name", old_name)
                .param("new_name", new_name)
                .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

pub async fn get_supersession_chain(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Vec<(String, Option<String>)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH path = (current:Concept {name: $name})-[:SUPERSEDES*0..10]->(old:Concept)
             WHERE current.namespace IN $namespaces
             UNWIND nodes(path) AS node
             WITH DISTINCT node.name AS name, node.expired_at AS exp_at
             RETURN name, toString(exp_at) AS expired_at
             ORDER BY COALESCE(exp_at, datetime('9999-12-31')) DESC",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut chain = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let expired_at: Option<String> = row.get("expired_at").ok();
        chain.push((name, expired_at));
    }
    Ok(chain)
}

pub async fn get_invalidation_chain(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Vec<InvalidationRecord>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (n {name: $name})
             WHERE n.namespace IN $namespaces
               AND (n:Concept OR n:KnowledgePatch)
             OPTIONAL MATCH (n)-[:INVALIDATED_BY]->(cause)
             RETURN n.name AS name,
                    toString(n.invalid_at) AS invalid_at,
                    cause.name AS invalidated_by,
                    cause.reason AS reason",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut records = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let invalid_at: Option<String> = row
            .get("invalid_at")
            .ok()
            .filter(|s: &String| !s.is_empty());
        let invalidated_by: Option<String> = row
            .get("invalidated_by")
            .ok()
            .filter(|s: &String| !s.is_empty());
        let reason: Option<String> = row.get("reason").ok().filter(|s: &String| !s.is_empty());

        records.push(InvalidationRecord {
            name,
            invalid_at,
            invalidated_by,
            reason,
        });
    }
    Ok(records)
}

pub async fn ensure_semantic_trigger_index(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE CONSTRAINT semantic_trigger_name IF NOT EXISTS
         FOR (t:SemanticTrigger) REQUIRE t.name IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE VECTOR INDEX semantic_trigger_embedding IF NOT EXISTS
         FOR (t:SemanticTrigger)
         ON t.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    Ok(())
}

pub async fn check_concept_duplicates(graph: &Graph) -> Result<Vec<(String, String, i64)>> {
    let mut result = graph
        .execute(query(
            "MATCH (c:Concept)
         WITH c.name AS name, c.namespace AS namespace, count(*) AS cnt
         WHERE cnt > 1
         RETURN name, namespace, cnt",
        ))
        .await?;

    let mut duplicates = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name")?;
        let namespace: String = row.get("namespace")?;
        let cnt: i64 = row.get("cnt")?;
        duplicates.push((name, namespace, cnt));
    }
    Ok(duplicates)
}

pub async fn ensure_concept_unique_constraint(graph: &Graph) -> Result<()> {
    let duplicates = check_concept_duplicates(graph).await?;
    if !duplicates.is_empty() {
        eprintln!(
            "⚠️  Found {} duplicate concept(s) - constraint not created:",
            duplicates.len()
        );
        for (name, namespace, cnt) in &duplicates {
            eprintln!("   - {namespace}:{name} ({cnt} copies)");
        }
        eprintln!("   Fix duplicates first, then retry.");
        return Ok(());
    }

    graph
        .run(query(
            "CREATE CONSTRAINT concept_name_namespace IF NOT EXISTS
         FOR (c:Concept) REQUIRE (c.name, c.namespace) IS UNIQUE",
        ))
        .await?;
    Ok(())
}

pub async fn ensure_concept_embedding_index(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE VECTOR INDEX concept_embedding IF NOT EXISTS
         FOR (c:Concept)
         ON c.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    Ok(())
}

pub async fn ensure_concept_fulltext_index(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE FULLTEXT INDEX concept_fulltext IF NOT EXISTS
         FOR (c:Concept) ON EACH [c.name, c.description]",
        ))
        .await?;
    Ok(())
}

pub async fn ensure_patch_fulltext_index(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE FULLTEXT INDEX patch_fulltext IF NOT EXISTS
         FOR (p:KnowledgePatch) ON EACH [p.name, p.content]",
        ))
        .await?;
    Ok(())
}

pub async fn check_fulltext_index_exists(graph: &Graph) -> Result<bool> {
    let mut result = graph.execute(query(
        "SHOW INDEXES YIELD name, type WHERE type = 'FULLTEXT' AND name = 'concept_fulltext' RETURN name"
    )).await?;
    Ok(result.next().await?.is_some())
}

pub async fn add_semantic_trigger(
    graph: &Graph,
    name: &str,
    description: &str,
    embedding: &[f32],
    namespace: &str,
    threshold: Option<f32>,
) -> Result<()> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    graph
        .run(
            query(
                "MERGE (t:SemanticTrigger {name: $name, namespace: $namespace})
             SET t.description = $description,
                 t.embedding = $embedding,
                 t.threshold = $threshold,
                 t.updated_at = datetime()",
            )
            .param("name", name)
            .param("description", description)
            .param("embedding", embedding_vec)
            .param("namespace", namespace)
            .param("threshold", threshold),
        )
        .await?;

    Ok(())
}

pub async fn remove_semantic_trigger(graph: &Graph, name: &str, namespace: &str) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (t:SemanticTrigger {name: $name, namespace: $namespace})
             DELETE t
             RETURN count(t) AS deleted",
            )
            .param("name", name)
            .param("namespace", namespace),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let deleted: i64 = row.get("deleted").unwrap_or(0);
        return Ok(deleted > 0);
    }
    Ok(false)
}

pub async fn list_semantic_triggers(
    graph: &Graph,
    namespaces: &[String],
) -> Result<Vec<SemanticTrigger>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (t:SemanticTrigger)
             WHERE t.namespace IN $namespaces
             RETURN t.name AS name, t.description AS description,
                    t.namespace AS namespace, t.threshold AS threshold
             ORDER BY t.name",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut triggers = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let description: String = row.get("description").unwrap_or_default();
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let threshold: Option<f32> = row.get("threshold").ok();

        triggers.push(SemanticTrigger {
            name,
            description,
            namespace,
            threshold,
            similarity: None,
        });
    }
    Ok(triggers)
}

pub async fn find_similar_triggers(
    graph: &Graph,
    embedding: &[f32],
    default_threshold: f32,
    floor_threshold: f32,
    namespaces: &[String],
) -> Result<Vec<SemanticTrigger>> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let mut result = graph
        .execute(
            query(
                "CALL db.index.vector.queryNodes('semantic_trigger_embedding', 10, $embedding)
             YIELD node, score
             WHERE node.namespace IN $namespaces
               AND score >= $floor_threshold
             RETURN node.name AS name, node.description AS description,
                    node.namespace AS namespace, node.threshold AS trigger_threshold,
                    score AS similarity
             ORDER BY score DESC",
            )
            .param("embedding", embedding_vec)
            .param("floor_threshold", f64::from(floor_threshold))
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut triggers = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let description: String = row.get("description").unwrap_or_default();
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let trigger_threshold: Option<f32> = row.get("trigger_threshold").ok();
        let similarity: f64 = row.get("similarity").unwrap_or(0.0);

        let effective_threshold = trigger_threshold.unwrap_or(default_threshold);
        if similarity as f32 >= effective_threshold {
            triggers.push(SemanticTrigger {
                name,
                description,
                namespace,
                threshold: trigger_threshold,
                similarity: Some(similarity as f32),
            });
        }
    }
    Ok(triggers)
}

pub fn related_concept_names_cypher() -> &'static str {
    "MATCH (c:Concept {name: $name})
     WHERE c.namespace IN $namespaces
     MATCH (c)-[:RELATES_TO|DEPENDS_ON|USES]-(related:Concept)
     WHERE related.namespace IN $namespaces
     RETURN DISTINCT related.name AS name
     LIMIT 10"
}

pub async fn get_related_concept_names(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Vec<String>> {
    let mut result = graph
        .execute(
            query(related_concept_names_cypher())
                .param("name", name)
                .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut names = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(name) = row.get::<String>("name") {
            names.push(name);
        }
    }
    Ok(names)
}

pub async fn find_similar_concepts(
    graph: &Graph,
    embedding: &[f32],
    threshold: f32,
    namespaces: &[String],
) -> Result<Vec<(String, f32)>> {
    find_similar_concepts_temporal(
        graph,
        embedding,
        threshold,
        namespaces,
        &TemporalQuery::default(),
    )
    .await
}

pub async fn find_similar_concepts_temporal(
    graph: &Graph,
    embedding: &[f32],
    threshold: f32,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Vec<(String, f32)>> {
    Ok(
        vector_candidates_temporal(graph, embedding, threshold, namespaces, temporal)
            .await?
            .into_iter()
            .map(|r| (r.name, r.similarity))
            .collect(),
    )
}

async fn vector_candidates_temporal(
    graph: &Graph,
    embedding: &[f32],
    threshold: f32,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Vec<SearchResult>> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();
    let temporal_clause = temporal.build_and_clause("node");

    let cypher = format!(
        "CALL db.index.vector.queryNodes('concept_embedding', 10, $embedding)
         YIELD node, score
         WHERE node.namespace IN $namespaces
           AND score >= $threshold{temporal_clause}
         RETURN node.name AS name, node.namespace AS namespace, score AS similarity
         ORDER BY score DESC"
    );

    let result = graph
        .execute(
            query(&cypher)
                .param("embedding", embedding_vec)
                .param("threshold", f64::from(threshold))
                .param("namespaces", namespaces.to_vec()),
        )
        .await;

    match result {
        Ok(mut rows) => {
            let mut concepts = Vec::new();
            while let Some(row) = rows.next().await? {
                let name: String = row.get("name").unwrap_or_default();
                let namespace: String = row.get("namespace").unwrap_or_default();
                let similarity: f64 = row.get("similarity").unwrap_or(0.0);
                concepts.push(SearchResult {
                    name,
                    namespace,
                    description: None,
                    similarity: similarity as f32,
                });
            }
            Ok(concepts)
        }
        Err(_) => Ok(Vec::new()),
    }
}

pub async fn ensure_live_source_index(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE CONSTRAINT live_source_name IF NOT EXISTS
         FOR (s:LiveSource) REQUIRE (s.name, s.namespace) IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE VECTOR INDEX live_source_embedding IF NOT EXISTS
         FOR (s:LiveSource)
         ON s.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    Ok(())
}

pub async fn add_live_source(
    graph: &Graph,
    name: &str,
    url: &str,
    source_type: &str,
    namespace: &str,
    linked_concept: Option<&str>,
    embedding: Option<&[f32]>,
) -> Result<()> {
    let embedding_vec: Vec<f64> = embedding
        .map(|e| e.iter().map(|&x| f64::from(x)).collect())
        .unwrap_or_default();

    let cypher = if embedding.is_some() {
        "MERGE (s:LiveSource {name: $name, namespace: $namespace})
         SET s.url = $url,
             s.source_type = $source_type,
             s.linked_concept = $linked_concept,
             s.embedding = $embedding,
             s.last_indexed = datetime(),
             s.created_at = COALESCE(s.created_at, datetime())"
    } else {
        "MERGE (s:LiveSource {name: $name, namespace: $namespace})
         SET s.url = $url,
             s.source_type = $source_type,
             s.linked_concept = $linked_concept,
             s.created_at = COALESCE(s.created_at, datetime())"
    };

    graph
        .run(
            query(cypher)
                .param("name", name)
                .param("url", url)
                .param("source_type", source_type)
                .param("namespace", namespace)
                .param("linked_concept", linked_concept.unwrap_or(""))
                .param("embedding", embedding_vec),
        )
        .await?;

    if let Some(concept) = linked_concept
        && !concept.is_empty()
    {
        graph.run(
                query(
                    "MATCH (c:Concept {name: $concept}), (s:LiveSource {name: $source, namespace: $namespace})
                     WHERE c.namespace IN $namespaces
                     MERGE (c)-[:HAS_LIVE_SOURCE]->(s)"
                )
                .param("concept", concept)
                .param("source", name)
                .param("namespace", namespace)
                .param("namespaces", vec!["global".to_string(), namespace.to_string()])
            ).await?;
    }

    Ok(())
}

pub async fn update_live_source_embedding(
    graph: &Graph,
    name: &str,
    namespace: &str,
    embedding: &[f32],
) -> Result<bool> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let mut result = graph
        .execute(
            query(
                "MATCH (s:LiveSource {name: $name, namespace: $namespace})
             SET s.embedding = $embedding, s.last_indexed = datetime()
             RETURN s.name AS name",
            )
            .param("name", name)
            .param("namespace", namespace)
            .param("embedding", embedding_vec),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

pub async fn get_live_source(
    graph: &Graph,
    name: &str,
    namespaces: &[String],
) -> Result<Option<LiveSource>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (s:LiveSource {name: $name})
             WHERE s.namespace IN $namespaces
             RETURN s.name AS name, s.url AS url, s.source_type AS source_type,
                    s.namespace AS namespace, s.last_indexed AS last_indexed,
                    s.linked_concept AS linked_concept",
            )
            .param("name", name)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let url: String = row.get("url").unwrap_or_default();
        let source_type: String = row.get("source_type").unwrap_or_else(|_| "url".to_string());
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let last_indexed: Option<String> = row.get("last_indexed").ok();
        let linked_concept: Option<String> = row
            .get("linked_concept")
            .ok()
            .filter(|s: &String| !s.is_empty());

        Ok(Some(LiveSource {
            name,
            url,
            source_type,
            namespace,
            last_indexed,
            linked_concept,
        }))
    } else {
        Ok(None)
    }
}

pub async fn list_live_sources(graph: &Graph, namespaces: &[String]) -> Result<Vec<LiveSource>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (s:LiveSource)
             WHERE s.namespace IN $namespaces
             RETURN s.name AS name, s.url AS url, s.source_type AS source_type,
                    s.namespace AS namespace, s.last_indexed AS last_indexed,
                    s.linked_concept AS linked_concept
             ORDER BY s.name",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut sources = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let url: String = row.get("url").unwrap_or_default();
        let source_type: String = row.get("source_type").unwrap_or_else(|_| "url".to_string());
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let last_indexed: Option<String> = row.get("last_indexed").ok();
        let linked_concept: Option<String> = row
            .get("linked_concept")
            .ok()
            .filter(|s: &String| !s.is_empty());

        sources.push(LiveSource {
            name,
            url,
            source_type,
            namespace,
            last_indexed,
            linked_concept,
        });
    }
    Ok(sources)
}

pub async fn remove_live_source(graph: &Graph, name: &str, namespace: &str) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (s:LiveSource {name: $name, namespace: $namespace})
             DETACH DELETE s
             RETURN count(s) AS deleted",
            )
            .param("name", name)
            .param("namespace", namespace),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let deleted: i64 = row.get("deleted").unwrap_or(0);
        return Ok(deleted > 0);
    }
    Ok(false)
}

pub async fn find_similar_live_sources(
    graph: &Graph,
    embedding: &[f32],
    threshold: f32,
    namespaces: &[String],
    limit: usize,
) -> Result<Vec<(LiveSource, f32)>> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let result = graph
        .execute(
            query(
                "CALL db.index.vector.queryNodes('live_source_embedding', $limit, $embedding)
             YIELD node, score
             WHERE node.namespace IN $namespaces
               AND score >= $threshold
             RETURN node.name AS name, node.url AS url, node.source_type AS source_type,
                    node.namespace AS namespace, node.last_indexed AS last_indexed,
                    node.linked_concept AS linked_concept, score AS similarity
             ORDER BY score DESC",
            )
            .param("embedding", embedding_vec)
            .param("threshold", f64::from(threshold))
            .param("namespaces", namespaces.to_vec())
            .param("limit", limit as i64),
        )
        .await;

    match result {
        Ok(mut rows) => {
            let mut sources = Vec::new();
            while let Some(row) = rows.next().await? {
                let name: String = row.get("name").unwrap_or_default();
                let url: String = row.get("url").unwrap_or_default();
                let source_type: String =
                    row.get("source_type").unwrap_or_else(|_| "url".to_string());
                let namespace: String = row
                    .get("namespace")
                    .unwrap_or_else(|_| "global".to_string());
                let last_indexed: Option<String> = row.get("last_indexed").ok();
                let linked_concept: Option<String> = row
                    .get("linked_concept")
                    .ok()
                    .filter(|s: &String| !s.is_empty());
                let similarity: f64 = row.get("similarity").unwrap_or(0.0);

                sources.push((
                    LiveSource {
                        name,
                        url,
                        source_type,
                        namespace,
                        last_indexed,
                        linked_concept,
                    },
                    similarity as f32,
                ));
            }
            Ok(sources)
        }
        Err(_) => Ok(Vec::new()),
    }
}

pub async fn get_live_sources_for_concept(
    graph: &Graph,
    concept: &str,
    namespaces: &[String],
) -> Result<Vec<LiveSource>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $concept})-[:HAS_LIVE_SOURCE]->(s:LiveSource)
             WHERE c.namespace IN $namespaces
             RETURN s.name AS name, s.url AS url, s.source_type AS source_type,
                    s.namespace AS namespace, s.last_indexed AS last_indexed,
                    s.linked_concept AS linked_concept",
            )
            .param("concept", concept)
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut sources = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let url: String = row.get("url").unwrap_or_default();
        let source_type: String = row.get("source_type").unwrap_or_else(|_| "url".to_string());
        let namespace: String = row
            .get("namespace")
            .unwrap_or_else(|_| "global".to_string());
        let last_indexed: Option<String> = row.get("last_indexed").ok();
        let linked_concept: Option<String> = row
            .get("linked_concept")
            .ok()
            .filter(|s: &String| !s.is_empty());

        sources.push(LiveSource {
            name,
            url,
            source_type,
            namespace,
            last_indexed,
            linked_concept,
        });
    }
    Ok(sources)
}

#[derive(Debug, Clone)]
pub struct MoveResult {
    pub concept_moved: bool,
    pub patches_moved: i64,
    pub old_namespace: String,
    pub new_namespace: String,
}

/// Relocate a patch to another namespace. Mirrors `move_concept` so a
/// mis-scoped patch can be fixed in place instead of invalidate-and-recreate
/// (which litters the graph with bookkeeping). Returns the old namespace on
/// success, or `None` if no matching patch is found or it is already there.
/// Patches created before namespacing may have a NULL namespace; those are
/// treated as belonging to `global`.
pub async fn move_patch(graph: &Graph, name: &str, to_namespace: &str) -> Result<Option<String>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch {name: $name})
                 WHERE coalesce(p.namespace, 'global') <> $to_namespace
                 RETURN coalesce(p.namespace, 'global') AS old_namespace",
            )
            .param("name", name)
            .param("to_namespace", to_namespace),
        )
        .await?;

    let old_namespace: String = match result.next().await? {
        Some(row) => row.get("old_namespace").unwrap_or_default(),
        None => return Ok(None),
    };

    graph
        .run(
            query(
                "MATCH (p:KnowledgePatch {name: $name})
                 SET p.namespace = $to_namespace",
            )
            .param("name", name)
            .param("to_namespace", to_namespace),
        )
        .await?;

    Ok(Some(old_namespace))
}

pub async fn move_concept(
    graph: &Graph,
    name: &str,
    to_namespace: &str,
    include_patches: bool,
) -> Result<Option<MoveResult>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {name: $name})
             WHERE c.namespace <> $to_namespace
             RETURN c.namespace AS old_namespace",
            )
            .param("name", name)
            .param("to_namespace", to_namespace),
        )
        .await?;

    let old_namespace: String = match result.next().await? {
        Some(row) => row.get("old_namespace").unwrap_or_default(),
        None => return Ok(None),
    };

    graph
        .run(
            query(
                "MATCH (c:Concept {name: $name})
             SET c.namespace = $to_namespace",
            )
            .param("name", name)
            .param("to_namespace", to_namespace),
        )
        .await?;

    let patches_moved = if include_patches {
        // HAS_PATCH is 1:1 (a concept owns its patch), so it always follows the
        // concept. DISCUSSED_IN is many-concepts -> one transcript patch, so a
        // shared patch must only move when NO other concept still references it
        // in the old namespace — otherwise moving it would strand those
        // concepts' reachability.
        let mut patch_result = graph.execute(
            query(
                "MATCH (c:Concept {name: $name, namespace: $to_namespace})-[r:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch)
                 WHERE p.namespace = $old_namespace
                   AND (type(r) = 'HAS_PATCH'
                        OR NOT EXISTS {
                             MATCH (other:Concept)-[:HAS_PATCH|DISCUSSED_IN]->(p)
                             WHERE other.namespace = $old_namespace AND other.name <> $name
                        })
                 SET p.namespace = $to_namespace
                 RETURN count(DISTINCT p) AS moved"
            )
            .param("name", name)
            .param("to_namespace", to_namespace)
            .param("old_namespace", old_namespace.clone())
        ).await?;

        patch_result
            .next()
            .await?
            .map_or(0, |r| r.get::<i64>("moved").unwrap_or(0))
    } else {
        0
    };

    Ok(Some(MoveResult {
        concept_moved: true,
        patches_moved,
        old_namespace,
        new_namespace: to_namespace.to_string(),
    }))
}

pub async fn move_concepts_by_prefix(
    graph: &Graph,
    prefix: &str,
    from_namespace: &str,
    to_namespace: &str,
    include_patches: bool,
) -> Result<(i64, i64)> {
    let pattern = format!("(?i)^{}[-_:].*", regex::escape(prefix));

    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {namespace: $from_namespace})
             WHERE c.name =~ $pattern
             SET c.namespace = $to_namespace
             RETURN count(c) AS moved",
            )
            .param("from_namespace", from_namespace)
            .param("to_namespace", to_namespace)
            .param("pattern", pattern.clone()),
        )
        .await?;

    let concepts_moved: i64 = result
        .next()
        .await?
        .map_or(0, |r| r.get("moved").unwrap_or(0));

    let patches_moved = if include_patches {
        // HAS_PATCH (1:1) always follows its concept. A shared DISCUSSED_IN
        // transcript patch moves only when no concept LEFT BEHIND in the old
        // namespace still references it — i.e. no non-matching concept holds
        // it (all prefix-matching concepts moved together above).
        let mut patch_result = graph.execute(
            query(
                "MATCH (c:Concept {namespace: $to_namespace})-[r:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch)
                 WHERE c.name =~ $pattern AND p.namespace = $from_namespace
                   AND (type(r) = 'HAS_PATCH'
                        OR NOT EXISTS {
                             MATCH (other:Concept {namespace: $from_namespace})-[:HAS_PATCH|DISCUSSED_IN]->(p)
                        })
                 SET p.namespace = $to_namespace
                 RETURN count(DISTINCT p) AS moved"
            )
            .param("from_namespace", from_namespace)
            .param("to_namespace", to_namespace)
            .param("pattern", pattern.clone())
        ).await?;

        patch_result
            .next()
            .await?
            .map_or(0, |r| r.get::<i64>("moved").unwrap_or(0))
    } else {
        0
    };

    Ok((concepts_moved, patches_moved))
}

pub async fn list_concepts_by_prefix(
    graph: &Graph,
    prefix: &str,
    namespace: &str,
) -> Result<Vec<String>> {
    let pattern = format!("(?i)^{}[-_:].*", regex::escape(prefix));

    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept {namespace: $namespace})
             WHERE c.name =~ $pattern
             RETURN c.name AS name
             ORDER BY c.name",
            )
            .param("namespace", namespace)
            .param("pattern", pattern),
        )
        .await?;

    let mut names = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(name) = row.get::<String>("name") {
            names.push(name);
        }
    }

    Ok(names)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchResult {
    pub name: String,
    pub namespace: String,
    pub description: Option<String>,
    pub similarity: f32,
}

pub async fn search_concepts_semantic(
    graph: &Graph,
    embedding: &[f32],
    limit: usize,
    threshold: f32,
    namespaces: &[String],
) -> Result<Vec<SearchResult>> {
    let embedding_vec: Vec<f64> = embedding.iter().map(|&x| f64::from(x)).collect();

    let result = graph
        .execute(
            query(
                "CALL db.index.vector.queryNodes('concept_embedding', $limit, $embedding)
             YIELD node, score
             WHERE node.namespace IN $namespaces
               AND score >= $threshold
               AND (node.invalid_at IS NULL OR node.invalid_at > datetime())
               AND (node.expired_at IS NULL OR node.expired_at > datetime())
             RETURN node.name AS name, node.namespace AS namespace,
                    node.description AS description, score AS similarity
             ORDER BY score DESC",
            )
            .param("embedding", embedding_vec)
            .param("limit", limit as i64)
            .param("threshold", f64::from(threshold))
            .param("namespaces", namespaces.to_vec()),
        )
        .await;

    match result {
        Ok(mut rows) => {
            let mut results = Vec::new();
            while let Some(row) = rows.next().await? {
                let name: String = row.get("name").unwrap_or_default();
                let namespace: String = row.get("namespace").unwrap_or_default();
                let description: Option<String> = row
                    .get("description")
                    .ok()
                    .filter(|s: &String| !s.is_empty());
                let similarity: f64 = row.get("similarity").unwrap_or(0.0);
                results.push(SearchResult {
                    name,
                    namespace,
                    description,
                    similarity: similarity as f32,
                });
            }
            Ok(results)
        }
        Err(_) => Ok(Vec::new()),
    }
}

fn sanitize_lucene_query(input: &str) -> String {
    let special = [
        '+', '-', '&', '|', '!', '(', ')', '{', '}', '[', ']', '^', '"', '~', '*', '?', ':', '\\',
        '/',
    ];
    let mut out = String::with_capacity(input.len() * 2);
    for ch in input.chars() {
        if special.contains(&ch) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn build_fulltext_query(input: &str) -> String {
    let sanitized = sanitize_lucene_query(input);
    let terms: Vec<&str> = sanitized.split_whitespace().collect();
    if terms.len() == 1 {
        let t = &terms[0];
        format!("name:{t}^3 OR description:{t} OR name:{t}~")
    } else {
        let phrase = terms.join(" ");
        let boosted: Vec<String> = terms
            .iter()
            .map(|t| format!("name:{t}^3 OR description:{t}"))
            .collect();
        format!("\"{}\"^5 OR {}", phrase, boosted.join(" OR "))
    }
}

fn concept_fulltext_cypher() -> &'static str {
    "CALL db.index.fulltext.queryNodes('concept_fulltext', $query)
     YIELD node, score
     WHERE node.namespace IN $namespaces
       AND (node.invalid_at IS NULL OR node.invalid_at > datetime())
       AND (node.expired_at IS NULL OR node.expired_at > datetime())
     RETURN node.name AS name, node.namespace AS namespace,
            node.description AS description, score AS similarity
     ORDER BY score DESC
     LIMIT $limit"
}

pub async fn search_concepts_fulltext(
    graph: &Graph,
    query_text: &str,
    limit: usize,
    namespaces: &[String],
) -> Result<Vec<SearchResult>> {
    let ft_query = build_fulltext_query(query_text);

    let result = graph
        .execute(
            query(concept_fulltext_cypher())
                .param("query", ft_query)
                .param("limit", limit as i64)
                .param("namespaces", namespaces.to_vec()),
        )
        .await;

    match result {
        Ok(mut rows) => {
            let mut results = Vec::new();
            while let Some(row) = rows.next().await? {
                let name: String = row.get("name").unwrap_or_default();
                let namespace: String = row.get("namespace").unwrap_or_default();
                let description: Option<String> = row
                    .get("description")
                    .ok()
                    .filter(|s: &String| !s.is_empty());
                let similarity: f64 = row.get("similarity").unwrap_or(0.0);
                results.push(SearchResult {
                    name,
                    namespace,
                    description,
                    similarity: similarity as f32,
                });
            }
            Ok(results)
        }
        Err(_) => Ok(Vec::new()),
    }
}

pub fn patch_fulltext_cypher(temporal_clause: &str) -> String {
    format!(
        "CALL db.index.fulltext.queryNodes('patch_fulltext', $query)
     YIELD node, score
     WHERE (node.namespace IS NULL OR node.namespace IN $namespaces){temporal_clause}
     RETURN node.name AS name, COALESCE(node.namespace, 'global') AS namespace,
            score AS similarity
     ORDER BY score DESC
     LIMIT $limit"
    )
}

pub async fn search_patches_fulltext(
    graph: &Graph,
    query_text: &str,
    limit: usize,
    namespaces: &[String],
    temporal: &TemporalQuery,
) -> Result<Vec<SearchResult>> {
    let cypher = patch_fulltext_cypher(&temporal.build_and_clause("node"));
    let ft_query = build_fulltext_query(query_text);

    let result = graph
        .execute(
            query(&cypher)
                .param("query", ft_query)
                .param("limit", limit as i64)
                .param("namespaces", namespaces.to_vec()),
        )
        .await;

    match result {
        Ok(mut rows) => {
            let mut results = Vec::new();
            while let Some(row) = rows.next().await? {
                let name: String = row.get("name").unwrap_or_default();
                let namespace: String = row
                    .get("namespace")
                    .unwrap_or_else(|_| "global".to_string());
                let similarity: f64 = row.get("similarity").unwrap_or(0.0);
                results.push(SearchResult {
                    name,
                    namespace,
                    description: None,
                    similarity: similarity as f32,
                });
            }
            Ok(results)
        }
        Err(_) => Ok(Vec::new()),
    }
}

pub struct HybridSearchConfig {
    pub alpha: f32,
    pub k: f32,
    pub vector_limit: usize,
    pub fulltext_limit: usize,
    pub vector_threshold: f32,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            alpha: 0.4,
            k: 60.0,
            vector_limit: 20,
            fulltext_limit: 20,
            vector_threshold: 0.3,
        }
    }
}

fn reciprocal_rank_fusion(
    query_text: &str,
    keyword_results: &[SearchResult],
    vector_results: &[SearchResult],
    alpha: f32,
    k: f32,
) -> Vec<SearchResult> {
    let mut scores: HashMap<(String, String), (f32, Option<String>)> = HashMap::new();

    for (rank, r) in keyword_results.iter().enumerate() {
        let key = (r.name.clone(), r.namespace.clone());
        let rrf_score = alpha / (k + (rank + 1) as f32);
        let entry = scores.entry(key).or_insert((0.0, r.description.clone()));
        entry.0 += rrf_score;
    }

    for (rank, r) in vector_results.iter().enumerate() {
        let key = (r.name.clone(), r.namespace.clone());
        let rrf_score = (1.0 - alpha) / (k + (rank + 1) as f32);
        let entry = scores.entry(key).or_insert((0.0, r.description.clone()));
        entry.0 += rrf_score;
        if entry.1.is_none() {
            entry.1 = r.description.clone();
        }
    }

    // Raw RRF scores are compressed into [0, 1/(k+1)] because the formula only
    // uses rank position, not match magnitude. A perfect hit (rank #1 in both
    // lists) tops out near 0.0164 with default k, which sits in the same band as
    // semantic noise and reads as a miss to any absolute-threshold consumer.
    // Multiplying by (k+1) rescales to [0,1]: rank-#1-in-both -> 1.0,
    // keyword-only-#1 -> alpha, vector-only-#1 -> (1 - alpha).
    let norm = k + 1.0;
    let query_norm = query_text.trim().to_lowercase();

    let mut fused: Vec<SearchResult> = scores
        .into_iter()
        .map(|((name, namespace), (score, desc))| {
            // An exact (case-insensitive) name match must dominate regardless of
            // where the embedding model happened to rank it among semantic noise.
            let similarity = if name.trim().to_lowercase() == query_norm {
                1.0
            } else {
                (score * norm).min(1.0)
            };
            SearchResult {
                name,
                namespace,
                description: desc,
                similarity,
            }
        })
        .collect();
    fused.sort_by(|a, b| {
        b.similarity
            .partial_cmp(&a.similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    fused
}

pub async fn search_hybrid(
    graph: &Graph,
    query_text: &str,
    embedding: &[f32],
    limit: usize,
    namespaces: &[String],
    config: &HybridSearchConfig,
) -> Result<Vec<SearchResult>> {
    let ft_results =
        search_concepts_fulltext(graph, query_text, config.fulltext_limit, namespaces).await?;
    let vec_results = search_concepts_semantic(
        graph,
        embedding,
        config.vector_limit,
        config.vector_threshold,
        namespaces,
    )
    .await?;
    let mut fused = reciprocal_rank_fusion(
        query_text,
        &ft_results,
        &vec_results,
        config.alpha,
        config.k,
    );
    fused.truncate(limit);
    Ok(fused)
}

pub async fn search_hybrid_temporal(
    graph: &Graph,
    query_text: &str,
    embedding: &[f32],
    namespaces: &[String],
    temporal: &TemporalQuery,
    config: &HybridSearchConfig,
) -> Result<Vec<HybridCandidate>> {
    let ft_results =
        search_concepts_fulltext(graph, query_text, config.fulltext_limit, namespaces).await?;
    let vec_results = vector_candidates_temporal(
        graph,
        embedding,
        config.vector_threshold,
        namespaces,
        temporal,
    )
    .await
    .unwrap_or_default();

    let cosine: HashMap<(&str, &str), f32> = vec_results
        .iter()
        .map(|r| ((r.name.as_str(), r.namespace.as_str()), r.similarity))
        .collect();
    let keyword: HashSet<(&str, &str)> = ft_results
        .iter()
        .map(|r| (r.name.as_str(), r.namespace.as_str()))
        .collect();

    let fused = reciprocal_rank_fusion(
        query_text,
        &ft_results,
        &vec_results,
        config.alpha,
        config.k,
    );
    Ok(fused
        .into_iter()
        .map(|r| HybridCandidate {
            cosine: cosine
                .get(&(r.name.as_str(), r.namespace.as_str()))
                .copied(),
            keyword: keyword.contains(&(r.name.as_str(), r.namespace.as_str())),
            name: r.name,
            fused: r.similarity,
        })
        .collect())
}

#[derive(Debug, Clone, PartialEq)]
pub struct HybridCandidate {
    pub name: String,
    pub fused: f32,
    pub cosine: Option<f32>,
    pub keyword: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct EntryGate {
    pub min_cosine: f32,
    pub min_cosine_with_keyword: f32,
}

impl EntryGate {
    pub fn floor_for(&self, candidate: &HybridCandidate) -> f32 {
        if candidate.keyword {
            self.min_cosine_with_keyword.min(self.min_cosine)
        } else {
            self.min_cosine
        }
    }

    pub fn margin_for(&self, candidate: &HybridCandidate) -> Option<f32> {
        candidate.cosine.map(|s| s - self.floor_for(candidate))
    }

    fn admits(&self, candidate: &HybridCandidate, query_norm: &str) -> bool {
        if candidate.name.trim().to_lowercase() == query_norm {
            return true;
        }
        candidate
            .cosine
            .is_some_and(|s| s >= self.floor_for(candidate))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FulltextEntry {
    pub name: String,
    pub score: f32,
    pub commit: bool,
}

pub const FULLTEXT_COMMIT_SCORE: f32 = 50.0;

fn query_terms(query_text: &str) -> Vec<String> {
    query_text
        .split(|c: char| c.is_whitespace() || c == '-')
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

pub fn fulltext_entry(query_text: &str, matches: &[SearchResult]) -> Option<FulltextEntry> {
    let query_terms = query_terms(query_text);
    let term_hits = |name: &str| {
        let name_lower = name.to_lowercase();
        query_terms
            .iter()
            .filter(|t| name_lower.contains(t.as_str()))
            .count()
    };
    let best = matches
        .iter()
        .find(|r| term_hits(&r.name) > query_terms.len() / 2)?;
    let commit =
        term_hits(&best.name) == query_terms.len() || best.similarity >= FULLTEXT_COMMIT_SCORE;
    Some(FulltextEntry {
        name: best.name.clone(),
        score: best.similarity,
        commit,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExtractedConcept {
    Known(String),
    Gap,
}

pub fn patch_fulltext_entry(query_text: &str, matches: &[SearchResult]) -> Option<FulltextEntry> {
    fulltext_entry(query_text, matches).filter(|e| e.commit)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PatchRole {
    Entry,
    Additional,
}

pub fn query_anchors_patch_name(query_text: &str, name: &str) -> bool {
    let terms = query_terms(query_text);
    if terms.is_empty() {
        return false;
    }
    let name = name.to_lowercase();
    let Some(head) = name
        .split(|c: char| c.is_whitespace() || c == '-')
        .find(|t| !t.is_empty())
    else {
        return false;
    };
    terms.iter().any(|t| t == head) && terms.iter().all(|t| name.contains(t.as_str()))
}

pub fn patch_fulltext_surface(
    query_text: &str,
    matches: &[SearchResult],
    shown: &[String],
    gap: bool,
) -> Option<(FulltextEntry, PatchRole)> {
    let best = patch_fulltext_entry(query_text, matches)?;
    if shown.iter().any(|name| name == &best.name) {
        return None;
    }
    if gap {
        return Some((best, PatchRole::Entry));
    }
    if query_anchors_patch_name(query_text, &best.name)
        && matches
            .iter()
            .filter(|m| query_anchors_patch_name(query_text, &m.name))
            .count()
            == 1
    {
        Some((best, PatchRole::Additional))
    } else {
        None
    }
}

pub fn classify_extracted_concept(
    term: &str,
    substring_hits: &[String],
    fulltext_hits: &[SearchResult],
) -> ExtractedConcept {
    if let Some(best) = substring_hits.first() {
        return ExtractedConcept::Known(best.clone());
    }
    match fulltext_entry(term, fulltext_hits).filter(|e| e.commit) {
        Some(entry) => ExtractedConcept::Known(entry.name),
        None => ExtractedConcept::Gap,
    }
}

pub fn entry_rejection_note(query: &str, closest: &HybridCandidate, gate: EntryGate) -> String {
    let support = if closest.keyword { ", keyword" } else { "" };
    format!(
        "(hybrid: no confident match for '{query}'; closest '{}' [cos: {:.3} < {:.3}{support}])",
        closest.name,
        closest.cosine.unwrap_or(0.0),
        gate.floor_for(closest),
    )
}

pub fn confident_entries<'a>(
    candidates: &'a [HybridCandidate],
    query_text: &str,
    gate: EntryGate,
    fanout: usize,
) -> Vec<&'a HybridCandidate> {
    let query_norm = query_text.trim().to_lowercase();
    candidates
        .iter()
        .filter(|c| gate.admits(c, &query_norm))
        .take(fanout)
        .collect()
}

pub fn closest_candidate<'a>(
    candidates: &'a [HybridCandidate],
    gate: EntryGate,
) -> Option<&'a HybridCandidate> {
    candidates
        .iter()
        .filter_map(|c| gate.margin_for(c).map(|m| (c, m)))
        .fold(None, |best, (c, m)| match best {
            Some((_, best_margin)) if best_margin >= m => best,
            _ => Some((c, m)),
        })
        .map(|(c, _)| c)
}

pub async fn find_orphaned_concepts(
    graph: &Graph,
    namespaces: &[String],
) -> Result<Vec<(String, String)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (c:Concept)
             WHERE c.namespace IN $namespaces
             AND NOT (c)-[]-()
             RETURN c.name AS name, c.namespace AS namespace
             ORDER BY c.name",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut orphans = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let namespace: String = row.get("namespace").unwrap_or_default();
        orphans.push((name, namespace));
    }
    Ok(orphans)
}

pub async fn count_concepts_by_namespace(graph: &Graph) -> Result<Vec<(String, i64)>> {
    let mut result = graph
        .execute(query(
            "MATCH (c:Concept)
             RETURN c.namespace AS namespace, count(c) AS count
             ORDER BY count DESC",
        ))
        .await?;

    let mut counts = Vec::new();
    while let Some(row) = result.next().await? {
        let namespace: String = row.get("namespace").unwrap_or_default();
        let count: i64 = row.get("count").unwrap_or(0);
        counts.push((namespace, count));
    }
    Ok(counts)
}

pub async fn find_patches_with_files(
    graph: &Graph,
    namespaces: &[String],
) -> Result<Vec<(String, String, String)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch)
             WHERE (p.namespace IS NULL OR p.namespace IN $namespaces)
               AND p.patch_file IS NOT NULL AND p.patch_file <> ''
             RETURN p.name AS name, COALESCE(p.namespace, 'global') AS namespace,
                    p.patch_file AS file_path",
            )
            .param("namespaces", namespaces.to_vec()),
        )
        .await?;

    let mut patches = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let namespace: String = row.get("namespace").unwrap_or_default();
        let file_path: String = row.get("file_path").unwrap_or_default();
        patches.push((name, namespace, file_path));
    }
    Ok(patches)
}

pub async fn clear_patch_file_reference(
    graph: &Graph,
    patch_name: &str,
    namespace: &str,
) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch {name: $name})
             WHERE p.namespace IS NULL OR p.namespace = $namespace
             REMOVE p.patch_file
             RETURN p.name AS name",
            )
            .param("name", patch_name)
            .param("namespace", namespace),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

/// Every KnowledgePatch across all namespaces, with its file ref and whether it
/// already has inline content. Used by `c0 backfill patch-content` to find
/// patches that render empty (no content + missing/relative patch_file).
pub async fn find_all_patches(
    graph: &Graph,
) -> Result<Vec<(String, String, Option<String>, bool)>> {
    let mut result = graph
        .execute(query(
            "MATCH (p:KnowledgePatch)
             RETURN p.name AS name, COALESCE(p.namespace, 'global') AS namespace,
                    p.patch_file AS file,
                    (p.content IS NOT NULL AND p.content <> '') AS has_content",
        ))
        .await?;

    let mut out = Vec::new();
    while let Some(row) = result.next().await? {
        let name: String = row.get("name").unwrap_or_default();
        let namespace: String = row.get("namespace").unwrap_or_default();
        let file: Option<String> = row.get("file").unwrap_or(None);
        let has_content: bool = row.get("has_content").unwrap_or(false);
        out.push((name, namespace, file, has_content));
    }
    Ok(out)
}

/// Inline a patch's content into the graph and normalize its file ref to an
/// absolute path, making it readable from any machine (the graph is shared but
/// patch files are stored on individual hosts).
pub async fn set_patch_content(
    graph: &Graph,
    name: &str,
    namespace: &str,
    content: &str,
    abs_file: &str,
) -> Result<bool> {
    let mut result = graph
        .execute(
            query(
                "MATCH (p:KnowledgePatch {name: $name})
             WHERE COALESCE(p.namespace, 'global') = $namespace
             SET p.content = $content, p.patch_file = $file
             RETURN p.name AS name",
            )
            .param("name", name)
            .param("namespace", namespace)
            .param("content", content)
            .param("file", abs_file),
        )
        .await?;

    Ok(result.next().await?.is_some())
}

pub async fn export_nodes_by_label(
    graph: &Graph,
    label: &str,
    namespace_filter: Option<&[String]>,
    no_embeddings: bool,
) -> Result<Vec<serde_json::Value>> {
    let cypher = if namespace_filter.is_some() {
        format!(
            "MATCH (n:{label})
             WHERE n.namespace IN $namespaces
             RETURN n, labels(n) AS labels"
        )
    } else {
        format!(
            "MATCH (n:{label})
             RETURN n, labels(n) AS labels"
        )
    };

    let ns = namespace_filter.map(|ns| ns.to_vec()).unwrap_or_default();

    let mut result = graph
        .execute(query(&cypher).param("namespaces", ns))
        .await?;

    let mut nodes = Vec::new();
    while let Some(row) = result.next().await? {
        let node: neo4rs::Node = row.get("n")?;
        let labels: Vec<String> = row.get("labels").unwrap_or_default();

        let mut props = serde_json::Map::new();
        for key in node.keys() {
            if no_embeddings && key == "embedding" {
                continue;
            }
            if let Ok(val) = node.get::<String>(key) {
                props.insert(key.to_string(), serde_json::Value::String(val));
            } else if let Ok(val) = node.get::<i64>(key) {
                props.insert(key.to_string(), serde_json::json!(val));
            } else if let Ok(val) = node.get::<f64>(key) {
                props.insert(key.to_string(), serde_json::json!(val));
            } else if let Ok(val) = node.get::<bool>(key) {
                props.insert(key.to_string(), serde_json::json!(val));
            } else if let Ok(val) = node.get::<Vec<f64>>(key) {
                props.insert(key.to_string(), serde_json::json!(val));
            }
        }

        nodes.push(serde_json::json!({
            "labels": labels,
            "properties": props,
        }));
    }
    Ok(nodes)
}

pub async fn export_all_relationships(
    graph: &Graph,
    namespace_filter: Option<&[String]>,
) -> Result<Vec<serde_json::Value>> {
    let cypher = if namespace_filter.is_some() {
        "MATCH (a)-[r]->(b)
         WHERE (a.namespace IS NULL OR a.namespace IN $namespaces)
           AND (b.namespace IS NULL OR b.namespace IN $namespaces)
         RETURN COALESCE(a.name, a.id, a.gid) AS start_name,
                labels(a) AS start_labels,
                type(r) AS rel_type,
                COALESCE(b.name, b.id, b.gid) AS end_name,
                labels(b) AS end_labels"
    } else {
        "MATCH (a)-[r]->(b)
         RETURN COALESCE(a.name, a.id, a.gid) AS start_name,
                labels(a) AS start_labels,
                type(r) AS rel_type,
                COALESCE(b.name, b.id, b.gid) AS end_name,
                labels(b) AS end_labels"
    };

    let ns = namespace_filter.map(|ns| ns.to_vec()).unwrap_or_default();

    let mut result = graph.execute(query(cypher).param("namespaces", ns)).await?;

    let mut rels = Vec::new();
    while let Some(row) = result.next().await? {
        let start_name: String = row.get("start_name").unwrap_or_default();
        let start_labels: Vec<String> = row.get("start_labels").unwrap_or_default();
        let rel_type: String = row.get("rel_type").unwrap_or_default();
        let end_name: String = row.get("end_name").unwrap_or_default();
        let end_labels: Vec<String> = row.get("end_labels").unwrap_or_default();

        rels.push(serde_json::json!({
            "start_name": start_name,
            "start_labels": start_labels,
            "rel_type": rel_type,
            "end_name": end_name,
            "end_labels": end_labels,
        }));
    }
    Ok(rels)
}

pub const C0_AGENT_PROMPT_SIGNATURES: &[&str] = &[
    "You are a knowledge curator.",
    "You are the c0 knowledge curator.",
    "Extract 1-3 specific technology concepts from this prompt",
    "# c0 Reflector Daemon",
];

#[cfg(feature = "sessions")]
pub fn is_c0_agent_prompt(first_prompt: &str) -> bool {
    let trimmed = first_prompt.trim_start();
    C0_AGENT_PROMPT_SIGNATURES
        .iter()
        .any(|sig| trimmed.starts_with(sig))
}

fn agent_prompt_signatures() -> Vec<&'static str> {
    C0_AGENT_PROMPT_SIGNATURES.to_vec()
}

#[cfg(feature = "sessions")]
fn session_vector_candidate_k(limit: usize) -> i64 {
    limit.saturating_mul(500).clamp(5_000, 10_000) as i64
}

#[cfg(feature = "sessions")]
pub async fn add_session(
    graph: &Graph,
    session: &Session,
    embedding: Option<&[f32]>,
) -> Result<()> {
    let embedding_vec: Option<Vec<f64>> =
        embedding.map(|e| e.iter().map(|&x| f64::from(x)).collect());

    let cypher = if embedding_vec.is_some() {
        "MERGE (s:Session {session_id: $session_id})
         SET s.slug = $slug,
             s.cwd = $cwd,
             s.namespace = $namespace,
             s.first_prompt = $first_prompt,
             s.summary = $summary,
             s.git_branch = $git_branch,
             s.created_at = $created_at,
             s.ended_at = $ended_at,
             s.message_count = $message_count,
             s.is_sidechain = $is_sidechain,
             s.embedding = $embedding,
             s.indexed_at = datetime()"
    } else {
        "MERGE (s:Session {session_id: $session_id})
         SET s.slug = $slug,
             s.cwd = $cwd,
             s.namespace = $namespace,
             s.first_prompt = $first_prompt,
             s.summary = $summary,
             s.git_branch = $git_branch,
             s.created_at = $created_at,
             s.ended_at = $ended_at,
             s.message_count = $message_count,
             s.is_sidechain = $is_sidechain,
             s.indexed_at = datetime()"
    };

    let mut q = query(cypher)
        .param("session_id", session.session_id.as_str())
        .param("slug", session.slug.as_deref().unwrap_or(""))
        .param("cwd", session.cwd.as_str())
        .param("namespace", session.namespace.as_str())
        .param("first_prompt", session.first_prompt.as_str())
        .param("summary", session.summary.as_deref().unwrap_or(""))
        .param("git_branch", session.git_branch.as_deref().unwrap_or(""))
        .param("created_at", session.created_at.as_str())
        .param("ended_at", session.ended_at.as_deref().unwrap_or(""))
        .param("message_count", session.message_count.unwrap_or(0))
        .param("is_sidechain", session.is_sidechain);

    if let Some(ref emb) = embedding_vec {
        q = q.param("embedding", emb.clone());
    }

    graph.run(q).await?;
    Ok(())
}

#[cfg(feature = "sessions")]
fn session_list_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "MATCH (s:Session)
         WHERE s.namespace IN $namespaces
           AND NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id, s.slug AS slug, s.cwd AS cwd,
                s.namespace AS namespace, s.first_prompt AS first_prompt,
                s.summary AS summary, s.git_branch AS git_branch,
                s.created_at AS created_at, s.ended_at AS ended_at,
                s.message_count AS message_count, s.is_sidechain AS is_sidechain
         ORDER BY s.created_at DESC
         LIMIT $limit"
    } else {
        "MATCH (s:Session)
         WHERE NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id, s.slug AS slug, s.cwd AS cwd,
                s.namespace AS namespace, s.first_prompt AS first_prompt,
                s.summary AS summary, s.git_branch AS git_branch,
                s.created_at AS created_at, s.ended_at AS ended_at,
                s.message_count AS message_count, s.is_sidechain AS is_sidechain
         ORDER BY s.created_at DESC
         LIMIT $limit"
    }
}

#[cfg(feature = "sessions")]
pub async fn get_sessions(
    graph: &Graph,
    namespaces: &[String],
    limit: usize,
) -> Result<Vec<Session>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let cypher = session_list_cypher(filter_ns);

    let mut result = graph
        .execute(
            query(cypher)
                .param("namespaces", ns)
                .param("agent_prompts", agent_prompt_signatures())
                .param("limit", limit as i64),
        )
        .await?;

    let mut sessions = Vec::new();
    while let Some(row) = result.next().await? {
        sessions.push(Session {
            session_id: row.get("session_id").unwrap_or_default(),
            slug: row.get::<String>("slug").ok().filter(|s| !s.is_empty()),
            cwd: row.get("cwd").unwrap_or_default(),
            namespace: row.get("namespace").unwrap_or_default(),
            first_prompt: row.get("first_prompt").unwrap_or_default(),
            summary: row.get::<String>("summary").ok().filter(|s| !s.is_empty()),
            git_branch: row
                .get::<String>("git_branch")
                .ok()
                .filter(|s| !s.is_empty()),
            created_at: row.get("created_at").unwrap_or_default(),
            ended_at: row.get::<String>("ended_at").ok().filter(|s| !s.is_empty()),
            message_count: row.get("message_count").ok(),
            is_sidechain: row.get("is_sidechain").unwrap_or(false),
        });
    }
    Ok(sessions)
}

#[cfg(feature = "sessions")]
fn session_fulltext_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "CALL db.index.fulltext.queryNodes('session_fulltext', $query)
         YIELD node, score
         WHERE node.namespace IN $namespaces
           AND NONE(p IN $agent_prompts WHERE ltrim(node.first_prompt) STARTS WITH p)
         RETURN node.session_id AS session_id, node.slug AS slug, node.cwd AS cwd,
                node.namespace AS namespace, node.first_prompt AS first_prompt,
                node.summary AS summary, node.git_branch AS git_branch,
                node.created_at AS created_at, node.ended_at AS ended_at,
                node.message_count AS message_count, node.is_sidechain AS is_sidechain,
                score
         LIMIT $limit"
    } else {
        "CALL db.index.fulltext.queryNodes('session_fulltext', $query)
         YIELD node, score
         WHERE NONE(p IN $agent_prompts WHERE ltrim(node.first_prompt) STARTS WITH p)
         RETURN node.session_id AS session_id, node.slug AS slug, node.cwd AS cwd,
                node.namespace AS namespace, node.first_prompt AS first_prompt,
                node.summary AS summary, node.git_branch AS git_branch,
                node.created_at AS created_at, node.ended_at AS ended_at,
                node.message_count AS message_count, node.is_sidechain AS is_sidechain,
                score
         LIMIT $limit"
    }
}

#[cfg(feature = "sessions")]
fn session_vector_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "CALL db.index.vector.queryNodes('session_embedding', $candidates, $embedding)
         YIELD node
         WHERE node.namespace IN $namespaces
           AND NONE(p IN $agent_prompts WHERE ltrim(node.first_prompt) STARTS WITH p)
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.session_id AS session_id, node.slug AS slug, node.cwd AS cwd,
                node.namespace AS namespace, node.first_prompt AS first_prompt,
                node.summary AS summary, node.git_branch AS git_branch,
                node.created_at AS created_at, node.ended_at AS ended_at,
                node.message_count AS message_count, node.is_sidechain AS is_sidechain,
                score"
    } else {
        "CALL db.index.vector.queryNodes('session_embedding', $candidates, $embedding)
         YIELD node
         WHERE NONE(p IN $agent_prompts WHERE ltrim(node.first_prompt) STARTS WITH p)
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.session_id AS session_id, node.slug AS slug, node.cwd AS cwd,
                node.namespace AS namespace, node.first_prompt AS first_prompt,
                node.summary AS summary, node.git_branch AS git_branch,
                node.created_at AS created_at, node.ended_at AS ended_at,
                node.message_count AS message_count, node.is_sidechain AS is_sidechain,
                score"
    }
}

#[cfg(feature = "sessions")]
const SESSION_FUSION_ALPHA: f32 = 0.5;
#[cfg(feature = "sessions")]
const SESSION_FUSION_K: f32 = 60.0;

#[cfg(feature = "sessions")]
fn session_from_row(row: &neo4rs::Row) -> Session {
    Session {
        session_id: row.get("session_id").unwrap_or_default(),
        slug: row.get::<String>("slug").ok().filter(|s| !s.is_empty()),
        cwd: row.get("cwd").unwrap_or_default(),
        namespace: row.get("namespace").unwrap_or_default(),
        first_prompt: row.get("first_prompt").unwrap_or_default(),
        summary: row.get::<String>("summary").ok().filter(|s| !s.is_empty()),
        git_branch: row
            .get::<String>("git_branch")
            .ok()
            .filter(|s| !s.is_empty()),
        created_at: row.get("created_at").unwrap_or_default(),
        ended_at: row.get::<String>("ended_at").ok().filter(|s| !s.is_empty()),
        message_count: row.get("message_count").ok(),
        is_sidechain: row.get("is_sidechain").unwrap_or(false),
    }
}

#[cfg(feature = "sessions")]
fn fuse_session_candidates(
    query_text: &str,
    keyword: &[Session],
    vector: &[Session],
    limit: usize,
) -> Vec<(Session, f64)> {
    let as_results = |rows: &[Session]| -> Vec<SearchResult> {
        rows.iter()
            .map(|s| SearchResult {
                name: s.session_id.clone(),
                namespace: s.namespace.clone(),
                description: None,
                similarity: 0.0,
            })
            .collect()
    };

    let fused = reciprocal_rank_fusion(
        query_text,
        &as_results(keyword),
        &as_results(vector),
        SESSION_FUSION_ALPHA,
        SESSION_FUSION_K,
    );

    let by_id: HashMap<&str, &Session> = keyword
        .iter()
        .chain(vector.iter())
        .map(|s| (s.session_id.as_str(), s))
        .collect();
    let semantic: HashSet<&str> = vector.iter().map(|s| s.session_id.as_str()).collect();

    let mut ranked: Vec<(Session, f64)> = fused
        .into_iter()
        .filter_map(|r| {
            by_id
                .get(r.name.as_str())
                .map(|s| ((*s).clone(), f64::from(r.similarity)))
        })
        .collect();

    ranked.sort_by(|a, b| {
        let a_semantic = semantic.contains(a.0.session_id.as_str());
        let b_semantic = semantic.contains(b.0.session_id.as_str());
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b_semantic.cmp(&a_semantic))
            .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            .then_with(|| a.0.session_id.cmp(&b.0.session_id))
    });
    ranked.truncate(limit);
    ranked
}

#[cfg(feature = "sessions")]
pub async fn search_sessions_hybrid(
    graph: &Graph,
    query_text: &str,
    embedding: Option<&[f32]>,
    limit: usize,
    namespaces: &[String],
) -> Result<Vec<(Session, f64)>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let mut keyword_rows: Vec<Session> = Vec::new();
    let escaped = query_text.replace('\\', "\\\\").replace('"', "\\\"");
    let ft_query = format!("{escaped}~");

    let ft_cypher = session_fulltext_cypher(filter_ns);

    if let Ok(mut result) = graph
        .execute(
            query(ft_cypher)
                .param("query", ft_query.as_str())
                .param("namespaces", ns.clone())
                .param("agent_prompts", agent_prompt_signatures())
                .param("limit", (limit * 2) as i64),
        )
        .await
    {
        while let Ok(Some(row)) = result.next().await {
            keyword_rows.push(session_from_row(&row));
        }
    }

    let mut vector_rows: Vec<Session> = Vec::new();

    if let Some(emb) = embedding {
        let embedding_vec: Vec<f64> = emb.iter().map(|&x| f64::from(x)).collect();

        let vec_cypher = session_vector_cypher(filter_ns);

        if let Ok(mut result) = graph
            .execute(
                query(vec_cypher)
                    .param("embedding", embedding_vec)
                    .param("namespaces", ns)
                    .param("agent_prompts", agent_prompt_signatures())
                    .param("candidates", session_vector_candidate_k(limit))
                    .param("limit", (limit * 2) as i64),
            )
            .await
        {
            while let Ok(Some(row)) = result.next().await {
                vector_rows.push(session_from_row(&row));
            }
        }
    }

    Ok(fuse_session_candidates(
        query_text,
        &keyword_rows,
        &vector_rows,
        limit,
    ))
}

#[cfg(feature = "sessions")]
pub async fn ensure_session_indexes(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE CONSTRAINT session_id_unique IF NOT EXISTS
         FOR (s:Session) REQUIRE s.session_id IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE VECTOR INDEX session_embedding IF NOT EXISTS
         FOR (s:Session)
         ON s.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    graph
        .run(query(
            "CREATE FULLTEXT INDEX session_fulltext IF NOT EXISTS
         FOR (s:Session) ON EACH [s.first_prompt, s.summary, s.slug]",
        ))
        .await?;

    Ok(())
}

#[cfg(feature = "sessions")]
const COMMAND_CMD_MAX_LEN: usize = 4096;
#[cfg(feature = "sessions")]
const TOOLCALL_INPUT_MAX_LEN: usize = 4096;
#[cfg(feature = "sessions")]
const TOOLCALL_ERROR_MAX_LEN: usize = 2048;

#[cfg(feature = "sessions")]
fn truncate_str(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let mut end = max;
        while !s.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        s[..end].to_string()
    }
}

#[cfg(feature = "sessions")]
pub async fn add_turn(graph: &Graph, turn: &Turn, embedding: Option<&[f32]>) -> Result<()> {
    let embedding_vec: Option<Vec<f64>> =
        embedding.map(|e| e.iter().map(|&x| f64::from(x)).collect());

    let cypher = if embedding_vec.is_some() {
        "MERGE (t:Turn {turn_id: $turn_id})
         SET t.session_id = $session_id,
             t.namespace = $namespace,
             t.role = $role,
             t.text = $text,
             t.model = $model,
             t.timestamp = $timestamp,
             t.parent_turn_id = $parent_turn_id,
             t.is_sidechain = $is_sidechain,
             t.git_branch = $git_branch,
             t.cwd = $cwd,
             t.input_tokens = $input_tokens,
             t.output_tokens = $output_tokens,
             t.cache_creation_tokens = $cache_creation_tokens,
             t.cache_read_tokens = $cache_read_tokens,
             t.tool_use_count = $tool_use_count,
             t.tool_use_names = $tool_use_names,
             t.embedding = $embedding,
             t.created_at = coalesce(t.created_at, datetime()),
             t.updated_at = datetime()
         WITH t
         MATCH (s:Session {session_id: $session_id})
         MERGE (s)-[:HAS_TURN]->(t)"
    } else {
        "MERGE (t:Turn {turn_id: $turn_id})
         SET t.session_id = $session_id,
             t.namespace = $namespace,
             t.role = $role,
             t.text = $text,
             t.model = $model,
             t.timestamp = $timestamp,
             t.parent_turn_id = $parent_turn_id,
             t.is_sidechain = $is_sidechain,
             t.git_branch = $git_branch,
             t.cwd = $cwd,
             t.input_tokens = $input_tokens,
             t.output_tokens = $output_tokens,
             t.cache_creation_tokens = $cache_creation_tokens,
             t.cache_read_tokens = $cache_read_tokens,
             t.tool_use_count = $tool_use_count,
             t.tool_use_names = $tool_use_names,
             t.created_at = coalesce(t.created_at, datetime()),
             t.updated_at = datetime()
         WITH t
         MATCH (s:Session {session_id: $session_id})
         MERGE (s)-[:HAS_TURN]->(t)"
    };

    let names: Vec<&str> = turn.tool_use_names.iter().map(String::as_str).collect();

    let mut q = query(cypher)
        .param("turn_id", turn.turn_id.as_str())
        .param("session_id", turn.session_id.as_str())
        .param("namespace", turn.namespace.as_str())
        .param("role", turn.role.as_str())
        .param("text", turn.text.as_str())
        .param("model", turn.model.as_deref().unwrap_or(""))
        .param("timestamp", turn.timestamp.as_str())
        .param(
            "parent_turn_id",
            turn.parent_turn_id.as_deref().unwrap_or(""),
        )
        .param("is_sidechain", turn.is_sidechain)
        .param("git_branch", turn.git_branch.as_deref().unwrap_or(""))
        .param("cwd", turn.cwd.as_deref().unwrap_or(""))
        .param("input_tokens", turn.input_tokens.unwrap_or(0))
        .param("output_tokens", turn.output_tokens.unwrap_or(0))
        .param(
            "cache_creation_tokens",
            turn.cache_creation_tokens.unwrap_or(0),
        )
        .param("cache_read_tokens", turn.cache_read_tokens.unwrap_or(0))
        .param("tool_use_count", turn.tool_use_count)
        .param("tool_use_names", names);

    if let Some(ref emb) = embedding_vec {
        q = q.param("embedding", emb.clone());
    }

    graph.run(q).await?;
    Ok(())
}

#[cfg(feature = "sessions")]
pub async fn add_reflection(
    graph: &Graph,
    reflection: &Reflection,
    embedding: Option<&[f32]>,
) -> Result<()> {
    let embedding_vec: Option<Vec<f64>> =
        embedding.map(|e| e.iter().map(|&x| f64::from(x)).collect());

    let cypher = if embedding_vec.is_some() {
        "MERGE (r:Reflection {reflection_id: $reflection_id})
         SET r.turn_id = $turn_id,
             r.session_id = $session_id,
             r.namespace = $namespace,
             r.text = $text,
             r.signature = $signature,
             r.timestamp = $timestamp,
             r.embedding = $embedding,
             r.created_at = coalesce(r.created_at, datetime())
         WITH r
         MATCH (t:Turn {turn_id: $turn_id})
         MERGE (t)-[:HAS_REFLECTION]->(r)"
    } else {
        "MERGE (r:Reflection {reflection_id: $reflection_id})
         SET r.turn_id = $turn_id,
             r.session_id = $session_id,
             r.namespace = $namespace,
             r.text = $text,
             r.signature = $signature,
             r.timestamp = $timestamp,
             r.created_at = coalesce(r.created_at, datetime())
         WITH r
         MATCH (t:Turn {turn_id: $turn_id})
         MERGE (t)-[:HAS_REFLECTION]->(r)"
    };

    let mut q = query(cypher)
        .param("reflection_id", reflection.reflection_id.as_str())
        .param("turn_id", reflection.turn_id.as_str())
        .param("session_id", reflection.session_id.as_str())
        .param("namespace", reflection.namespace.as_str())
        .param("text", reflection.text.as_str())
        .param("signature", reflection.signature.as_deref().unwrap_or(""))
        .param("timestamp", reflection.timestamp.as_str());

    if let Some(ref emb) = embedding_vec {
        q = q.param("embedding", emb.clone());
    }

    graph.run(q).await?;
    Ok(())
}

#[cfg(feature = "sessions")]
pub async fn add_toolcall(
    graph: &Graph,
    call: &ToolCallRecord,
    file_touches: &[FileTouch],
    bash: Option<&BashCall>,
) -> Result<()> {
    let truncated_input = truncate_str(&call.input_json, TOOLCALL_INPUT_MAX_LEN);

    graph
        .run(
            query(
                "MERGE (tc:ToolCall {tool_call_id: $tool_call_id})
             SET tc.turn_id = $turn_id,
                 tc.session_id = $session_id,
                 tc.namespace = $namespace,
                 tc.name = $name,
                 tc.input_json = $input_json,
                 tc.timestamp = $timestamp,
                 tc.created_at = coalesce(tc.created_at, datetime())
             WITH tc
             MATCH (t:Turn {turn_id: $turn_id})
             MERGE (t)-[:CALLED]->(tc)",
            )
            .param("tool_call_id", call.tool_call_id.as_str())
            .param("turn_id", call.turn_id.as_str())
            .param("session_id", call.session_id.as_str())
            .param("namespace", call.namespace.as_str())
            .param("name", call.name.as_str())
            .param("input_json", truncated_input.as_str())
            .param("timestamp", call.timestamp.as_str()),
        )
        .await?;

    for touch in file_touches {
        graph
            .run(
                query(
                    "MERGE (f:File {path: $path})
                 ON CREATE SET f.created_at = datetime(), f.updated_at = datetime()
                 ON MATCH SET f.updated_at = datetime()
                 WITH f
                 MATCH (tc:ToolCall {tool_call_id: $tool_call_id})
                 MERGE (tc)-[r:TOUCHED]->(f)
                 SET r.action = $action",
                )
                .param("path", touch.path.as_str())
                .param("tool_call_id", call.tool_call_id.as_str())
                .param("action", touch.action.as_str()),
            )
            .await?;
    }

    if let Some(bc) = bash {
        let truncated_cmd = truncate_str(&bc.cmd, COMMAND_CMD_MAX_LEN);
        graph
            .run(
                query(
                    "MERGE (c:Command {cmd: $cmd})
                 ON CREATE SET c.first_seen_at = datetime(), c.last_seen_at = datetime()
                 ON MATCH SET c.last_seen_at = datetime()
                 WITH c
                 MATCH (tc:ToolCall {tool_call_id: $tool_call_id})
                 MERGE (tc)-[r:RAN]->(c)
                 SET r.description = $description",
                )
                .param("cmd", truncated_cmd.as_str())
                .param("tool_call_id", call.tool_call_id.as_str())
                .param("description", bc.description.as_deref().unwrap_or("")),
            )
            .await?;
    }

    Ok(())
}

#[cfg(feature = "sessions")]
pub async fn backfill_toolcall_result(graph: &Graph, backfill: &ToolResultBackfill) -> Result<()> {
    let truncated_err = backfill
        .error_text
        .as_deref()
        .map(|s| truncate_str(s, TOOLCALL_ERROR_MAX_LEN))
        .unwrap_or_default();

    graph
        .run(
            query(
                "MATCH (tc:ToolCall {tool_call_id: $tool_call_id})
             SET tc.is_error = $is_error,
                 tc.error_text = $error_text",
            )
            .param("tool_call_id", backfill.tool_call_id.as_str())
            .param("is_error", backfill.is_error)
            .param("error_text", truncated_err.as_str()),
        )
        .await?;
    Ok(())
}

#[cfg(feature = "sessions")]
pub async fn build_reply_chain(graph: &Graph, session_id: &str) -> Result<u64> {
    let mut result = graph
        .execute(
            query(
                "MATCH (t:Turn {session_id: $session_id})
             WHERE t.parent_turn_id IS NOT NULL AND t.parent_turn_id <> ''
             MATCH (p:Turn {turn_id: t.parent_turn_id})
             MERGE (t)-[:REPLIES_TO]->(p)
             RETURN count(*) AS n",
            )
            .param("session_id", session_id),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let n: i64 = row.get("n").unwrap_or(0);
        Ok(n.max(0) as u64)
    } else {
        Ok(0)
    }
}

#[cfg(feature = "sessions")]
pub async fn session_embedding_cache(
    graph: &Graph,
    session_id: &str,
) -> Result<HashMap<String, (String, Vec<f32>)>> {
    let mut result = graph
        .execute(
            query(
                "MATCH (s:Session {session_id: $session_id})-[:HAS_TURN]->(t:Turn)
             WHERE t.embedding IS NOT NULL
             RETURN t.turn_id AS id, t.text AS text, t.embedding AS embedding
             UNION ALL
             MATCH (s:Session {session_id: $session_id})-[:HAS_TURN]->(:Turn)-[:HAS_REFLECTION]->(r:Reflection)
             WHERE r.embedding IS NOT NULL
             RETURN r.reflection_id AS id, r.text AS text, r.embedding AS embedding",
            )
            .param("session_id", session_id),
        )
        .await?;

    let mut cache = HashMap::new();
    while let Some(row) = result.next().await? {
        let (Ok(id), Ok(text), Ok(embedding)) = (
            row.get::<String>("id"),
            row.get::<String>("text"),
            row.get::<Vec<f64>>("embedding"),
        ) else {
            continue;
        };
        cache.insert(id, (text, embedding.iter().map(|&x| x as f32).collect()));
    }
    Ok(cache)
}

#[cfg(feature = "sessions")]
pub async fn delete_session_turns(graph: &Graph, session_id: &str) -> Result<u64> {
    let mut result = graph
        .execute(
            query(
                "MATCH (s:Session {session_id: $session_id})-[:HAS_TURN]->(t:Turn)
             OPTIONAL MATCH (t)-[:HAS_REFLECTION]->(r:Reflection)
             OPTIONAL MATCH (t)-[:CALLED]->(tc:ToolCall)
             WITH t, collect(DISTINCT r) AS reflections, collect(DISTINCT tc) AS toolcalls
             FOREACH (r IN reflections | DETACH DELETE r)
             FOREACH (tc IN toolcalls | DETACH DELETE tc)
             DETACH DELETE t
             RETURN count(*) AS n",
            )
            .param("session_id", session_id),
        )
        .await?;

    if let Some(row) = result.next().await? {
        let n: i64 = row.get("n").unwrap_or(0);
        Ok(n.max(0) as u64)
    } else {
        Ok(0)
    }
}

#[cfg(feature = "sessions")]
pub async fn update_session_aggregates(
    graph: &Graph,
    session_id: &str,
    agg: &SessionAggregates,
) -> Result<()> {
    graph
        .run(
            query(
                "MATCH (s:Session {session_id: $session_id})
             SET s.total_turns = $total_turns,
                 s.total_text_chars = $total_text_chars,
                 s.total_thinking_chars = $total_thinking_chars,
                 s.total_input_tokens = $total_input_tokens,
                 s.total_output_tokens = $total_output_tokens,
                 s.total_tool_calls = $total_tool_calls,
                 s.deep_indexed_at = datetime()",
            )
            .param("session_id", session_id)
            .param("total_turns", agg.total_turns)
            .param("total_text_chars", agg.total_text_chars)
            .param("total_thinking_chars", agg.total_thinking_chars)
            .param("total_input_tokens", agg.total_input_tokens)
            .param("total_output_tokens", agg.total_output_tokens)
            .param("total_tool_calls", agg.total_tool_calls),
        )
        .await?;
    Ok(())
}

#[cfg(feature = "sessions")]
const TURN_FUSION_ALPHA: f32 = 0.5;
#[cfg(feature = "sessions")]
const TURN_FUSION_K: f32 = 60.0;

#[cfg(feature = "sessions")]
fn turn_vector_candidate_k(limit: usize) -> i64 {
    limit.saturating_mul(1_000).clamp(20_000, 40_000) as i64
}

#[cfg(feature = "sessions")]
fn turn_from_row(row: &neo4rs::Row) -> Turn {
    Turn {
        turn_id: row.get("turn_id").unwrap_or_default(),
        session_id: row.get("session_id").unwrap_or_default(),
        namespace: row.get("namespace").unwrap_or_default(),
        role: row.get("role").unwrap_or_default(),
        text: row.get("text").unwrap_or_default(),
        model: row.get::<String>("model").ok().filter(|s| !s.is_empty()),
        timestamp: row.get("timestamp").unwrap_or_default(),
        is_sidechain: row.get("is_sidechain").unwrap_or(false),
        ..Turn::default()
    }
}

#[cfg(feature = "sessions")]
fn turn_vector_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "CALL db.index.vector.queryNodes('turn_embedding', $candidates, $embedding)
         YIELD node
         WHERE node.namespace IN $namespaces
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.turn_id AS turn_id, node.session_id AS session_id,
                node.namespace AS namespace, node.role AS role, node.text AS text,
                node.model AS model, node.timestamp AS timestamp,
                node.is_sidechain AS is_sidechain, score"
    } else {
        "CALL db.index.vector.queryNodes('turn_embedding', $candidates, $embedding)
         YIELD node
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.turn_id AS turn_id, node.session_id AS session_id,
                node.namespace AS namespace, node.role AS role, node.text AS text,
                node.model AS model, node.timestamp AS timestamp,
                node.is_sidechain AS is_sidechain, score"
    }
}

#[cfg(feature = "sessions")]
fn fuse_turn_candidates(
    query_text: &str,
    keyword: &[Turn],
    vector: &[Turn],
    limit: usize,
) -> Vec<(Turn, f64)> {
    let as_results = |rows: &[Turn]| -> Vec<SearchResult> {
        rows.iter()
            .map(|t| SearchResult {
                name: t.turn_id.clone(),
                namespace: t.namespace.clone(),
                description: None,
                similarity: 0.0,
            })
            .collect()
    };

    let fused = reciprocal_rank_fusion(
        query_text,
        &as_results(keyword),
        &as_results(vector),
        TURN_FUSION_ALPHA,
        TURN_FUSION_K,
    );

    let by_id: HashMap<&str, &Turn> = keyword
        .iter()
        .chain(vector.iter())
        .map(|t| (t.turn_id.as_str(), t))
        .collect();
    let semantic: HashSet<&str> = vector.iter().map(|t| t.turn_id.as_str()).collect();

    let mut ranked: Vec<(Turn, f64)> = fused
        .into_iter()
        .filter_map(|r| {
            by_id
                .get(r.name.as_str())
                .map(|t| ((*t).clone(), f64::from(r.similarity)))
        })
        .collect();

    ranked.sort_by(|a, b| {
        let a_semantic = semantic.contains(a.0.turn_id.as_str());
        let b_semantic = semantic.contains(b.0.turn_id.as_str());
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b_semantic.cmp(&a_semantic))
            .then_with(|| b.0.timestamp.cmp(&a.0.timestamp))
            .then_with(|| a.0.turn_id.cmp(&b.0.turn_id))
    });
    ranked.truncate(limit);
    ranked
}

#[cfg(feature = "sessions")]
pub async fn search_turns_hybrid(
    graph: &Graph,
    query_text: &str,
    embedding: Option<&[f32]>,
    limit: usize,
    namespaces: &[String],
) -> Result<Vec<(Turn, f64)>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let mut keyword_rows: Vec<Turn> = Vec::new();
    let escaped = query_text.replace('\\', "\\\\").replace('"', "\\\"");
    let ft_query = format!("{escaped}~");

    let ft_cypher = if filter_ns {
        "CALL db.index.fulltext.queryNodes('turn_fulltext', $query)
         YIELD node, score
         WHERE node.namespace IN $namespaces
         RETURN node.turn_id AS turn_id, node.session_id AS session_id,
                node.namespace AS namespace, node.role AS role, node.text AS text,
                node.model AS model, node.timestamp AS timestamp,
                node.is_sidechain AS is_sidechain, score
         LIMIT $limit"
    } else {
        "CALL db.index.fulltext.queryNodes('turn_fulltext', $query)
         YIELD node, score
         RETURN node.turn_id AS turn_id, node.session_id AS session_id,
                node.namespace AS namespace, node.role AS role, node.text AS text,
                node.model AS model, node.timestamp AS timestamp,
                node.is_sidechain AS is_sidechain, score
         LIMIT $limit"
    };

    if let Ok(mut result) = graph
        .execute(
            query(ft_cypher)
                .param("query", ft_query.as_str())
                .param("namespaces", ns.clone())
                .param("limit", (limit * 2) as i64),
        )
        .await
    {
        while let Ok(Some(row)) = result.next().await {
            keyword_rows.push(turn_from_row(&row));
        }
    }

    let mut vector_rows: Vec<Turn> = Vec::new();

    if let Some(emb) = embedding {
        let embedding_vec: Vec<f64> = emb.iter().map(|&x| f64::from(x)).collect();

        if let Ok(mut result) = graph
            .execute(
                query(turn_vector_cypher(filter_ns))
                    .param("embedding", embedding_vec)
                    .param("namespaces", ns)
                    .param("candidates", turn_vector_candidate_k(limit))
                    .param("limit", (limit * 2) as i64),
            )
            .await
        {
            while let Ok(Some(row)) = result.next().await {
                vector_rows.push(turn_from_row(&row));
            }
        }
    }

    Ok(fuse_turn_candidates(
        query_text,
        &keyword_rows,
        &vector_rows,
        limit,
    ))
}

#[cfg(feature = "sessions")]
const REFLECTION_FUSION_ALPHA: f32 = 0.5;
#[cfg(feature = "sessions")]
const REFLECTION_FUSION_K: f32 = 60.0;

#[cfg(feature = "sessions")]
fn reflection_vector_candidate_k(limit: usize) -> i64 {
    limit.saturating_mul(1_000).clamp(20_000, 40_000) as i64
}

#[cfg(feature = "sessions")]
fn reflection_from_row(row: &neo4rs::Row) -> Reflection {
    Reflection {
        reflection_id: row.get("reflection_id").unwrap_or_default(),
        turn_id: row.get("turn_id").unwrap_or_default(),
        session_id: row.get("session_id").unwrap_or_default(),
        namespace: row.get("namespace").unwrap_or_default(),
        text: row.get("text").unwrap_or_default(),
        signature: None,
        timestamp: row.get("timestamp").unwrap_or_default(),
    }
}

#[cfg(feature = "sessions")]
fn reflection_vector_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "CALL db.index.vector.queryNodes('reflection_embedding', $candidates, $embedding)
         YIELD node
         WHERE node.namespace IN $namespaces
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.reflection_id AS reflection_id, node.turn_id AS turn_id,
                node.session_id AS session_id, node.namespace AS namespace,
                node.text AS text, node.timestamp AS timestamp, score"
    } else {
        "CALL db.index.vector.queryNodes('reflection_embedding', $candidates, $embedding)
         YIELD node
         WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
         ORDER BY score DESC
         LIMIT $limit
         RETURN node.reflection_id AS reflection_id, node.turn_id AS turn_id,
                node.session_id AS session_id, node.namespace AS namespace,
                node.text AS text, node.timestamp AS timestamp, score"
    }
}

#[cfg(feature = "sessions")]
fn fuse_reflection_candidates(
    query_text: &str,
    keyword: &[Reflection],
    vector: &[Reflection],
    limit: usize,
) -> Vec<(Reflection, f64)> {
    let as_results = |rows: &[Reflection]| -> Vec<SearchResult> {
        rows.iter()
            .map(|r| SearchResult {
                name: r.reflection_id.clone(),
                namespace: r.namespace.clone(),
                description: None,
                similarity: 0.0,
            })
            .collect()
    };

    let fused = reciprocal_rank_fusion(
        query_text,
        &as_results(keyword),
        &as_results(vector),
        REFLECTION_FUSION_ALPHA,
        REFLECTION_FUSION_K,
    );

    let by_id: HashMap<&str, &Reflection> = keyword
        .iter()
        .chain(vector.iter())
        .map(|r| (r.reflection_id.as_str(), r))
        .collect();
    let semantic: HashSet<&str> = vector.iter().map(|r| r.reflection_id.as_str()).collect();

    let mut ranked: Vec<(Reflection, f64)> = fused
        .into_iter()
        .filter_map(|r| {
            by_id
                .get(r.name.as_str())
                .map(|refl| ((*refl).clone(), f64::from(r.similarity)))
        })
        .collect();

    ranked.sort_by(|a, b| {
        let a_semantic = semantic.contains(a.0.reflection_id.as_str());
        let b_semantic = semantic.contains(b.0.reflection_id.as_str());
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b_semantic.cmp(&a_semantic))
            .then_with(|| b.0.timestamp.cmp(&a.0.timestamp))
            .then_with(|| a.0.reflection_id.cmp(&b.0.reflection_id))
    });
    ranked.truncate(limit);
    ranked
}

#[cfg(feature = "sessions")]
pub async fn search_reflections_hybrid(
    graph: &Graph,
    query_text: &str,
    embedding: Option<&[f32]>,
    limit: usize,
    namespaces: &[String],
) -> Result<Vec<(Reflection, f64)>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let mut keyword_rows: Vec<Reflection> = Vec::new();
    let escaped = query_text.replace('\\', "\\\\").replace('"', "\\\"");
    let ft_query = format!("{escaped}~");

    let ft_cypher = if filter_ns {
        "CALL db.index.fulltext.queryNodes('reflection_fulltext', $query)
         YIELD node, score
         WHERE node.namespace IN $namespaces
         RETURN node.reflection_id AS reflection_id, node.turn_id AS turn_id,
                node.session_id AS session_id, node.namespace AS namespace,
                node.text AS text, node.timestamp AS timestamp, score
         LIMIT $limit"
    } else {
        "CALL db.index.fulltext.queryNodes('reflection_fulltext', $query)
         YIELD node, score
         RETURN node.reflection_id AS reflection_id, node.turn_id AS turn_id,
                node.session_id AS session_id, node.namespace AS namespace,
                node.text AS text, node.timestamp AS timestamp, score
         LIMIT $limit"
    };

    if let Ok(mut result) = graph
        .execute(
            query(ft_cypher)
                .param("query", ft_query.as_str())
                .param("namespaces", ns.clone())
                .param("limit", (limit * 2) as i64),
        )
        .await
    {
        while let Ok(Some(row)) = result.next().await {
            keyword_rows.push(reflection_from_row(&row));
        }
    }

    let mut vector_rows: Vec<Reflection> = Vec::new();

    if let Some(emb) = embedding {
        let embedding_vec: Vec<f64> = emb.iter().map(|&x| f64::from(x)).collect();

        if let Ok(mut result) = graph
            .execute(
                query(reflection_vector_cypher(filter_ns))
                    .param("embedding", embedding_vec)
                    .param("namespaces", ns)
                    .param("candidates", reflection_vector_candidate_k(limit))
                    .param("limit", (limit * 2) as i64),
            )
            .await
        {
            while let Ok(Some(row)) = result.next().await {
                vector_rows.push(reflection_from_row(&row));
            }
        }
    }

    Ok(fuse_reflection_candidates(
        query_text,
        &keyword_rows,
        &vector_rows,
        limit,
    ))
}

#[cfg(feature = "sessions")]
pub async fn ensure_turn_indexes(graph: &Graph) -> Result<()> {
    graph
        .run(query(
            "CREATE CONSTRAINT turn_id_unique IF NOT EXISTS
         FOR (t:Turn) REQUIRE t.turn_id IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE CONSTRAINT reflection_id_unique IF NOT EXISTS
         FOR (r:Reflection) REQUIRE r.reflection_id IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE CONSTRAINT file_path_unique IF NOT EXISTS
         FOR (f:File) REQUIRE f.path IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE CONSTRAINT command_cmd_unique IF NOT EXISTS
         FOR (c:Command) REQUIRE c.cmd IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE CONSTRAINT toolcall_id_unique IF NOT EXISTS
         FOR (tc:ToolCall) REQUIRE tc.tool_call_id IS UNIQUE",
        ))
        .await?;

    graph
        .run(query(
            "CREATE VECTOR INDEX turn_embedding IF NOT EXISTS
         FOR (t:Turn)
         ON t.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    graph
        .run(query(
            "CREATE VECTOR INDEX reflection_embedding IF NOT EXISTS
         FOR (r:Reflection)
         ON r.embedding
         OPTIONS {indexConfig: {
           `vector.dimensions`: 768,
           `vector.similarity_function`: 'cosine'
         }}",
        ))
        .await?;

    graph
        .run(query(
            "CREATE FULLTEXT INDEX turn_fulltext IF NOT EXISTS
         FOR (t:Turn) ON EACH [t.text]",
        ))
        .await?;

    graph
        .run(query(
            "CREATE FULLTEXT INDEX reflection_fulltext IF NOT EXISTS
         FOR (r:Reflection) ON EACH [r.text]",
        ))
        .await?;

    graph
        .run(query(
            "CREATE FULLTEXT INDEX command_fulltext IF NOT EXISTS
         FOR (c:Command) ON EACH [c.cmd]",
        ))
        .await?;

    graph
        .run(query(
            "CREATE INDEX turn_timestamp IF NOT EXISTS
         FOR (t:Turn) ON (t.timestamp)",
        ))
        .await?;

    graph
        .run(query(
            "CREATE INDEX turn_session_id IF NOT EXISTS
         FOR (t:Turn) ON (t.session_id)",
        ))
        .await?;

    Ok(())
}

#[cfg(feature = "sessions")]
fn unenriched_sessions_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "MATCH (s:Session)
         WHERE s.namespace IN $namespaces
           AND s.deep_indexed_at IS NOT NULL
           AND (s.enriched_at IS NULL OR s.enriched_at < s.deep_indexed_at)
           AND NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id
         ORDER BY s.deep_indexed_at DESC
         LIMIT $limit"
    } else {
        "MATCH (s:Session)
         WHERE s.deep_indexed_at IS NOT NULL
           AND (s.enriched_at IS NULL OR s.enriched_at < s.deep_indexed_at)
           AND NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id
         ORDER BY s.deep_indexed_at DESC
         LIMIT $limit"
    }
}

#[cfg(feature = "sessions")]
pub async fn get_unenriched_sessions(
    graph: &Graph,
    namespaces: &[String],
    limit: usize,
) -> Result<Vec<String>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let cypher = unenriched_sessions_cypher(filter_ns);

    let mut result = graph
        .execute(
            query(cypher)
                .param("namespaces", ns)
                .param("agent_prompts", agent_prompt_signatures())
                .param("limit", limit as i64),
        )
        .await?;

    let mut ids = Vec::new();
    while let Some(row) = result.next().await? {
        if let Ok(id) = row.get::<String>("session_id") {
            ids.push(id);
        }
    }
    Ok(ids)
}

#[cfg(feature = "sessions")]
pub async fn get_session_enrichment_inputs(
    graph: &Graph,
    session_id: &str,
) -> Result<EnrichmentInputs> {
    let mut inputs = EnrichmentInputs::default();

    // Session summary (Claude Code's own title-summary), if present.
    let mut summary_result = graph
        .execute(
            query("MATCH (s:Session {session_id: $session_id}) RETURN s.summary AS summary")
                .param("session_id", session_id),
        )
        .await?;
    if let Some(row) = summary_result.next().await? {
        let summary: String = row.get("summary").unwrap_or_default();
        if !summary.trim().is_empty() {
            inputs.summary = Some(summary);
        }
    }

    // Turns with embeddings, chronological. Embeddings power salience ranking.
    let mut turn_result = graph
        .execute(
            query(
                "MATCH (t:Turn {session_id: $session_id})
             WHERE t.text IS NOT NULL AND t.text <> ''
             RETURN t.role AS role, t.text AS text,
                    coalesce(t.tool_use_count, 0) AS tool_use_count,
                    t.embedding AS embedding
             ORDER BY t.timestamp ASC",
            )
            .param("session_id", session_id),
        )
        .await?;
    while let Some(row) = turn_result.next().await? {
        let role: String = row.get("role").unwrap_or_default();
        let text: String = row.get("text").unwrap_or_default();
        let tool_use_count: i64 = row.get("tool_use_count").unwrap_or(0);
        let emb: Vec<f64> = row.get("embedding").unwrap_or_default();
        let embedding = if emb.is_empty() {
            None
        } else {
            Some(emb.iter().map(|&x| x as f32).collect())
        };
        inputs.turns.push(EnrichmentTurn {
            role,
            text,
            tool_use_count,
            embedding,
        });
    }

    // Reflections (thinking blocks), chronological.
    let mut refl_result = graph
        .execute(
            query(
                "MATCH (:Turn {session_id: $session_id})-[:HAS_REFLECTION]->(r:Reflection)
             WHERE r.text IS NOT NULL AND r.text <> ''
             RETURN r.text AS text
             ORDER BY r.timestamp ASC",
            )
            .param("session_id", session_id),
        )
        .await?;
    while let Some(row) = refl_result.next().await? {
        let text: String = row.get("text").unwrap_or_default();
        if !text.is_empty() {
            inputs.reflections.push(text);
        }
    }

    // Distinct files touched, most-touched first — dense library/framework signal.
    let mut file_result = graph
        .execute(
            query(
                "MATCH (:Turn {session_id: $session_id})-[:CALLED]->(:ToolCall)-[:TOUCHED]->(f:File)
             RETURN f.path AS path, count(*) AS c
             ORDER BY c DESC, path ASC
             LIMIT 100",
            )
            .param("session_id", session_id),
        )
        .await?;
    while let Some(row) = file_result.next().await? {
        let path: String = row.get("path").unwrap_or_default();
        if !path.is_empty() {
            inputs.files.push(path);
        }
    }

    // Distinct commands run, most-run first.
    let mut cmd_result = graph
        .execute(
            query(
                "MATCH (:Turn {session_id: $session_id})-[:CALLED]->(:ToolCall)-[:RAN]->(c:Command)
             RETURN c.cmd AS cmd, count(*) AS n
             ORDER BY n DESC, cmd ASC
             LIMIT 50",
            )
            .param("session_id", session_id),
        )
        .await?;
    while let Some(row) = cmd_result.next().await? {
        let cmd: String = row.get("cmd").unwrap_or_default();
        if !cmd.is_empty() {
            inputs.commands.push(cmd);
        }
    }

    Ok(inputs)
}

#[cfg(feature = "sessions")]
pub async fn link_concept_to_session(
    graph: &Graph,
    concept_name: &str,
    namespace: &str,
    session_id: &str,
    count: i64,
) -> Result<()> {
    graph
        .run(
            query(
                "MATCH (c:Concept {name: $name, namespace: $namespace})
             MATCH (s:Session {session_id: $session_id})
             MERGE (c)-[r:MENTIONED_IN]->(s)
             ON CREATE SET r.count = $count, r.first_mentioned_at = datetime()
             ON MATCH SET r.count = $count, r.last_mentioned_at = datetime()",
            )
            .param("name", concept_name)
            .param("namespace", namespace)
            .param("session_id", session_id)
            .param("count", count),
        )
        .await?;
    Ok(())
}

fn sessions_for_concept_cypher(filter_ns: bool) -> &'static str {
    if filter_ns {
        "MATCH (c:Concept {name: $name})-[r:MENTIONED_IN]->(s:Session)
         WHERE c.namespace IN $namespaces
           AND NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id, s.slug AS slug, s.cwd AS cwd,
                s.namespace AS namespace, s.first_prompt AS first_prompt,
                s.summary AS summary, s.git_branch AS git_branch,
                s.created_at AS created_at, s.ended_at AS ended_at,
                s.message_count AS message_count, s.is_sidechain AS is_sidechain,
                r.count AS mention_count
         ORDER BY s.created_at DESC
         LIMIT $limit"
    } else {
        "MATCH (c:Concept {name: $name})-[r:MENTIONED_IN]->(s:Session)
         WHERE NONE(p IN $agent_prompts WHERE ltrim(s.first_prompt) STARTS WITH p)
         RETURN s.session_id AS session_id, s.slug AS slug, s.cwd AS cwd,
                s.namespace AS namespace, s.first_prompt AS first_prompt,
                s.summary AS summary, s.git_branch AS git_branch,
                s.created_at AS created_at, s.ended_at AS ended_at,
                s.message_count AS message_count, s.is_sidechain AS is_sidechain,
                r.count AS mention_count
         ORDER BY s.created_at DESC
         LIMIT $limit"
    }
}

pub async fn get_sessions_for_concept(
    graph: &Graph,
    concept_name: &str,
    namespaces: &[String],
    limit: usize,
) -> Result<Vec<(Session, i64)>> {
    let ns: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    let filter_ns = !ns.is_empty();

    let cypher = sessions_for_concept_cypher(filter_ns);

    let mut result = graph
        .execute(
            query(cypher)
                .param("name", concept_name)
                .param("namespaces", ns)
                .param("agent_prompts", agent_prompt_signatures())
                .param("limit", limit as i64),
        )
        .await?;

    let mut out = Vec::new();
    while let Some(row) = result.next().await? {
        let session = Session {
            session_id: row.get("session_id").unwrap_or_default(),
            slug: row.get::<String>("slug").ok().filter(|s| !s.is_empty()),
            cwd: row.get("cwd").unwrap_or_default(),
            namespace: row.get("namespace").unwrap_or_default(),
            first_prompt: row.get("first_prompt").unwrap_or_default(),
            summary: row.get::<String>("summary").ok().filter(|s| !s.is_empty()),
            git_branch: row
                .get::<String>("git_branch")
                .ok()
                .filter(|s| !s.is_empty()),
            created_at: row.get("created_at").unwrap_or_default(),
            ended_at: row.get::<String>("ended_at").ok().filter(|s| !s.is_empty()),
            message_count: row.get("message_count").ok(),
            is_sidechain: row.get("is_sidechain").unwrap_or(false),
        };
        let count: i64 = row.get("mention_count").unwrap_or(1);
        out.push((session, count));
    }
    Ok(out)
}

#[cfg(feature = "sessions")]
pub async fn mark_session_enriched(
    graph: &Graph,
    session_id: &str,
    concept_count: i64,
) -> Result<()> {
    graph
        .run(
            query(
                "MATCH (s:Session {session_id: $session_id})
             SET s.enriched_at = datetime(),
                 s.concept_mention_count = $concept_count",
            )
            .param("session_id", session_id)
            .param("concept_count", concept_count),
        )
        .await?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[cfg(feature = "sessions")]
    #[test]
    fn every_signature_matches_the_prompt_c0_actually_sends() {
        for prompt in [
            crate::claude::SESSION_CONCEPT_PROMPT,
            crate::claude::SESSION_CONCEPT_TOPIC_PROMPT,
            crate::claude::CONCEPT_EXTRACTION_PROMPT,
            crate::reflector::CLASSIFY_SYSTEM_CONTEXT,
        ] {
            assert!(
                is_c0_agent_prompt(prompt),
                "no signature matches: {}",
                &prompt[..40.min(prompt.len())]
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn reflector_daemon_cycle_prompt_is_recognised() {
        assert!(is_c0_agent_prompt(
            "# c0 Reflector Daemon - Hourly Cycle\n\nYou are the c0 reflector."
        ));
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_human_prompt_is_not_an_agent_run() {
        for prompt in [
            "fix the announcement bar on mobile",
            "No prompt",
            "Why did c0 walk return a knowledge curator session?",
            "Extract the january 11 release notes from the widget repo",
        ] {
            assert!(!is_c0_agent_prompt(prompt), "wrongly skipped: {prompt}");
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn session_reads_exclude_agent_runs() {
        for cypher in [
            session_list_cypher(true),
            session_list_cypher(false),
            session_fulltext_cypher(true),
            session_fulltext_cypher(false),
            session_vector_cypher(true),
            session_vector_cypher(false),
            sessions_for_concept_cypher(true),
            sessions_for_concept_cypher(false),
            unenriched_sessions_cypher(true),
            unenriched_sessions_cypher(false),
        ] {
            assert!(
                cypher.contains("$agent_prompts"),
                "read query without the agent-run filter: {cypher}"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn vector_candidate_pool_leaves_room_for_filtered_rows() {
        assert_eq!(session_vector_candidate_k(5), 5_000);
        assert_eq!(session_vector_candidate_k(1), 5_000);
        assert_eq!(session_vector_candidate_k(1000), 10_000);

        for limit in [1usize, 5, 10, 20] {
            assert!(
                session_vector_candidate_k(limit) >= (limit as i64) * 100,
                "approximate search needs a pool far larger than the rows it returns, \
                 or the true nearest neighbours never enter the candidate set"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn session_vector_search_rescores_candidates_exactly() {
        for filter_ns in [true, false] {
            let cypher = session_vector_cypher(filter_ns);

            assert!(
                cypher.contains("$candidates, $embedding"),
                "the index call must take the candidate pool, not the row limit: {cypher}"
            );
            assert!(
                cypher.contains("vector.similarity.cosine(node.embedding, $embedding) AS score"),
                "quantized index scores order candidates wrongly; rescore exactly: {cypher}"
            );

            let order_at = cypher.find("ORDER BY score DESC").expect("exact ordering");
            let limit_at = cypher.find("LIMIT $limit").expect("row limit");
            assert!(order_at < limit_at, "order before cutting rows: {cypher}");

            if filter_ns {
                let filter_at = cypher
                    .find("WHERE node.namespace IN $namespaces")
                    .expect("namespace filter");
                assert!(
                    filter_at < limit_at,
                    "LIMIT must apply to the filtered rows: {cypher}"
                );
            }
        }
    }

    #[cfg(feature = "sessions")]
    fn session_row(id: &str) -> Session {
        Session {
            session_id: id.to_string(),
            slug: None,
            cwd: String::new(),
            namespace: "global".to_string(),
            first_prompt: String::new(),
            summary: None,
            git_branch: None,
            created_at: String::new(),
            ended_at: None,
            message_count: None,
            is_sidechain: false,
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn semantic_only_session_outranks_weak_keyword_rows() {
        let keyword: Vec<Session> = (0..20).map(|i| session_row(&format!("kw-{i}"))).collect();
        let vector = vec![session_row("semantic-best"), session_row("semantic-second")];

        let fused = fuse_session_candidates("video resolutions", &keyword, &vector, 10);
        let order: Vec<&str> = fused.iter().map(|(s, _)| s.session_id.as_str()).collect();

        let best = order
            .iter()
            .position(|id| *id == "semantic-best")
            .expect("the rank-1 semantic hit must survive fusion");
        assert!(
            best <= 1,
            "a rank-1 semantic hit must not sit below a list of keyword rows: {order:?}"
        );
        assert!(
            order.contains(&"semantic-second"),
            "every semantic candidate was crowded out by keyword rows: {order:?}"
        );
        assert_eq!(fused.len(), 10, "the fused list must still fill the limit");
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_tie_between_tiers_goes_to_the_semantic_hit() {
        let keyword = vec![session_row("fuzzy-keyword-hit")];
        let vector = vec![session_row("semantic-hit")];

        for _ in 0..8 {
            let fused = fuse_session_candidates("reflector", &keyword, &vector, 10);
            let order: Vec<&str> = fused.iter().map(|(s, _)| s.session_id.as_str()).collect();
            assert_eq!(
                order,
                vec!["semantic-hit", "fuzzy-keyword-hit"],
                "the keyword tier is fuzzy-expanded, so a tie must not be left to hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_tie_inside_both_tiers_goes_to_the_newer_session() {
        let mut newer = session_row("newer");
        newer.created_at = "2026-06-01T00:00:00Z".to_string();
        let mut older = session_row("older");
        older.created_at = "2026-01-01T00:00:00Z".to_string();

        let keyword = vec![newer.clone(), older.clone()];
        let vector = vec![older, newer];

        for _ in 0..8 {
            let fused = fuse_session_candidates("q", &keyword, &vector, 10);
            let order: Vec<&str> = fused.iter().map(|(s, _)| s.session_id.as_str()).collect();
            assert_eq!(
                order,
                vec!["newer", "older"],
                "swapped ranks score equally, so recency must settle it, not hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn session_in_both_tiers_outranks_either_tier_alone() {
        let keyword = vec![session_row("both"), session_row("keyword-only")];
        let vector = vec![session_row("semantic-only"), session_row("both")];

        let fused = fuse_session_candidates("q", &keyword, &vector, 10);
        let order: Vec<&str> = fused.iter().map(|(s, _)| s.session_id.as_str()).collect();

        assert_eq!(order.first().copied(), Some("both"), "{order:?}");
        assert!(
            fused[0].1 > fused[1].1,
            "a hit in both tiers must score above a single-tier hit: {fused:?}"
        );
    }

    #[test]
    fn neo4j_location_names_where_the_address_came_from() {
        let target = crate::config::Neo4jTarget {
            uri: "bolt://graph-host:7687".to_string(),
            user: None,
            password_file: None,
            source: Some(std::path::PathBuf::from("/work/agency/.c0/config.toml")),
        };
        let from_project = describe_neo4j_location(Some(&target), Some("bolt://env-host:7687"));
        assert_eq!(from_project.uri, "bolt://graph-host:7687");
        assert_eq!(from_project.origin, "/work/agency/.c0/config.toml");
        assert_eq!(
            from_project.to_string(),
            "bolt://graph-host:7687 (from /work/agency/.c0/config.toml)"
        );

        let from_env = describe_neo4j_location(None, Some("bolt://env-host:7687"));
        assert_eq!(from_env.uri, "bolt://env-host:7687");
        assert_eq!(from_env.origin, "NEO4J_URI");

        let fallback = describe_neo4j_location(None, None);
        assert_eq!(fallback.uri, DEFAULT_NEO4J_URI);
        assert_eq!(fallback.origin, "built-in default");
    }

    fn result(name: &str) -> SearchResult {
        SearchResult {
            name: name.to_string(),
            namespace: "personal".to_string(),
            description: None,
            similarity: 0.0,
        }
    }

    // Regression for issue #18: a verbatim name match must score at the top of
    // the [0,1] range, not in the RRF noise band (~0.0164).
    #[test]
    fn exact_name_match_scores_one() {
        let query = "Shopify content_for blocks needs block_order";
        let keyword = vec![result("Figma MCP tool-call quota"), result(query)];
        // Embedding ranks the exact node well below semantic noise.
        let vector = vec![
            result("Figma MCP tool-call quota"),
            result("c0 durable fact criteria"),
            result(query),
        ];

        let fused = reciprocal_rank_fusion(query, &keyword, &vector, 0.4, 60.0);

        assert_eq!(fused[0].name, query);
        assert!(
            (fused[0].similarity - 1.0).abs() < 1e-6,
            "exact match should score 1.0, got {}",
            fused[0].similarity
        );
    }

    #[test]
    fn rank_one_in_both_normalizes_to_one() {
        let keyword = vec![result("alpha"), result("beta")];
        let vector = vec![result("alpha"), result("gamma")];

        let fused = reciprocal_rank_fusion("unrelated query", &keyword, &vector, 0.4, 60.0);

        let alpha = fused.iter().find(|r| r.name == "alpha").unwrap();
        assert!(
            (alpha.similarity - 1.0).abs() < 1e-6,
            "rank-1 in both lists should normalize to 1.0, got {}",
            alpha.similarity
        );
    }

    #[test]
    fn single_list_hits_reflect_alpha_weighting() {
        // "kw" only appears in keyword results, "vec" only in vector results.
        let keyword = vec![result("kw")];
        let vector = vec![result("vec")];

        let fused = reciprocal_rank_fusion("unrelated query", &keyword, &vector, 0.4, 60.0);

        let kw = fused.iter().find(|r| r.name == "kw").unwrap();
        let vec = fused.iter().find(|r| r.name == "vec").unwrap();

        // keyword-only-#1 -> alpha, vector-only-#1 -> (1 - alpha).
        assert!((kw.similarity - 0.4).abs() < 1e-6, "got {}", kw.similarity);
        assert!(
            (vec.similarity - 0.6).abs() < 1e-6,
            "got {}",
            vec.similarity
        );
        // And the noise floor is well-separated from a perfect hit.
        assert!(vec.similarity < 1.0 && kw.similarity < 1.0);
    }

    fn candidate(name: &str, fused: f32, cosine: Option<f32>) -> HybridCandidate {
        HybridCandidate {
            name: name.to_string(),
            fused,
            cosine,
            keyword: false,
        }
    }

    fn with_keyword(mut c: HybridCandidate) -> HybridCandidate {
        c.keyword = true;
        c
    }

    const GATE: EntryGate = EntryGate {
        min_cosine: 0.865,
        min_cosine_with_keyword: 0.835,
    };

    #[test]
    fn keyword_support_lowers_the_cosine_floor() {
        let candidates = vec![
            with_keyword(candidate("path-precedence-ordering", 1.0, Some(0.852))),
            candidate("correction-zsh", 0.6, Some(0.855)),
            with_keyword(candidate("swift-programming-language", 0.9, Some(0.799))),
        ];

        let names: Vec<&str> =
            confident_entries(&candidates, "prioritize tools by reordering PATH", GATE, 3)
                .iter()
                .map(|c| c.name.as_str())
                .collect();

        assert_eq!(names, vec!["path-precedence-ordering"]);
    }

    #[test]
    fn keyword_floor_never_exceeds_the_plain_floor() {
        let gate = EntryGate {
            min_cosine: 0.8,
            min_cosine_with_keyword: 0.9,
        };
        let candidates = vec![with_keyword(candidate("x", 1.0, Some(0.85)))];

        assert_eq!(confident_entries(&candidates, "q", gate, 3).len(), 1);
    }

    #[test]
    fn confident_entries_drops_low_cosine_noise() {
        let candidates = vec![
            candidate("correction-zsh", 0.6, Some(0.855)),
            candidate("zsh-completion", 0.59, Some(0.84)),
        ];

        assert!(confident_entries(&candidates, "zzzzqqqqxxxx", GATE, 3).is_empty());
    }

    #[test]
    fn confident_entries_keeps_fused_order_and_fanout() {
        let candidates = vec![
            candidate("graph-database", 1.0, Some(0.893)),
            candidate("weak", 0.6, Some(0.80)),
            candidate("neo4j", 0.59, Some(0.89)),
            candidate("graph-store", 0.58, Some(0.88)),
            candidate("kuzu", 0.57, Some(0.87)),
        ];

        let names: Vec<&str> = confident_entries(&candidates, "graph database", GATE, 3)
            .iter()
            .map(|c| c.name.as_str())
            .collect();

        assert_eq!(names, vec!["graph-database", "neo4j", "graph-store"]);
    }

    #[test]
    fn confident_entries_accepts_exact_name_without_vector_score() {
        let candidates = vec![candidate("XState", 1.0, None)];

        assert_eq!(confident_entries(&candidates, " xstate ", GATE, 3).len(), 1);
    }

    #[test]
    fn confident_entries_rejects_keyword_only_partial_match() {
        let candidates = vec![with_keyword(candidate(
            "swift-programming-language",
            0.4,
            None,
        ))];

        assert!(confident_entries(&candidates, "unison language", GATE, 3).is_empty());
    }

    #[test]
    fn traverse_cypher_projects_the_name_into_its_own_step_before_distinct() {
        let cypher = traverse_cypher(2, "");

        assert!(cypher.contains(
            "WITH connected.name AS name \
             WITH DISTINCT name \
             RETURN name \
             LIMIT $limit"
        ));
        assert!(!cypher.contains("RETURN DISTINCT"));
        assert!(!cypher.contains("WITH DISTINCT connected.name"));
    }

    #[test]
    fn traverse_cypher_keeps_the_temporal_clause_and_depth() {
        let cypher = traverse_cypher(3, " AND connected.valid_at <= $as_of");

        assert!(cypher.contains("-[rels*1..3]->(connected)"));
        assert!(cypher.contains(" AND connected.valid_at <= $as_of"));
    }

    #[test]
    fn dedupe_names_collapses_repeats_and_keeps_first_seen_order() {
        let rows = vec![
            "claude-remote-handoff".to_string(),
            "ai-tooling".to_string(),
            "claude-remote-handoff".to_string(),
        ];

        assert_eq!(
            dedupe_names(rows),
            vec![
                "claude-remote-handoff".to_string(),
                "ai-tooling".to_string()
            ]
        );
        assert!(dedupe_names(Vec::new()).is_empty());
    }

    #[test]
    fn symmetric_inbound_cypher_is_inbound_and_limited_to_symmetric_types() {
        let cypher = symmetric_inbound_cypher("");

        assert!(cypher.contains("<-[:RELATED_TO|RELATES_TO|SAME_AS]-"));
        assert!(!cypher.contains("]->(connected"));
        for denied in WALK_DENY_RELS {
            assert!(!cypher.contains(denied), "{denied} must not be traversed");
        }
    }

    #[test]
    fn related_concept_names_cypher_requires_a_matched_neighbour() {
        let cypher = related_concept_names_cypher();

        assert!(
            !cypher.contains("OPTIONAL"),
            "an optional expand emits a NULL row that LIMIT counts and the caller discards"
        );
        assert!(cypher.contains("MATCH (c)-[:RELATES_TO|DEPENDS_ON|USES]-(related:Concept)"));
        assert!(cypher.contains("RETURN DISTINCT related.name AS name"));
        assert!(cypher.contains("LIMIT 10"));
    }

    #[test]
    fn scores_are_clamped_to_one() {
        let fused = reciprocal_rank_fusion("q", &[result("alpha")], &[result("alpha")], 0.4, 60.0);
        assert!(fused.iter().all(|r| r.similarity <= 1.0));
    }

    #[test]
    fn split_qualified_uses_context_namespaces_for_bare_names() {
        let ctx = vec!["tumble".to_string(), "global".to_string()];
        assert_eq!(split_qualified("supaeasy", &ctx), ("supaeasy", ctx.clone()));
    }

    #[test]
    fn split_qualified_resolves_namespace_prefix() {
        let ctx = vec!["global".to_string()];
        assert_eq!(
            split_qualified("tumble:supaeasy-discount", &ctx),
            ("supaeasy-discount", vec!["tumble".to_string()])
        );
        assert_eq!(
            split_qualified("solution-architect:sa-process", &ctx),
            ("sa-process", vec!["solution-architect".to_string()])
        );
    }

    #[test]
    fn split_qualified_leaves_names_with_odd_colons_alone() {
        let ctx = vec!["global".to_string()];
        for name in [":leading", "trailing:", "has space:x", "label: text"] {
            assert_eq!(split_qualified(name, &ctx), (name, ctx.clone()), "{name}");
        }
    }

    #[test]
    fn validate_rel_type_accepts_normal_names() {
        for ok in ["USES", "DEPENDS_ON", "HAS_PATCH", "_private", "a", "A1_b2"] {
            assert!(validate_rel_type(ok).is_ok(), "expected {ok:?} to be valid");
        }
    }

    #[test]
    fn validate_rel_type_rejects_cypher_injection_attempts() {
        for bad in [
            "X]->(n) DETACH DELETE n //",
            "USES) DETACH DELETE (a",
            "with space",
            "trailing-dash",
            "1STARTS_WITH_DIGIT",
            "",
            &"A".repeat(65),
        ] {
            assert!(
                validate_rel_type(bad).is_err(),
                "expected {bad:?} to be rejected"
            );
        }
    }

    // Regression for the DISCUSSED_IN dead-end bug: `relate` selects its Cypher
    // branch by whether the rel-type targets a KnowledgePatch. Both HAS_PATCH
    // and DISCUSSED_IN are concept -> patch (see main.rs extract indexing), so
    // both MUST take the KnowledgePatch-target branch. Before the fix,
    // DISCUSSED_IN fell through to the (b:Concept) branch, matched nothing, and
    // errored on every extracted concept.
    #[test]
    fn patch_targeting_rels_use_knowledgepatch_branch() {
        assert!(targets_patch("HAS_PATCH"), "HAS_PATCH targets a patch");
        assert!(
            targets_patch("DISCUSSED_IN"),
            "DISCUSSED_IN targets a patch (concept was discussed in a transcript patch)"
        );
    }

    #[test]
    fn concept_to_concept_rels_do_not_use_patch_branch() {
        for rel in ["RELATED_TO", "USES", "DEPENDS_ON", "CORRECTS"] {
            assert!(
                !targets_patch(rel),
                "{rel} is concept -> concept and must not take the patch branch"
            );
        }
    }

    // Guard against the two predicates drifting apart: every rel-type declared
    // as patch-targeting must actually select the patch branch.
    #[test]
    fn patch_target_rels_list_matches_predicate() {
        for rel in PATCH_TARGET_RELS {
            assert!(
                targets_patch(rel),
                "{rel} is in PATCH_TARGET_RELS but targets_patch() returned false"
            );
        }
    }

    #[tokio::test]
    async fn connect_to_gives_up_when_the_server_accepts_but_never_answers() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut accepted = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                accepted.push(socket);
            }
        });

        let uri = format!("bolt://{addr}");
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            connect_to(&uri, "neo4j", "unused"),
        )
        .await
        .expect("connect_to must not block indefinitely on an unresponsive host")
        .map(|_| ())
        .expect_err("connect_to must fail against a host that never answers");

        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "took {:?}",
            started.elapsed()
        );
        assert!(
            err.to_string().contains(&uri),
            "error should name the target: {err}"
        );
    }

    #[test]
    fn unreachable_message_names_the_target_and_distinguishes_a_stall_from_a_refusal() {
        let uri = "bolt://10.255.255.1:7687";

        let stalled = unreachable_message(uri, 5, &ProbeFailure::TimedOut);
        assert!(stalled.contains(uri), "{stalled}");
        assert!(stalled.contains("within 5s"), "{stalled}");

        let refused = unreachable_message(
            uri,
            5,
            &ProbeFailure::Rejected("authentication failure".to_string()),
        );
        assert!(refused.contains(uri), "{refused}");
        assert!(refused.contains("authentication failure"), "{refused}");
        assert!(
            !refused.contains("did not respond"),
            "a refusal must not be reported as a stall: {refused}"
        );
    }

    #[cfg(feature = "sessions")]
    fn turn_row(id: &str) -> Turn {
        Turn {
            turn_id: id.to_string(),
            session_id: "session".to_string(),
            namespace: "global".to_string(),
            role: "assistant".to_string(),
            text: String::new(),
            timestamp: String::new(),
            ..Turn::default()
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn turn_vector_candidate_pool_leaves_room_for_filtered_rows() {
        assert_eq!(turn_vector_candidate_k(1), 20_000);
        assert_eq!(turn_vector_candidate_k(10), 20_000);
        assert_eq!(turn_vector_candidate_k(1000), 40_000);

        for limit in [1usize, 5, 10, 20] {
            assert!(
                turn_vector_candidate_k(limit) >= (limit as i64) * 1_000,
                "the turn index holds six figures of vectors and the namespace filter runs \
                 after k, so a pool near the row limit returns almost none of the true \
                 nearest neighbours"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn turn_vector_search_rescores_candidates_exactly() {
        for filter_ns in [true, false] {
            let cypher = turn_vector_cypher(filter_ns);

            assert!(
                cypher.contains("$candidates, $embedding"),
                "the index call must take the candidate pool, not the row limit: {cypher}"
            );
            assert!(
                cypher.contains("vector.similarity.cosine(node.embedding, $embedding) AS score"),
                "quantized index scores order candidates wrongly; rescore exactly: {cypher}"
            );

            let order_at = cypher.find("ORDER BY score DESC").expect("exact ordering");
            let limit_at = cypher.find("LIMIT $limit").expect("row limit");
            assert!(order_at < limit_at, "order before cutting rows: {cypher}");

            if filter_ns {
                let filter_at = cypher
                    .find("WHERE node.namespace IN $namespaces")
                    .expect("namespace filter");
                assert!(
                    filter_at < limit_at,
                    "LIMIT must apply to the filtered rows: {cypher}"
                );
            }
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn semantic_only_turn_outranks_weak_keyword_rows() {
        let keyword: Vec<Turn> = (0..20).map(|i| turn_row(&format!("kw-{i}"))).collect();
        let vector = vec![turn_row("semantic-best"), turn_row("semantic-second")];

        let fused = fuse_turn_candidates("neo4j connection refused", &keyword, &vector, 10);
        let order: Vec<&str> = fused.iter().map(|(t, _)| t.turn_id.as_str()).collect();

        let best = order
            .iter()
            .position(|id| *id == "semantic-best")
            .expect("the rank-1 semantic hit must survive fusion");
        assert!(
            best <= 1,
            "a rank-1 semantic hit must not sit below a list of keyword rows: {order:?}"
        );
        assert!(
            order.contains(&"semantic-second"),
            "every semantic candidate was crowded out by keyword rows: {order:?}"
        );
        assert_eq!(fused.len(), 10, "the fused list must still fill the limit");
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_turn_tie_between_tiers_goes_to_the_semantic_hit() {
        let keyword = vec![turn_row("fuzzy-keyword-hit")];
        let vector = vec![turn_row("semantic-hit")];

        for _ in 0..8 {
            let fused = fuse_turn_candidates("reflector", &keyword, &vector, 10);
            let order: Vec<&str> = fused.iter().map(|(t, _)| t.turn_id.as_str()).collect();
            assert_eq!(
                order,
                vec!["semantic-hit", "fuzzy-keyword-hit"],
                "the keyword tier is fuzzy-expanded, so a tie must not be left to hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_turn_tie_inside_both_tiers_goes_to_the_newer_turn() {
        let mut newer = turn_row("newer");
        newer.timestamp = "2026-06-01T00:00:00Z".to_string();
        let mut older = turn_row("older");
        older.timestamp = "2026-01-01T00:00:00Z".to_string();

        let keyword = vec![newer.clone(), older.clone()];
        let vector = vec![older, newer];

        for _ in 0..8 {
            let fused = fuse_turn_candidates("q", &keyword, &vector, 10);
            let order: Vec<&str> = fused.iter().map(|(t, _)| t.turn_id.as_str()).collect();
            assert_eq!(
                order,
                vec!["newer", "older"],
                "swapped ranks score equally, so recency must settle it, not hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn turn_in_both_tiers_outranks_either_tier_alone() {
        let keyword = vec![turn_row("both"), turn_row("keyword-only")];
        let vector = vec![turn_row("semantic-only"), turn_row("both")];

        let fused = fuse_turn_candidates("q", &keyword, &vector, 10);
        let order: Vec<&str> = fused.iter().map(|(t, _)| t.turn_id.as_str()).collect();

        assert_eq!(order.first().copied(), Some("both"), "{order:?}");
        assert!(
            fused[0].1 > fused[1].1,
            "a hit in both tiers must score above a single-tier hit: {fused:?}"
        );
    }

    #[cfg(feature = "sessions")]
    fn reflection_row(id: &str) -> Reflection {
        Reflection {
            reflection_id: id.to_string(),
            turn_id: "turn".to_string(),
            session_id: "session".to_string(),
            namespace: "global".to_string(),
            text: String::new(),
            signature: None,
            timestamp: String::new(),
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn reflection_vector_candidate_pool_covers_the_whole_index() {
        assert_eq!(reflection_vector_candidate_k(1), 20_000);
        assert_eq!(reflection_vector_candidate_k(10), 20_000);
        assert_eq!(reflection_vector_candidate_k(1000), 40_000);

        for limit in [1usize, 5, 10, 20] {
            assert!(
                reflection_vector_candidate_k(limit) >= (limit as i64) * 1_000,
                "the namespace filter runs after k, and the smallest namespaces hold a \
                 fraction of a percent of the reflection index, so a pool near the row \
                 limit returns none of their rows"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn reflection_vector_search_rescores_candidates_exactly() {
        for filter_ns in [true, false] {
            let cypher = reflection_vector_cypher(filter_ns);

            assert!(
                cypher.contains("$candidates, $embedding"),
                "the index call must take the candidate pool, not the row limit: {cypher}"
            );
            assert!(
                cypher.contains("vector.similarity.cosine(node.embedding, $embedding) AS score"),
                "quantized index scores order candidates wrongly; rescore exactly: {cypher}"
            );

            let order_at = cypher.find("ORDER BY score DESC").expect("exact ordering");
            let limit_at = cypher.find("LIMIT $limit").expect("row limit");
            assert!(order_at < limit_at, "order before cutting rows: {cypher}");

            if filter_ns {
                let filter_at = cypher
                    .find("WHERE node.namespace IN $namespaces")
                    .expect("namespace filter");
                assert!(
                    filter_at < limit_at,
                    "LIMIT must apply to the filtered rows: {cypher}"
                );
            }
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn semantic_only_reflection_outranks_weak_keyword_rows() {
        let keyword: Vec<Reflection> = (0..20)
            .map(|i| reflection_row(&format!("kw-{i}")))
            .collect();
        let vector = vec![
            reflection_row("semantic-best"),
            reflection_row("semantic-second"),
        ];

        let fused = fuse_reflection_candidates("safari playback failure", &keyword, &vector, 10);
        let order: Vec<&str> = fused
            .iter()
            .map(|(r, _)| r.reflection_id.as_str())
            .collect();

        let best = order
            .iter()
            .position(|id| *id == "semantic-best")
            .expect("the rank-1 semantic hit must survive fusion");
        assert!(
            best <= 1,
            "a rank-1 semantic hit must not sit below a list of keyword rows: {order:?}"
        );
        assert!(
            order.contains(&"semantic-second"),
            "every semantic candidate was crowded out by keyword rows: {order:?}"
        );
        assert_eq!(fused.len(), 10, "the fused list must still fill the limit");
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_reflection_tie_between_tiers_goes_to_the_semantic_hit() {
        let keyword = vec![reflection_row("fuzzy-keyword-hit")];
        let vector = vec![reflection_row("semantic-hit")];

        for _ in 0..8 {
            let fused = fuse_reflection_candidates("reflector", &keyword, &vector, 10);
            let order: Vec<&str> = fused
                .iter()
                .map(|(r, _)| r.reflection_id.as_str())
                .collect();
            assert_eq!(
                order,
                vec!["semantic-hit", "fuzzy-keyword-hit"],
                "the keyword tier is fuzzy-expanded, so a tie must not be left to hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn a_reflection_tie_inside_both_tiers_goes_to_the_newer_reflection() {
        let mut newer = reflection_row("newer");
        newer.timestamp = "2026-06-01T00:00:00Z".to_string();
        let mut older = reflection_row("older");
        older.timestamp = "2026-01-01T00:00:00Z".to_string();

        let keyword = vec![newer.clone(), older.clone()];
        let vector = vec![older, newer];

        for _ in 0..8 {
            let fused = fuse_reflection_candidates("q", &keyword, &vector, 10);
            let order: Vec<&str> = fused
                .iter()
                .map(|(r, _)| r.reflection_id.as_str())
                .collect();
            assert_eq!(
                order,
                vec!["newer", "older"],
                "swapped ranks score equally, so recency must settle it, not hash order"
            );
        }
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn reflection_in_both_tiers_outranks_either_tier_alone() {
        let keyword = vec![reflection_row("both"), reflection_row("keyword-only")];
        let vector = vec![reflection_row("semantic-only"), reflection_row("both")];

        let fused = fuse_reflection_candidates("q", &keyword, &vector, 10);
        let order: Vec<&str> = fused
            .iter()
            .map(|(r, _)| r.reflection_id.as_str())
            .collect();

        assert_eq!(order.first().copied(), Some("both"), "{order:?}");
        assert!(
            fused[0].1 > fused[1].1,
            "a hit in both tiers must score above a single-tier hit: {fused:?}"
        );
    }

    fn owner(concept: &str, namespace: &str) -> PatchOwner {
        owner_with(concept, namespace, 1)
    }

    fn owner_with(concept: &str, namespace: &str, patch_count: usize) -> PatchOwner {
        PatchOwner {
            concept: concept.to_string(),
            namespace: namespace.to_string(),
            patch_count,
        }
    }

    fn ns(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn patch_owner_prefers_the_active_namespace_over_a_parent() {
        let owners = vec![
            owner("global-dues-notes", "global"),
            owner("marina-owner-identities", "condo"),
        ];

        assert_eq!(
            preferred_patch_owner(&owners, &ns(&["condo", "global"])),
            Some("marina-owner-identities".to_string())
        );
        assert_eq!(
            preferred_patch_owner(&owners, &ns(&["global"])),
            Some("global-dues-notes".to_string())
        );
    }

    #[test]
    fn patch_owner_breaks_namespace_ties_by_name_and_handles_no_owner() {
        let owners = vec![
            owner("zeta-concept", "condo"),
            owner("alpha-concept", "condo"),
        ];

        assert_eq!(
            preferred_patch_owner(&owners, &ns(&["condo", "global"])),
            Some("alpha-concept".to_string())
        );
        assert_eq!(preferred_patch_owner(&[], &ns(&["condo", "global"])), None);
    }

    #[test]
    fn patch_owner_prefers_the_specific_owner_over_a_catch_all() {
        let owners = vec![
            owner_with("global", "global", 285),
            owner_with("widget", "global", 41),
        ];

        assert_eq!(
            preferred_patch_owner(&owners, &ns(&["global"])),
            Some("widget".to_string())
        );
        assert_eq!(
            preferred_patch_owner(
                &[
                    owner_with("broad-topic", "gizmo", 107),
                    owner_with("gizmo-ep5", "gizmo", 6),
                ],
                &ns(&["gizmo", "global"])
            ),
            Some("gizmo-ep5".to_string())
        );
    }

    #[test]
    fn patch_owner_keeps_the_namespace_ahead_of_the_patch_count() {
        let owners = vec![
            owner_with("global-dues-notes", "global", 1),
            owner_with("condo", "condo", 90),
        ];

        assert_eq!(
            preferred_patch_owner(&owners, &ns(&["condo", "global"])),
            Some("condo".to_string())
        );
    }

    #[test]
    fn patch_owner_cypher_returns_the_owner_patch_count() {
        let cypher = patch_owner_cypher("");

        assert_eq!(
            cypher
                .matches("count{ (c)-[:HAS_PATCH|DISCUSSED_IN]->(:KnowledgePatch) } AS patch_count")
                .count(),
            2
        );
    }

    #[test]
    fn patch_owner_cypher_matches_patches_by_name_in_both_directions() {
        let cypher = patch_owner_cypher("");

        assert!(
            cypher.contains(
                "(c:Concept)-[:HAS_PATCH|DISCUSSED_IN]->(p:KnowledgePatch {name: $name})"
            )
        );
        assert!(cypher.contains("(c:Concept)<-[:CORRECTS]-(p:KnowledgePatch {name: $name})"));
        assert_eq!(cypher.matches("c.namespace IN $namespaces").count(), 2);
        assert_eq!(
            cypher
                .matches("(p.namespace IS NULL OR p.namespace IN $namespaces)")
                .count(),
            2
        );
    }

    #[test]
    fn patch_owner_cypher_applies_the_temporal_clause_to_the_patch() {
        let temporal = TemporalQuery::default();
        let cypher = patch_owner_cypher(&temporal.build_and_clause("p"));

        assert_eq!(cypher.matches("p.invalid_at IS NULL").count(), 2);
        assert_eq!(cypher.matches("p.expired_at IS NULL").count(), 2);
        assert_eq!(patch_owner_cypher("").matches("p.invalid_at").count(), 0);
    }

    #[test]
    fn patch_by_name_cypher_matches_the_exact_name_and_keeps_the_temporal_clause() {
        let temporal = TemporalQuery::default();
        let cypher = patch_by_name_cypher(&temporal.build_and_clause("p"));

        assert!(cypher.contains("MATCH (p:KnowledgePatch {name: $name})"));
        assert!(cypher.contains("(p.namespace IS NULL OR p.namespace IN $namespaces)"));
        assert!(cypher.contains("p.invalid_at IS NULL"));
        assert!(cypher.contains("p.content AS content"));
        assert!(!cypher.contains("CONTAINS"));
        assert!(!patch_by_name_cypher("").contains("p.invalid_at"));
    }

    #[test]
    fn namespace_rank_orders_by_search_position_and_sinks_unknown_namespaces() {
        let search = ns(&["condo", "global"]);

        assert_eq!(namespace_rank("condo", &search), 0);
        assert_eq!(namespace_rank("global", &search), 1);
        assert_eq!(namespace_rank("gizmo", &search), usize::MAX);
    }

    fn ft(name: &str, similarity: f32) -> SearchResult {
        SearchResult {
            name: name.to_string(),
            namespace: "storefront".to_string(),
            description: None,
            similarity,
        }
    }

    #[test]
    fn a_term_the_substring_query_misses_is_resolved_by_fulltext() {
        let fulltext = [ft("holiday-badge-scheduling", 19.52)];
        assert_eq!(
            classify_extracted_concept("holiday-scheduling", &[], &fulltext),
            ExtractedConcept::Known("holiday-badge-scheduling".to_string())
        );
    }

    #[test]
    fn a_term_no_tier_resolves_stays_a_gap() {
        let fulltext = [
            ft("streak-calculator-holiday-rules", 8.4),
            ft("holiday-rest-days", 6.1),
        ];
        assert_eq!(
            classify_extracted_concept("christmas", &[], &fulltext),
            ExtractedConcept::Gap
        );
        assert_eq!(
            classify_extracted_concept("christmas", &[], &[]),
            ExtractedConcept::Gap
        );
    }

    #[test]
    fn patch_fulltext_cypher_filters_the_namespace_and_keeps_the_temporal_clause() {
        let temporal = TemporalQuery::default();
        let cypher = patch_fulltext_cypher(&temporal.build_and_clause("node"));

        assert!(cypher.contains("queryNodes('patch_fulltext', $query)"));
        assert!(cypher.contains("(node.namespace IS NULL OR node.namespace IN $namespaces)"));
        assert!(cypher.contains("node.invalid_at IS NULL"));
        assert!(cypher.contains("node.expired_at IS NULL"));
        assert!(!patch_fulltext_cypher("").contains("node.invalid_at"));
    }

    #[test]
    fn a_natural_language_phrasing_of_a_patch_name_enters_that_patch() {
        let matches = [ft("juniper-unit8-2026-arrears", 19.82)];

        assert_eq!(
            patch_fulltext_entry("juniper unit 8 arrears", &matches),
            Some(FulltextEntry {
                name: "juniper-unit8-2026-arrears".to_string(),
                score: 19.82,
                commit: true,
            })
        );
        assert_eq!(
            patch_fulltext_entry("juniper arrears", &matches),
            Some(FulltextEntry {
                name: "juniper-unit8-2026-arrears".to_string(),
                score: 19.82,
                commit: true,
            })
        );
    }

    #[test]
    fn a_patch_name_matching_only_some_query_terms_is_not_entered() {
        let matches = [ft("juniper-unit8-2026-dues", 21.42)];

        assert!(fulltext_entry("juniper unit 8 arrears", &matches).is_some());
        assert_eq!(
            patch_fulltext_entry("juniper unit 8 arrears", &matches),
            None
        );
        assert_eq!(patch_fulltext_entry("juniper unit 8 arrears", &[]), None);
    }

    #[test]
    fn a_patch_the_query_names_is_surfaced_alongside_a_successful_walk() {
        let matches = [ft("juniper-unit8-2026-arrears", 19.82)];
        let best = FulltextEntry {
            name: "juniper-unit8-2026-arrears".to_string(),
            score: 19.82,
            commit: true,
        };

        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &[], false),
            Some((best.clone(), PatchRole::Additional))
        );
        assert_eq!(
            patch_fulltext_surface("juniper", &matches, &[], false),
            Some((
                FulltextEntry {
                    name: "juniper-unit8-2026-arrears".to_string(),
                    score: 19.82,
                    commit: true,
                },
                PatchRole::Additional
            ))
        );
        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &[], true),
            Some((best, PatchRole::Entry))
        );
    }

    #[test]
    fn a_term_naming_several_patches_is_not_surfaced_alongside_a_successful_walk() {
        let matches = [
            ft("shopify-collective", 9.15),
            ft("shopify-store-migration", 8.24),
            ft("shopify-theme-align", 8.24),
        ];

        assert_eq!(
            patch_fulltext_surface("shopify", &matches, &[], false),
            None
        );
        assert_eq!(
            patch_fulltext_surface("shopify", &matches, &[], true),
            Some((
                FulltextEntry {
                    name: "shopify-collective".to_string(),
                    score: 9.15,
                    commit: true,
                },
                PatchRole::Entry
            ))
        );
    }

    #[test]
    fn a_patch_named_only_from_its_tail_is_not_surfaced_alongside_a_successful_walk() {
        for (query, name, score) in [
            ("config", "bandstand-v2-dev-config", 13.22),
            ("testing", "gizmo-tab-bar-hit-testing", 11.21),
            ("security", "gizmo-native-security-perf-hardening", 11.21),
            ("insight", "affinity-rfq-preprocessing-insight", 13.22),
            ("sets", "bandstand-pr259-gift-sets-merge", 12.13),
            (
                "email",
                "bandstand-shipping-emails-shopify-native-2026-11-03",
                1.48,
            ),
            (
                "webhook",
                "bandstand-tracking-page-webhooks-live-2026-11-05",
                1.92,
            ),
            ("react", "fast-simon-kit-react19", 1.98),
        ] {
            let matches = [ft(name, score)];
            assert!(
                !query_anchors_patch_name(query, name),
                "{query} should not anchor {name}"
            );
            assert_eq!(
                patch_fulltext_surface(query, &matches, &[], false),
                None,
                "{query} -> {name}"
            );
        }
    }

    #[test]
    fn a_patch_whose_name_starts_with_a_query_term_anchors_at_every_phrasing() {
        for (query, name) in [
            ("juniper", "juniper-unit8-2026-arrears"),
            ("juniper arrears", "juniper-unit8-2026-arrears"),
            ("juniper unit 8 arrears", "juniper-unit8-2026-arrears"),
            ("juniper unit8 2026 arrears", "juniper-unit8-2026-arrears"),
            ("frontend", "frontend-aesthetics"),
            ("omniwm", "omniwm-collapsed-bar-fix"),
            ("home-server retired", "home-server-retired-2026-11-27"),
            (
                "widget staging preview per market",
                "widget-staging-preview-per-market",
            ),
            ("asana-api", "asana-prefer-api-not-browser"),
            ("wl-copy", "wl-copy-from-claude-bash"),
        ] {
            assert!(
                query_anchors_patch_name(query, name),
                "{query} should anchor {name}"
            );
        }
    }

    #[test]
    fn a_query_term_matching_only_part_of_the_leading_name_token_does_not_anchor() {
        assert!(!query_anchors_patch_name("band", "bandstand-v2-dev-config"));
        assert!(!query_anchors_patch_name("", "juniper-unit8-2026-arrears"));
        assert!(!query_anchors_patch_name("juniper", ""));
    }

    #[test]
    fn a_patch_committing_on_score_alone_cannot_borrow_another_rows_anchor() {
        let matches = [
            ft("juniper-unit8-2026-dues", FULLTEXT_COMMIT_SCORE + 10.0),
            ft("juniper-unit8-2026-arrears", 19.83),
        ];

        assert_eq!(
            patch_fulltext_entry("juniper unit 8 arrears", &matches),
            Some(FulltextEntry {
                name: "juniper-unit8-2026-dues".to_string(),
                score: FULLTEXT_COMMIT_SCORE + 10.0,
                commit: true,
            })
        );
        assert_eq!(
            matches
                .iter()
                .filter(|m| query_anchors_patch_name("juniper unit 8 arrears", &m.name))
                .count(),
            1
        );
        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &[], false),
            None
        );
    }

    #[test]
    fn a_patch_the_walk_already_printed_is_not_surfaced_again() {
        let matches = [ft("juniper-unit8-2026-arrears", 19.82)];
        let shown = ["juniper-unit8-2026-arrears".to_string()];

        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &shown, false),
            None
        );
        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &shown, true),
            None
        );
    }

    #[test]
    fn a_patch_name_matching_only_some_query_terms_is_surfaced_in_neither_role() {
        let matches = [ft("juniper-unit8-2026-dues", 21.42)];

        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &[], false),
            None
        );
        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &matches, &[], true),
            None
        );

        let on_score_alone = [ft("juniper-unit8-2026-dues", FULLTEXT_COMMIT_SCORE)];

        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &on_score_alone, &[], false),
            None
        );
        assert_eq!(
            patch_fulltext_surface("juniper unit 8 arrears", &on_score_alone, &[], true),
            Some((
                FulltextEntry {
                    name: "juniper-unit8-2026-dues".to_string(),
                    score: FULLTEXT_COMMIT_SCORE,
                    commit: true,
                },
                PatchRole::Entry
            ))
        );
    }

    #[test]
    fn a_fulltext_hit_that_does_not_commit_stays_a_gap() {
        let fulltext = [ft("cart-tier-config", 8.9)];

        assert!(fulltext_entry("cart tier variant config", &fulltext).is_some());
        assert_eq!(
            classify_extracted_concept("cart tier variant config", &[], &fulltext),
            ExtractedConcept::Gap
        );
    }

    #[test]
    fn a_substring_hit_still_decides_and_keeps_its_own_ordering() {
        let substring = ["crontab-safety".to_string(), "cron".to_string()];
        let fulltext = [ft("cron", 99.0)];
        assert_eq!(
            classify_extracted_concept("cron", &substring, &fulltext),
            ExtractedConcept::Known("crontab-safety".to_string())
        );
        assert_eq!(
            classify_extracted_concept("cron", &substring, &[]),
            ExtractedConcept::Known("crontab-safety".to_string())
        );
    }

    #[test]
    fn a_name_holding_every_query_token_commits() {
        let matches = [ft("holiday-badge-scheduling", 19.52)];
        let entry = fulltext_entry("holiday-scheduling", &matches).unwrap();
        assert_eq!(entry.name, "holiday-badge-scheduling");
        assert!(entry.commit);
    }

    #[test]
    fn a_term_absent_from_every_name_is_still_a_gap() {
        let matches = [
            ft("streak-calculator-holiday-rules", 8.4),
            ft("holiday-rest-days", 6.1),
        ];
        assert_eq!(fulltext_entry("christmas", &matches), None);
    }

    #[test]
    fn no_fulltext_rows_is_a_gap() {
        assert_eq!(fulltext_entry("holiday-scheduling", &[]), None);
    }

    #[test]
    fn a_partial_token_match_below_the_commit_score_does_not_commit() {
        let matches = [ft("holiday-badge-rules", 12.0)];
        let entry = fulltext_entry("holiday badge scheduling", &matches).unwrap();
        assert_eq!(entry.name, "holiday-badge-rules");
        assert!(!entry.commit);
    }

    #[test]
    fn a_partial_token_match_commits_once_it_clears_the_score() {
        let matches = [ft("holiday-badge-rules", FULLTEXT_COMMIT_SCORE)];
        let entry = fulltext_entry("holiday badge scheduling", &matches).unwrap();
        assert!(entry.commit);
    }

    #[test]
    fn a_minority_token_match_is_rejected_outright() {
        let matches = [ft("holiday-rest-days", 90.0)];
        assert_eq!(
            fulltext_entry("holiday badge scheduling logic", &matches),
            None
        );
    }

    #[test]
    fn the_first_name_clearing_the_token_bar_wins() {
        let matches = [
            ft("holiday-rest-days", 30.0),
            ft("holiday-badge-scheduling", 20.0),
        ];
        let entry = fulltext_entry("holiday-scheduling", &matches).unwrap();
        assert_eq!(entry.name, "holiday-badge-scheduling");
        assert!(entry.commit);
    }

    #[test]
    fn a_single_token_query_commits_on_a_substring_name() {
        let matches = [ft("shopify-discounts", 11.0)];
        let entry = fulltext_entry("discounts", &matches).unwrap();
        assert_eq!(entry.name, "shopify-discounts");
        assert!(entry.commit);
    }

    #[test]
    fn concept_fulltext_limits_rows_after_filtering_by_namespace() {
        let cypher = concept_fulltext_cypher();

        assert!(
            !cypher.contains("{limit:"),
            "the index call caps Lucene's top-N before the namespace filter, so \
             in-namespace rows are dropped for rows the caller cannot see: {cypher}"
        );

        let filter_at = cypher
            .find("WHERE node.namespace IN $namespaces")
            .expect("namespace filter");
        let limit_at = cypher.rfind("LIMIT $limit").expect("row limit");

        assert!(
            filter_at < limit_at,
            "LIMIT must apply to the filtered rows: {cypher}"
        );
    }

    #[test]
    fn rejection_note_reports_the_keyword_floor_that_was_applied() {
        let closest = with_keyword(candidate("slack-unread-dom-polling", 1.0, Some(0.832)));

        let note = entry_rejection_note(
            "slack unread dom polling brazil winter holidays tax",
            &closest,
            GATE,
        );

        assert_eq!(
            note,
            "(hybrid: no confident match for 'slack unread dom polling brazil winter holidays tax'; \
             closest 'slack-unread-dom-polling' [cos: 0.832 < 0.835, keyword])"
        );
        assert!(!note.contains("0.865"));
    }

    #[test]
    fn rejection_note_reports_the_plain_floor_without_keyword_support() {
        let closest = candidate("widget-preorder-app-servers", 1.0, Some(0.859));

        assert_eq!(
            entry_rejection_note("widget server status report", &closest, GATE),
            "(hybrid: no confident match for 'widget server status report'; \
             closest 'widget-preorder-app-servers' [cos: 0.859 < 0.865])"
        );
    }

    #[test]
    fn rejection_note_floor_matches_what_the_gate_rejected() {
        for closest in [
            candidate("plain", 1.0, Some(0.80)),
            with_keyword(candidate("supported", 1.0, Some(0.80))),
        ] {
            let floor = GATE.floor_for(&closest);

            assert!(confident_entries(&[closest.clone()], "unrelated query", GATE, 3).is_empty());
            assert!(
                entry_rejection_note("unrelated query", &closest, GATE)
                    .contains(&format!("< {floor:.3}")),
                "note must quote the floor the gate used for {}",
                closest.name
            );
        }
    }

    #[test]
    fn closest_candidate_picks_higher_cosine_under_one_floor_and_skips_rows_without_cosine() {
        let candidates = vec![
            candidate("kw-only", 0.4, None),
            candidate("near", 0.3, Some(0.83)),
            candidate("nearer", 0.2, Some(0.85)),
        ];

        assert_eq!(closest_candidate(&candidates, GATE).unwrap().name, "nearer");
        assert!(closest_candidate(&[candidate("kw-only", 0.4, None)], GATE).is_none());
    }

    #[test]
    fn closest_candidate_ranks_by_distance_from_the_floor_the_gate_would_apply() {
        let candidates = vec![
            candidate("memory-migration-to-graph", 0.6, Some(0.859)),
            with_keyword(candidate("systemd-service-claude", 0.9, Some(0.832))),
        ];

        assert!(confident_entries(&candidates, "neo4j systemd claude code", GATE, 3).is_empty());
        assert_eq!(
            closest_candidate(&candidates, GATE).unwrap().name,
            "systemd-service-claude"
        );
    }

    #[test]
    fn closest_candidate_keeps_the_better_fused_row_when_margins_tie() {
        let candidates = vec![
            with_keyword(candidate("better-fused", 0.9, Some(0.83))),
            with_keyword(candidate("worse-fused", 0.6, Some(0.83))),
        ];

        assert_eq!(
            closest_candidate(&candidates, GATE).unwrap().name,
            "better-fused"
        );
    }

    #[test]
    fn rejection_note_names_the_candidate_nearest_to_admission() {
        let candidates = vec![
            candidate("memory-migration-to-graph", 0.6, Some(0.859)),
            with_keyword(candidate("systemd-service-claude", 0.9, Some(0.832))),
        ];
        let closest = closest_candidate(&candidates, GATE).unwrap();

        assert_eq!(
            entry_rejection_note("neo4j systemd claude code", closest, GATE),
            "(hybrid: no confident match for 'neo4j systemd claude code'; \
             closest 'systemd-service-claude' [cos: 0.832 < 0.835, keyword])"
        );
    }

    #[test]
    fn inbound_neighbours_join_a_directed_traversal_that_already_found_something() {
        let primary = vec!["claude-session".to_string(), "claude".to_string()];
        let inbound = vec!["hostname-and-cwd-check".to_string()];

        assert_eq!(
            merge_symmetric_connections(primary, inbound, 200),
            vec![
                "claude-session".to_string(),
                "claude".to_string(),
                "hostname-and-cwd-check".to_string(),
            ]
        );
    }

    #[test]
    fn merge_supplies_inbound_neighbours_when_directed_traversal_is_empty() {
        let inbound = vec![
            "bfcm-sitewide-discount-sale".to_string(),
            "bfcm-discount-deactivation".to_string(),
            "bfcm-sitewide-discount-sale".to_string(),
        ];

        assert_eq!(
            merge_symmetric_connections(Vec::new(), inbound, 200),
            vec![
                "bfcm-sitewide-discount-sale".to_string(),
                "bfcm-discount-deactivation".to_string(),
            ]
        );
    }

    #[test]
    fn merge_keeps_one_entry_per_name_across_both_directions() {
        let primary = vec!["shared".to_string(), "outbound-only".to_string()];
        let inbound = vec!["shared".to_string(), "inbound-only".to_string()];

        assert_eq!(
            merge_symmetric_connections(primary, inbound, 200),
            vec![
                "shared".to_string(),
                "outbound-only".to_string(),
                "inbound-only".to_string(),
            ]
        );
    }

    #[test]
    fn merge_respects_the_walk_limit_and_stays_empty_without_candidates() {
        let inbound = vec!["a".to_string(), "b".to_string(), "c".to_string()];

        assert_eq!(
            merge_symmetric_connections(Vec::new(), inbound.clone(), 2),
            vec!["a".to_string(), "b".to_string()]
        );
        assert_eq!(
            merge_symmetric_connections(vec!["p".to_string()], inbound, 2),
            vec!["p".to_string(), "a".to_string()]
        );
        assert!(merge_symmetric_connections(Vec::new(), Vec::new(), 200).is_empty());
    }
}
