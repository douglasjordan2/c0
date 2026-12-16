use anyhow::Result;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct ProjectConfig {
    pub namespace: String,
    #[serde(default)]
    pub parent_namespace: Option<String>,
    #[serde(default = "default_inherit")]
    pub inherit_global: bool,
    #[serde(default)]
    pub project_type: Option<String>,
    #[serde(default)]
    pub neo4j: Option<Neo4jTarget>,
}

#[derive(Debug, Deserialize, Clone, PartialEq, Eq)]
pub struct Neo4jTarget {
    pub uri: String,
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub password_file: Option<String>,
    #[serde(skip)]
    pub source: Option<PathBuf>,
}

impl Neo4jTarget {
    pub fn password(&self) -> Result<Option<String>> {
        let Some(raw) = self.password_file.as_deref() else {
            return Ok(None);
        };
        let path = match (raw.strip_prefix("~/"), dirs::home_dir()) {
            (Some(rest), Some(home)) => home.join(rest),
            _ => PathBuf::from(raw),
        };
        let content = std::fs::read_to_string(&path)
            .map_err(|e| anyhow::anyhow!("reading neo4j password_file {}: {e}", path.display()))?;
        Ok(Some(content.trim().to_string()))
    }
}

pub fn home_neo4j_target() -> Option<Neo4jTarget> {
    let config_file = dirs::home_dir()?.join(".c0").join("config.toml");
    let mut target = read_config(&config_file).ok()?.neo4j?;
    target.source = Some(config_file);
    Some(target)
}

pub fn project_neo4j_target() -> Option<Neo4jTarget> {
    let cwd = std::env::current_dir().ok()?;
    project_neo4j_target_from(&cwd)
}

pub fn project_neo4j_target_from(start: &Path) -> Option<Neo4jTarget> {
    let home = dirs::home_dir();
    let mut dir = Some(start);
    while let Some(d) = dir {
        if home.as_deref() == Some(d) {
            dir = d.parent();
            continue;
        }
        let config_file = d.join(".c0").join("config.toml");
        if config_file.exists()
            && let Ok(config) = read_config(&config_file)
            && let Some(mut target) = config.neo4j
        {
            target.source = Some(config_file);
            return Some(target);
        }
        dir = d.parent();
    }
    None
}

fn default_inherit() -> bool {
    true
}

#[derive(Debug, Deserialize, Clone)]
pub struct GlobalConfig {
    #[serde(default)]
    pub ollama: OllamaConfig,
    #[serde(default)]
    pub semantic: SemanticSettings,
    #[serde(default)]
    pub claude: ClaudeConfig,
    #[serde(default)]
    pub extraction: ExtractionSettings,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ExtractionSettings {
    #[serde(default = "default_concept_extraction_enabled")]
    pub enabled: bool,
    #[serde(default = "default_concept_extraction_model")]
    pub model: String,
    #[serde(default = "default_concept_extraction_max_concepts")]
    pub max_concepts: usize,
    #[serde(default = "default_concept_extraction_queue_unknown")]
    pub queue_unknown: bool,
    #[serde(default = "default_concept_extraction_timeout")]
    pub timeout_secs: u64,
    /// Per-topic namespace routing knobs, grouped under `[extraction.routing]`.
    #[serde(default)]
    pub routing: RoutingSettings,
}

impl Default for ExtractionSettings {
    fn default() -> Self {
        Self {
            enabled: default_concept_extraction_enabled(),
            model: default_concept_extraction_model(),
            max_concepts: default_concept_extraction_max_concepts(),
            queue_unknown: default_concept_extraction_queue_unknown(),
            timeout_secs: default_concept_extraction_timeout(),
            routing: RoutingSettings::default(),
        }
    }
}

/// `[extraction.routing]`: route each extracted concept into a topic-derived
/// namespace drawn from the session's OWN namespace ancestry (self + parent
/// chain + `global`) plus the explicit `known_namespaces` allow-list. Scoping
/// to ancestry makes cross-project namespace writes impossible by construction.
#[derive(Debug, Deserialize, Clone)]
pub struct RoutingSettings {
    /// Turn per-topic routing on. Opt-in; default preserves the legacy
    /// one-namespace-per-source behavior.
    #[serde(default = "default_per_topic_namespace")]
    pub enabled: bool,
    /// Extra namespaces the router may write into beyond the session's own
    /// ancestry — an explicit cross-cutting allow-list (e.g. a shared
    /// `reference` bucket). A classifier label matching none of ancestry-or-
    /// allow-list falls back to the source namespace; peer projects are never
    /// reachable.
    #[serde(default)]
    pub known_namespaces: Vec<String>,
}

impl Default for RoutingSettings {
    fn default() -> Self {
        Self {
            enabled: default_per_topic_namespace(),
            known_namespaces: Vec::new(),
        }
    }
}

fn default_concept_extraction_enabled() -> bool {
    true
}

fn default_concept_extraction_model() -> String {
    "haiku".to_string()
}

fn default_concept_extraction_max_concepts() -> usize {
    3
}

fn default_concept_extraction_queue_unknown() -> bool {
    true
}

fn default_concept_extraction_timeout() -> u64 {
    90
}

fn default_per_topic_namespace() -> bool {
    false
}

#[derive(Debug, Deserialize, Clone)]
pub struct ClaudeConfig {
    #[serde(default = "default_claude_enabled")]
    pub enabled: bool,
    #[serde(default = "default_llm_provider")]
    pub provider: String,
    #[serde(default = "default_classification_model")]
    pub classification_model: String,
    #[serde(default = "default_extraction_model")]
    pub extraction_model: String,
    #[serde(default = "default_enrichment_model")]
    pub enrichment_model: String,
    #[serde(default = "default_claude_timeout")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub max_budget_usd: Option<f64>,
    #[serde(default)]
    pub reflector_session_file: Option<String>,
    #[serde(default)]
    pub binaries: LlmBinaries,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub enrichment_provider: Option<String>,
    #[serde(default)]
    pub classification_provider: Option<String>,
    #[serde(default)]
    pub extraction_provider: Option<String>,
    #[serde(default)]
    pub concept_extraction_provider: Option<String>,
}

impl ClaudeConfig {
    pub fn resolved_api_key(&self) -> Option<String> {
        std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| self.api_key.clone().filter(|s| !s.is_empty()))
    }

    pub fn provider_for(&self, task: &str) -> String {
        let override_value = match task {
            "enrichment" => self.enrichment_provider.as_ref(),
            "classification" => self.classification_provider.as_ref(),
            "extraction" => self.extraction_provider.as_ref(),
            "concept_extraction" => self.concept_extraction_provider.as_ref(),
            _ => None,
        };
        override_value.cloned().unwrap_or_else(|| {
            if self.enabled {
                self.provider.clone()
            } else {
                "ollama".to_string()
            }
        })
    }
}

impl Default for ClaudeConfig {
    fn default() -> Self {
        Self {
            enabled: default_claude_enabled(),
            provider: default_llm_provider(),
            classification_model: default_classification_model(),
            extraction_model: default_extraction_model(),
            enrichment_model: default_enrichment_model(),
            timeout_secs: default_claude_timeout(),
            max_budget_usd: None,
            reflector_session_file: None,
            binaries: LlmBinaries::default(),
            api_key: None,
            enrichment_provider: None,
            classification_provider: None,
            extraction_provider: None,
            concept_extraction_provider: None,
        }
    }
}

fn default_claude_enabled() -> bool {
    false
}

fn default_llm_provider() -> String {
    "claude".to_string()
}

fn default_classification_model() -> String {
    "sonnet".to_string()
}

fn default_extraction_model() -> String {
    "sonnet".to_string()
}

fn default_enrichment_model() -> String {
    "haiku".to_string()
}

fn default_claude_timeout() -> u64 {
    120
}

#[derive(Debug, Deserialize, Clone)]
pub struct LlmBinaries {
    #[serde(default = "default_claude_binary")]
    pub claude: String,
    #[serde(default = "default_droid_binary")]
    pub droid: String,
    #[serde(default = "default_codex_binary")]
    pub codex: String,
    #[serde(default = "default_kilo_binary")]
    pub kilo: String,
    #[serde(default = "default_gemini_binary")]
    pub gemini: String,
}

impl Default for LlmBinaries {
    fn default() -> Self {
        Self {
            claude: default_claude_binary(),
            droid: default_droid_binary(),
            codex: default_codex_binary(),
            kilo: default_kilo_binary(),
            gemini: default_gemini_binary(),
        }
    }
}

fn default_claude_binary() -> String {
    "claude".to_string()
}

fn default_droid_binary() -> String {
    "droid".to_string()
}

fn default_codex_binary() -> String {
    "codex".to_string()
}

fn default_kilo_binary() -> String {
    "kilocode".to_string()
}

fn default_gemini_binary() -> String {
    "gemini".to_string()
}

#[derive(Debug, Deserialize, Clone)]
pub struct OllamaConfig {
    #[serde(default = "default_ollama_host")]
    pub host: String,
    #[serde(default = "default_ollama_model")]
    pub model: String,
    #[serde(default = "default_ollama_timeout")]
    pub timeout_ms: u64,
    #[serde(default = "default_reflector_model")]
    pub reflector_model: String,
    #[serde(default = "default_ollama_enrichment_model")]
    pub enrichment_model: String,
    #[serde(default = "default_ollama_extraction_model")]
    pub extraction_model: String,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            host: default_ollama_host(),
            model: default_ollama_model(),
            timeout_ms: default_ollama_timeout(),
            reflector_model: default_reflector_model(),
            enrichment_model: default_ollama_enrichment_model(),
            extraction_model: default_ollama_extraction_model(),
        }
    }
}

fn default_ollama_host() -> String {
    "http://localhost:11434".to_string()
}

fn default_ollama_model() -> String {
    "nomic-embed-text".to_string()
}

fn default_ollama_timeout() -> u64 {
    5000
}

fn default_reflector_model() -> String {
    "hermes3:8b".to_string()
}

fn default_ollama_enrichment_model() -> String {
    "qwen2.5:14b".to_string()
}

fn default_ollama_extraction_model() -> String {
    "qwen2.5:14b".to_string()
}

#[derive(Debug, Deserialize, Clone)]
pub struct SemanticSettings {
    #[serde(default = "default_semantic_enabled")]
    pub enabled: bool,
    #[serde(default = "default_semantic_threshold")]
    pub default_threshold: f32,
    #[serde(default = "default_fallback_to_regex")]
    pub fallback_to_regex: bool,
    #[serde(default = "default_query_floor_threshold")]
    pub query_floor_threshold: f32,
    #[serde(default = "default_walk_entry_threshold")]
    pub walk_entry_threshold: f32,
    #[serde(default = "default_walk_entry_keyword_threshold")]
    pub walk_entry_keyword_threshold: f32,
}

impl Default for SemanticSettings {
    fn default() -> Self {
        Self {
            enabled: default_semantic_enabled(),
            default_threshold: default_semantic_threshold(),
            fallback_to_regex: default_fallback_to_regex(),
            query_floor_threshold: default_query_floor_threshold(),
            walk_entry_threshold: default_walk_entry_threshold(),
            walk_entry_keyword_threshold: default_walk_entry_keyword_threshold(),
        }
    }
}

fn default_walk_entry_threshold() -> f32 {
    0.865
}

fn default_walk_entry_keyword_threshold() -> f32 {
    0.835
}

fn default_semantic_enabled() -> bool {
    true
}

fn default_semantic_threshold() -> f32 {
    0.75
}

fn default_fallback_to_regex() -> bool {
    true
}

fn default_query_floor_threshold() -> f32 {
    0.3
}

#[derive(Debug, Clone)]
pub struct SemanticConfig {
    pub enabled: bool,
    pub ollama_host: String,
    pub ollama_model: String,
    pub ollama_timeout_ms: u64,
    pub default_threshold: f32,
    pub fallback_to_regex: bool,
    pub reflector_model: String,
    pub ollama_enrichment_model: String,
    pub ollama_extraction_model: String,
    pub query_floor_threshold: f32,
    pub walk_entry_threshold: f32,
    pub walk_entry_keyword_threshold: f32,
    pub claude: ClaudeConfig,
}

impl SemanticConfig {
    pub fn load() -> Self {
        let global_config = load_global_config();
        Self {
            enabled: global_config.semantic.enabled,
            ollama_host: global_config.ollama.host,
            ollama_model: global_config.ollama.model,
            ollama_timeout_ms: global_config.ollama.timeout_ms,
            default_threshold: global_config.semantic.default_threshold,
            fallback_to_regex: global_config.semantic.fallback_to_regex,
            reflector_model: global_config.ollama.reflector_model,
            ollama_enrichment_model: global_config.ollama.enrichment_model,
            ollama_extraction_model: global_config.ollama.extraction_model,
            query_floor_threshold: global_config.semantic.query_floor_threshold,
            walk_entry_threshold: global_config.semantic.walk_entry_threshold,
            walk_entry_keyword_threshold: global_config.semantic.walk_entry_keyword_threshold,
            claude: global_config.claude,
        }
    }

    pub fn model_for(&self, task: &str, provider: &str) -> String {
        if provider.eq_ignore_ascii_case("gemini") {
            return String::new();
        }
        let is_ollama = provider.eq_ignore_ascii_case("ollama");
        match (task, is_ollama) {
            ("enrichment", true) => self.ollama_enrichment_model.clone(),
            ("classification", true) => self.reflector_model.clone(),
            ("extraction", true) => self.ollama_extraction_model.clone(),
            ("enrichment", false) => self.claude.enrichment_model.clone(),
            ("classification", false) => self.claude.classification_model.clone(),
            ("extraction", false) => self.claude.extraction_model.clone(),
            _ => self.claude.extraction_model.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExtractionConfig {
    pub enabled: bool,
    pub model: String,
    pub max_concepts: usize,
    pub queue_unknown: bool,
    pub timeout_secs: u64,
    pub routing: RoutingConfig,
}

/// Runtime view of `[extraction.routing]`. Kept as its own struct so the
/// routing knobs travel together and `ExtractionConfig` stays under clippy's
/// `struct_excessive_bools` limit.
#[derive(Debug, Clone)]
pub struct RoutingConfig {
    pub enabled: bool,
    pub known_namespaces: Vec<String>,
}

impl ExtractionConfig {
    pub fn load() -> Self {
        let global_config = load_global_config();
        Self {
            enabled: global_config.extraction.enabled,
            model: global_config.extraction.model,
            max_concepts: global_config.extraction.max_concepts,
            queue_unknown: global_config.extraction.queue_unknown,
            timeout_secs: global_config.extraction.timeout_secs,
            routing: RoutingConfig {
                enabled: global_config.extraction.routing.enabled,
                known_namespaces: global_config.extraction.routing.known_namespaces,
            },
        }
    }
}

fn load_global_config() -> GlobalConfig {
    let config_path = dirs::home_dir().map_or_else(
        || PathBuf::from(".c0/config.toml"),
        |h| h.join(".c0/config.toml"),
    );

    if config_path.exists()
        && let Ok(content) = std::fs::read_to_string(&config_path)
        && let Ok(config) = toml::from_str::<GlobalConfig>(&content)
    {
        return config;
    }

    GlobalConfig {
        ollama: OllamaConfig::default(),
        semantic: SemanticSettings::default(),
        claude: ClaudeConfig::default(),
        extraction: ExtractionSettings::default(),
    }
}

#[derive(Debug)]
pub struct NamespaceContext {
    pub namespace: String,
    pub project_dir: Option<PathBuf>,
    pub parent_dirs: Vec<PathBuf>,
    pub namespaces: Vec<String>,
    pub project_type: Option<String>,
}

impl NamespaceContext {
    pub fn global() -> Self {
        NamespaceContext {
            namespace: "global".to_string(),
            project_dir: None,
            parent_dirs: Vec::new(),
            namespaces: vec!["global".to_string()],
            project_type: None,
        }
    }

    /// Build a context targeting an explicitly named namespace, without a `.c0`
    /// project dir on disk. Mirrors what `detect_namespace` produces for a
    /// default project (`inherit_global = true`): the search list is the named
    /// namespace plus a `global` fallback tail. Used by `c0 walk --context <ns>`
    /// so the flag scopes the traversal instead of being ignored.
    pub fn for_namespace(namespace: &str) -> Self {
        let mut namespaces = vec![namespace.to_string()];
        if namespace != "global" {
            namespaces.push("global".to_string());
        }
        NamespaceContext {
            namespace: namespace.to_string(),
            project_dir: None,
            parent_dirs: Vec::new(),
            namespaces,
            project_type: None,
        }
    }
}

/// Resolve a namespace *name* to its own ancestry: `[self, ...parents, global]`.
///
/// Unlike [`detect_namespace`], which reads the current working directory, this
/// starts from a namespace label (e.g. the namespace a session was ingested
/// under) and looks its `.c0` config up on disk to walk the parent chain. It is
/// the sole source of the controlled vocabulary for per-topic routing: a
/// session may only write concepts into its own ancestry, never a peer project.
///
/// `start_dir` seeds the upward `.c0` search and should be the directory that
/// actually belongs to `namespace` (e.g. a session's recorded `cwd`), not
/// necessarily the invoking process's own working directory — a batch job or
/// `--session <id>` call may run from anywhere. Pass `None` to fall back to
/// the current process's working directory.
///
/// Falls back to `[namespace, "global"]` when the namespace has no resolvable
/// `.c0/config.toml` (e.g. a bare graph-only namespace) so routing still has the
/// session's own bucket plus the shared global bucket to snap onto.
pub fn resolve_namespaces(namespace: &str, start_dir: Option<&Path>) -> Vec<String> {
    let mut namespaces = vec![namespace.to_string()];

    let start_dir = start_dir
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok());
    if let Some((c0_dir, config)) = find_namespace_dir(namespace, start_dir.as_deref()) {
        let (_parent_dirs, parent_namespaces) =
            resolve_parent_chain(config.parent_namespace.as_deref(), &c0_dir);
        namespaces.extend(parent_namespaces);
        if config.inherit_global && !namespaces.iter().any(|n| n == "global") {
            namespaces.push("global".to_string());
        }
    } else if !namespaces.iter().any(|n| n == "global") {
        namespaces.push("global".to_string());
    }

    namespaces
}

pub fn detect_namespace() -> NamespaceContext {
    let cwd = match std::env::current_dir() {
        Ok(d) => d,
        Err(_) => return NamespaceContext::global(),
    };

    detect_namespace_from(&cwd)
}

pub fn detect_namespace_from(start: &Path) -> NamespaceContext {
    let home_c0 = dirs::home_dir().map(|h| h.join(".c0"));
    let upward = find_config_upward(start);
    let found_a_project = upward
        .as_ref()
        .is_some_and(|(c0_dir, _)| Some(c0_dir) != home_c0.as_ref());

    let found = if found_a_project {
        upward
    } else {
        worktree_sibling_config(start).or(upward)
    };

    match found {
        Some((c0_dir, config)) => context_from(&c0_dir, config),
        None => NamespaceContext::global(),
    }
}

fn find_config_upward(start: &Path) -> Option<(PathBuf, ProjectConfig)> {
    let mut dir = start.to_path_buf();
    loop {
        let c0_dir = dir.join(".c0");
        let config_file = c0_dir.join("config.toml");

        if config_file.exists()
            && let Ok(config) = read_config(&config_file)
        {
            return Some((c0_dir, config));
        }

        if !dir.pop() {
            return None;
        }
    }
}

fn context_from(c0_dir: &Path, config: ProjectConfig) -> NamespaceContext {
    let (parent_dirs, parent_namespaces) =
        resolve_parent_chain(config.parent_namespace.as_deref(), c0_dir);

    let mut namespaces = vec![config.namespace.clone()];
    namespaces.extend(parent_namespaces);
    if config.inherit_global && !namespaces.contains(&"global".to_string()) {
        namespaces.push("global".to_string());
    }

    NamespaceContext {
        namespace: config.namespace,
        project_dir: Some(c0_dir.to_path_buf()),
        parent_dirs,
        namespaces,
        project_type: config.project_type,
    }
}

fn worktree_sibling_config(start: &Path) -> Option<(PathBuf, ProjectConfig)> {
    let roots = git_worktree_roots(start)?;

    let configs: Vec<(PathBuf, ProjectConfig)> = roots
        .into_iter()
        .filter_map(|root| {
            let c0_dir = root.join(".c0");
            let config_file = c0_dir.join("config.toml");
            read_config(&config_file).ok().map(|c| (c0_dir, c))
        })
        .collect();

    let (_, first) = configs.first()?;
    if configs.iter().any(|(_, c)| c.namespace != first.namespace) {
        return None;
    }

    configs.into_iter().next()
}

fn git_worktree_roots(start: &Path) -> Option<Vec<PathBuf>> {
    let common_dir = git_common_dir(start)?;

    let mut roots = Vec::new();
    if common_dir.file_name() == Some(std::ffi::OsStr::new(".git"))
        && let Some(main_root) = common_dir.parent()
    {
        roots.push(main_root.to_path_buf());
    }

    let mut linked: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(common_dir.join("worktrees")) {
        for entry in entries.flatten() {
            if let Ok(gitdir) = std::fs::read_to_string(entry.path().join("gitdir"))
                && let Some(root) = Path::new(gitdir.trim()).parent()
            {
                linked.push(root.to_path_buf());
            }
        }
    }
    linked.sort();
    roots.extend(linked);

    if roots.is_empty() { None } else { Some(roots) }
}

fn git_common_dir(start: &Path) -> Option<PathBuf> {
    let mut dir = start.to_path_buf();
    loop {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file()
            && let Ok(contents) = std::fs::read_to_string(&dot_git)
            && let Some(gitdir) = contents.trim().strip_prefix("gitdir:")
        {
            return Path::new(gitdir.trim())
                .parent()
                .and_then(Path::parent)
                .map(Path::to_path_buf);
        }
        if dir.join("worktrees").is_dir() && dir.join("HEAD").is_file() {
            return Some(dir);
        }

        if !dir.pop() {
            return None;
        }
    }
}

fn resolve_parent_chain(
    parent_namespace: Option<&str>,
    current_c0_dir: &Path,
) -> (Vec<PathBuf>, Vec<String>) {
    let mut parent_dirs = Vec::new();
    let mut parent_namespaces = Vec::new();
    let mut seen_namespaces = std::collections::HashSet::new();

    let mut current_parent = parent_namespace.map(std::string::ToString::to_string);
    let mut search_start = current_c0_dir
        .parent()
        .and_then(|p| p.parent())
        .map(std::path::Path::to_path_buf);

    while let Some(ref parent_ns) = current_parent {
        if seen_namespaces.contains(parent_ns) {
            eprintln!("Warning: Circular parent reference detected for '{parent_ns}'");
            break;
        }
        seen_namespaces.insert(parent_ns.clone());

        let found = find_namespace_dir(parent_ns, search_start.as_deref());

        if let Some((parent_c0_dir, parent_config)) = found {
            parent_dirs.push(parent_c0_dir.clone());
            parent_namespaces.push(parent_ns.clone());

            search_start = parent_c0_dir
                .parent()
                .and_then(|p| p.parent())
                .map(std::path::Path::to_path_buf);
            current_parent = parent_config.parent_namespace;
        } else {
            parent_namespaces.push(parent_ns.clone());
            break;
        }
    }

    (parent_dirs, parent_namespaces)
}

fn find_namespace_dir(
    namespace: &str,
    start_dir: Option<&Path>,
) -> Option<(PathBuf, ProjectConfig)> {
    let mut search_dir = start_dir.map(std::path::Path::to_path_buf);

    while let Some(ref dir) = search_dir {
        let c0_dir = dir.join(".c0");
        let config_file = c0_dir.join("config.toml");

        if config_file.exists()
            && let Ok(config) = read_config(&config_file)
            && config.namespace == namespace
        {
            return Some((c0_dir, config));
        }

        search_dir = dir.parent().map(std::path::Path::to_path_buf);
    }

    if let Some(home) = dirs::home_dir() {
        let global_c0 = home.join(".c0");
        let config_file = global_c0.join("config.toml");
        if config_file.exists()
            && let Ok(config) = read_config(&config_file)
            && config.namespace == namespace
        {
            return Some((global_c0, config));
        }
    }

    None
}

fn read_config(path: &Path) -> Result<ProjectConfig> {
    let content = std::fs::read_to_string(path)?;
    let config: ProjectConfig = toml::from_str(&content)?;
    Ok(config)
}

pub fn init_namespace(
    namespace: &str,
    project_type: &str,
    parent_namespace: Option<&str>,
) -> Result<PathBuf> {
    let cwd = std::env::current_dir()?;
    let c0_dir = cwd.join(".c0");

    std::fs::create_dir_all(&c0_dir)?;
    std::fs::create_dir_all(c0_dir.join("patches"))?;

    let mut config_content = format!(
        r#"namespace = "{namespace}"
"#
    );

    if let Some(parent) = parent_namespace {
        config_content.push_str(&format!("parent_namespace = \"{parent}\"\n"));
    }

    config_content.push_str("inherit_global = true\n");

    if project_type != "default" {
        config_content.push_str(&format!("project_type = \"{project_type}\"\n"));
    }

    std::fs::write(c0_dir.join("config.toml"), config_content)?;

    let triggers_content = if project_type == "solution" {
        format!(
            r"# {namespace} Memory Trigger Patterns (Solution Architecture Project)
# These triggers prompt c0 memory checks during conversations

# Process phases
discovery
kickoff
onboarding
build phase
uat
launch
post-launch

# Key artifacts
tech stack
field mapping
site map
features and functionality
solution architecture

# Decision points
paid discovery
data transition
acceptance criteria

# Client-specific (add as you learn)
"
        )
    } else {
        format!("# {namespace} Memory Trigger Patterns\n# Add project-specific triggers here\n\n")
    };
    std::fs::write(c0_dir.join("triggers.txt"), triggers_content)?;

    if project_type == "solution" {
        let client_overview = format!(
            r"# {} - Client Overview

> Source: Initial discovery / Intake form

## Client Info
- **Company**:
- **Industry**:
- **Main Contact**:

## Project Scope
- **Type**: (Shopify Build / Migration / Managed Services)
- **Timeline**:
- **Budget Range**:

## Key Decisions
<!-- Add decisions as they're made, with sources -->

## Tech Stack
<!-- Track technology decisions here -->

## Open Questions
<!-- Questions to resolve during discovery -->
",
            namespace,
        );
        std::fs::write(
            c0_dir.join("patches").join("client-overview.md"),
            client_overview,
        )?;

        let claude_md = format!(
            r#"# {} - Solution Project

This is a solution architecture project.

## On Session Start

1. Run `c0 status` to confirm namespace is active
2. Run `c0 walk <topic>` before answering SA questions
3. Update `.c0/patches/client-overview.md` with new learnings

## Key Commands

- `c0 walk discovery` - Load SA methodology
- `c0 walk <topic>` - Check for relevant knowledge
- `c0 add concept <name> --source "meeting notes"` - Capture new knowledge
"#,
            namespace,
        );
        std::fs::write(cwd.join("CLAUDE.md"), claude_md)?;
    }

    Ok(c0_dir)
}

pub fn get_triggers_files(ctx: &NamespaceContext) -> Vec<PathBuf> {
    let mut files = Vec::new();

    if let Some(home) = dirs::home_dir() {
        let global = home.join(".c0/triggers.txt");
        if global.exists() {
            files.push(global);
        }
    }

    for parent_dir in ctx.parent_dirs.iter().rev() {
        let triggers = parent_dir.join("triggers.txt");
        if triggers.exists() {
            files.push(triggers);
        }
    }

    if let Some(ref project_dir) = ctx.project_dir {
        let project = project_dir.join("triggers.txt");
        if project.exists() {
            files.push(project);
        }
    }

    files
}

pub fn get_patches_dir(ctx: &NamespaceContext) -> PathBuf {
    if let Some(ref project_dir) = ctx.project_dir {
        project_dir.join("patches")
    } else {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".c0/patches")
    }
}

pub fn get_all_patches_dirs(ctx: &NamespaceContext) -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".c0/patches"));
    }

    for parent_dir in ctx.parent_dirs.iter().rev() {
        dirs.push(parent_dir.join("patches"));
    }

    if let Some(ref project_dir) = ctx.project_dir {
        dirs.push(project_dir.join("patches"));
    }

    dirs.into_iter().filter(|d| d.exists()).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    // Regression: `c0 walk <c> -c <ns>` must actually scope the traversal to
    // <ns>. `for_namespace` builds the same context a `.c0/config.toml` with
    // `namespace = <ns>` (default `inherit_global = true`) would produce, so the
    // walk arm can honor -c without requiring the user to cd into a project dir.
    #[test]
    fn for_namespace_scopes_to_that_namespace_plus_global() {
        let ctx = NamespaceContext::for_namespace("work");
        assert_eq!(ctx.namespace, "work");
        // default projects inherit_global, so global is a fallback tail.
        assert_eq!(
            ctx.namespaces,
            vec!["work".to_string(), "global".to_string()]
        );
    }

    #[test]
    fn for_namespace_global_is_just_global() {
        let ctx = NamespaceContext::for_namespace("global");
        assert_eq!(ctx.namespace, "global");
        // No duplicate global tail when the target already is global.
        assert_eq!(ctx.namespaces, vec!["global".to_string()]);
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("c0-neo4j-target-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_c0(dir: &Path, body: &str) {
        std::fs::create_dir_all(dir.join(".c0")).unwrap();
        std::fs::write(dir.join(".c0/config.toml"), body).unwrap();
    }

    #[test]
    fn neo4j_target_inherited_from_ancestor_past_projects_without_one() {
        let root = scratch_dir("inherit");
        let agency = root.join("agency");
        let client = agency.join("client");
        let deep = client.join("src");
        std::fs::create_dir_all(&deep).unwrap();
        write_c0(
            &agency,
            "namespace = \"global\"\n[neo4j]\nuri = \"bolt://graph-host:7687\"\nuser = \"alice\"\npassword_file = \"/nonexistent\"\n",
        );
        write_c0(&client, "namespace = \"client\"\n");
        let t = project_neo4j_target_from(&deep).unwrap();
        assert_eq!(t.uri, "bolt://graph-host:7687");
        assert_eq!(t.source, Some(agency.join(".c0/config.toml")));
        assert_eq!(t.user.as_deref(), Some("alice"));
        assert!(t.password().is_err());
        assert!(project_neo4j_target_from(&root).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn neo4j_target_password_file_is_trimmed() {
        let root = scratch_dir("pw");
        let pw = root.join("pw");
        std::fs::write(&pw, "s3cret\n").unwrap();
        write_c0(
            &root,
            &format!(
                "namespace = \"x\"\n[neo4j]\nuri = \"bolt://h:7687\"\npassword_file = \"{}\"\n",
                pw.display()
            ),
        );
        let t = project_neo4j_target_from(&root).unwrap();
        assert_eq!(t.password().unwrap().as_deref(), Some("s3cret"));
        assert_eq!(t.user, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_bare_repo(root: &Path, worktrees: &[&str]) {
        std::fs::create_dir_all(root.join("worktrees")).unwrap();
        std::fs::write(root.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        for wt in worktrees {
            let wt_root = root.join(wt);
            std::fs::create_dir_all(&wt_root).unwrap();
            std::fs::write(
                wt_root.join(".git"),
                format!("gitdir: {}\n", root.join("worktrees").join(wt).display()),
            )
            .unwrap();
            std::fs::create_dir_all(root.join("worktrees").join(wt)).unwrap();
            std::fs::write(
                root.join("worktrees").join(wt).join("gitdir"),
                format!("{}\n", wt_root.join(".git").display()),
            )
            .unwrap();
        }
    }

    #[test]
    fn sibling_worktree_inherits_the_repository_namespace() {
        let root = scratch_dir("wt-sibling");
        let repo = root.join("repo");
        write_bare_repo(&repo, &["main", "feature"]);
        write_c0(&repo.join("main"), "namespace = \"proj\"\n");

        let ctx = detect_namespace_from(&repo.join("feature"));
        assert_eq!(ctx.namespace, "proj");
        assert_eq!(ctx.project_dir, Some(repo.join("main/.c0")));
        assert_eq!(
            ctx.namespaces,
            vec!["proj".to_string(), "global".to_string()]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bare_repository_root_resolves_through_its_worktrees() {
        let root = scratch_dir("wt-bare-root");
        let repo = root.join("repo");
        write_bare_repo(&repo, &["main", "feature"]);
        write_c0(&repo.join("main"), "namespace = \"proj\"\n");

        let ctx = detect_namespace_from(&repo);
        assert_eq!(ctx.namespace, "proj");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn linked_worktree_resolves_through_the_main_checkout() {
        let root = scratch_dir("wt-main-checkout");
        let repo = root.join("repo");
        let git_dir = repo.join(".git");
        write_bare_repo(&git_dir, &[]);
        let wt_root = root.join("feature");
        std::fs::create_dir_all(&wt_root).unwrap();
        std::fs::write(
            wt_root.join(".git"),
            format!("gitdir: {}\n", git_dir.join("worktrees/feature").display()),
        )
        .unwrap();
        std::fs::create_dir_all(git_dir.join("worktrees/feature")).unwrap();
        std::fs::write(
            git_dir.join("worktrees/feature/gitdir"),
            format!("{}\n", wt_root.join(".git").display()),
        )
        .unwrap();
        write_c0(&repo, "namespace = \"proj\"\n");

        let ctx = detect_namespace_from(&wt_root);
        assert_eq!(ctx.namespace, "proj");
        assert_eq!(ctx.project_dir, Some(repo.join(".c0")));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_config_below_the_worktree_root_still_wins() {
        let root = scratch_dir("wt-nested-wins");
        let repo = root.join("repo");
        write_bare_repo(&repo, &["main", "feature"]);
        write_c0(&repo.join("main"), "namespace = \"proj\"\n");
        let nested = repo.join("feature/packages/inner");
        std::fs::create_dir_all(&nested).unwrap();
        write_c0(&nested, "namespace = \"inner\"\n");

        let ctx = detect_namespace_from(&nested);
        assert_eq!(ctx.namespace, "inner");
        assert_eq!(ctx.project_dir, Some(nested.join(".c0")));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn worktrees_that_disagree_do_not_resolve_a_namespace() {
        let root = scratch_dir("wt-disagree");
        let repo = root.join("repo");
        write_bare_repo(&repo, &["main", "other", "feature"]);
        write_c0(&repo.join("main"), "namespace = \"proj\"\n");
        write_c0(&repo.join("other"), "namespace = \"rival\"\n");

        let ctx = detect_namespace_from(&repo.join("feature"));
        assert_eq!(ctx.namespace, "global");
        assert_eq!(ctx.project_dir, None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_directory_in_no_repository_is_global() {
        let root = scratch_dir("wt-no-repo");
        let plain = root.join("plain/deeper");
        std::fs::create_dir_all(&plain).unwrap();

        let ctx = detect_namespace_from(&plain);
        assert_eq!(ctx.namespace, "global");
        assert_eq!(ctx.project_dir, None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
