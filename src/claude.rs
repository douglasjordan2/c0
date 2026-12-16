use anyhow::{Result, anyhow};
use serde::Deserialize;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::config::{ClaudeConfig, LlmBinaries, SemanticConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmProvider {
    Claude,
    ClaudeCli,
    Droid,
    Codex,
    Kilo,
    Gemini,
    Ollama,
    OpenRouter,
}

impl LlmProvider {
    pub fn parse(value: &str) -> Self {
        match value.to_lowercase().as_str() {
            "droid" => Self::Droid,
            "codex" => Self::Codex,
            "kilo" | "kilocode" => Self::Kilo,
            "gemini" => Self::Gemini,
            "ollama" => Self::Ollama,
            "openrouter" => Self::OpenRouter,
            "claude-cli" | "claude_cli" | "cli" | "subscription" => Self::ClaudeCli,
            _ => Self::Claude,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlmClient {
    provider: LlmProvider,
    pub model: String,
    pub timeout_secs: u64,
    pub max_budget_usd: Option<f64>,
    binary: String,
    api_key: Option<String>,
    ollama_host: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct LlmResponse {
    pub result: String,
    #[serde(default)]
    pub total_cost_usd: Option<f64>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub is_error: bool,
}

#[derive(Debug, Deserialize)]
struct ClaudeStreamMessage {
    #[serde(rename = "type")]
    msg_type: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    result: Option<String>,
    #[serde(default)]
    total_cost_usd: Option<f64>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    is_error: Option<bool>,
}

impl LlmClient {
    pub fn from_config(config: &ClaudeConfig, model: &str) -> Self {
        Self::from_config_with_timeout(config, model, config.timeout_secs)
    }

    pub fn from_config_with_timeout(config: &ClaudeConfig, model: &str, timeout_secs: u64) -> Self {
        let provider = LlmProvider::parse(&config.provider);
        let binary = provider_binary(provider, &config.binaries);
        Self {
            provider,
            model: model.to_string(),
            timeout_secs,
            max_budget_usd: config.max_budget_usd,
            binary,
            api_key: config.resolved_api_key(),
            ollama_host: None,
        }
    }

    pub fn for_task(semantic_config: &SemanticConfig, task: &str, timeout_secs: u64) -> Self {
        let provider_name = semantic_config.claude.provider_for(task);
        let provider = LlmProvider::parse(&provider_name);
        let model = semantic_config.model_for(task, &provider_name);
        let binary = provider_binary(provider, &semantic_config.claude.binaries);
        Self {
            provider,
            model,
            timeout_secs,
            max_budget_usd: semantic_config.claude.max_budget_usd,
            binary,
            api_key: semantic_config.claude.resolved_api_key(),
            ollama_host: Some(semantic_config.ollama_host.clone()),
        }
    }

    pub fn for_concept_extraction(
        semantic_config: &SemanticConfig,
        claude_model: &str,
        timeout_secs: u64,
    ) -> Self {
        let provider_name = semantic_config.claude.provider_for("concept_extraction");
        let provider = LlmProvider::parse(&provider_name);
        let model = if matches!(provider, LlmProvider::Ollama) {
            semantic_config.ollama_extraction_model.clone()
        } else if matches!(provider, LlmProvider::Gemini) {
            String::new()
        } else {
            claude_model.to_string()
        };
        let binary = provider_binary(provider, &semantic_config.claude.binaries);
        Self {
            provider,
            model,
            timeout_secs,
            max_budget_usd: semantic_config.claude.max_budget_usd,
            binary,
            api_key: semantic_config.claude.resolved_api_key(),
            ollama_host: Some(semantic_config.ollama_host.clone()),
        }
    }

    pub fn provider_name(&self) -> &'static str {
        match self.provider {
            LlmProvider::Claude => "claude",
            LlmProvider::ClaudeCli => "claude-cli",
            LlmProvider::Droid => "droid",
            LlmProvider::Codex => "codex",
            LlmProvider::Kilo => "kilo",
            LlmProvider::Gemini => "gemini",
            LlmProvider::Ollama => "ollama",
            LlmProvider::OpenRouter => "openrouter",
        }
    }

    pub async fn generate(&self, prompt: &str, json_schema: Option<&str>) -> Result<LlmResponse> {
        self.generate_internal(prompt, json_schema, None).await
    }

    pub async fn generate_resume(
        &self,
        prompt: &str,
        session_id: &str,
        json_schema: Option<&str>,
    ) -> Result<LlmResponse> {
        self.generate_internal(prompt, json_schema, Some(session_id))
            .await
    }

    async fn generate_internal(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
        resume_session: Option<&str>,
    ) -> Result<LlmResponse> {
        if matches!(self.provider, LlmProvider::Ollama) {
            return self.generate_ollama(prompt, json_schema).await;
        }
        if matches!(self.provider, LlmProvider::ClaudeCli) {
            return self
                .generate_claude(prompt, json_schema, resume_session)
                .await;
        }
        if matches!(self.provider, LlmProvider::OpenRouter) {
            return self.generate_openrouter(prompt, json_schema).await;
        }
        if self.api_key.is_some() && matches!(self.provider, LlmProvider::Claude) {
            return self.generate_anthropic_api(prompt, json_schema).await;
        }
        match self.provider {
            LlmProvider::Claude => {
                self.generate_claude(prompt, json_schema, resume_session)
                    .await
            }
            LlmProvider::Droid => self.generate_droid(prompt, resume_session).await,
            LlmProvider::Codex => {
                self.generate_codex(prompt, json_schema, resume_session)
                    .await
            }
            LlmProvider::Gemini => self.generate_gemini(prompt, json_schema).await,
            LlmProvider::Kilo => self.generate_kilo(prompt).await,
            LlmProvider::Ollama => unreachable!("Ollama handled above"),
            LlmProvider::ClaudeCli => unreachable!("ClaudeCli handled above"),
            LlmProvider::OpenRouter => unreachable!("OpenRouter handled above"),
        }
    }

    async fn generate_ollama(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<LlmResponse> {
        let host = self
            .ollama_host
            .as_ref()
            .ok_or_else(|| anyhow!("Ollama host not configured for this LlmClient"))?;

        let mut body = serde_json::json!({
            "model": self.model,
            "prompt": prompt,
            "stream": false,
        });
        if json_schema.is_some() {
            body["format"] = serde_json::json!("json");
        }

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(self.timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .build()?;

        let resp = client
            .post(format!("{host}/api/generate"))
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!("Ollama POST to {host} failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama returned {status}: {body_text}");
        }

        let parsed: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| anyhow!("Failed to parse Ollama response: {e}"))?;

        let result = parsed
            .get("response")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        Ok(LlmResponse {
            result,
            total_cost_usd: Some(0.0),
            session_id: None,
            is_error: false,
        })
    }

    async fn generate_claude(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
        resume_session: Option<&str>,
    ) -> Result<LlmResponse> {
        let has_schema = json_schema.is_some();
        // smithersai/claude-p is a wrapper that *is* the -p emulator,
        // driving interactive claude through a PTY. Two adjustments
        // when it's in use: don't pass `-p` (the wrapper would forward
        // it to its inner claude, which is already in interactive
        // mode); and don't pass `--json-schema` (interactive claude
        // doesn't honor it). For schema requests we inline the schema
        // into the prompt, same trick generate_gemini uses.
        let via_wrapper = std::path::Path::new(&self.binary)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s == "claude-p")
            .unwrap_or(false);

        let effective_prompt = match json_schema {
            Some(schema) if via_wrapper => format!(
                "{prompt}\n\nRespond with ONLY a JSON object matching this schema. \
                 No prose, no markdown fences, no explanation.\n\nSchema:\n{schema}"
            ),
            _ => prompt.to_string(),
        };

        let mut args = Vec::new();
        if !via_wrapper {
            args.push("-p".to_string());
        }
        args.push(effective_prompt);
        args.push("--output-format".to_string());
        args.push(if has_schema {
            "json".to_string()
        } else {
            "stream-json".to_string()
        });
        args.push("--max-turns".to_string());
        args.push(if has_schema {
            "3".to_string()
        } else {
            "1".to_string()
        });
        args.push("--model".to_string());
        args.push(self.model.clone());
        args.push("--strict-mcp-config".to_string());
        args.push("--mcp-config".to_string());
        args.push("{\"mcpServers\":{}}".to_string());
        args.push("--allowedTools".to_string());
        // Native --json-schema path uses the StructuredOutput tool to
        // format its response. The wrapper inline-schema path uses no
        // tools (claude replies in plain JSON because the prompt asks
        // for it). Everything else runs tool-free.
        args.push(if has_schema && !via_wrapper {
            "StructuredOutput".to_string()
        } else {
            String::new()
        });

        // --verbose makes the non-schema stream-json path emit the result
        // event; for the schema path it turns the output into a noisy event
        // array instead of a clean object with `structured_output`.
        if !has_schema {
            args.push("--verbose".to_string());
        }

        if let Some(schema) = json_schema {
            if !via_wrapper {
                args.push("--json-schema".to_string());
                args.push(schema.to_string());
            }
        }

        if let Some(session_id) = resume_session {
            args.push("--resume".to_string());
            args.push(session_id.to_string());
        }

        let output = self.run_cli(&args, None).await?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut response = if has_schema {
            if via_wrapper {
                parse_claude_p_schema_output(&stdout)?
            } else {
                parse_claude_json_output(&stdout)?
            }
        } else {
            self.parse_claude_stream_output(&stdout)?
        };
        if matches!(self.provider, LlmProvider::ClaudeCli) {
            // `claude -p` reports the equivalent-API cost even when the call
            // is billed against a Max subscription — zero it so usage logs
            // reflect the actual marginal cost.
            response.total_cost_usd = Some(0.0);
        }
        Ok(response)
    }

    async fn generate_anthropic_api(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<LlmResponse> {
        let api_key = self
            .api_key
            .as_ref()
            .ok_or_else(|| anyhow!("ANTHROPIC API key not set"))?;

        let model = resolve_anthropic_model_alias(&self.model);

        let body = if let Some(schema) = json_schema {
            let input_schema: serde_json::Value =
                serde_json::from_str(schema).map_err(|e| anyhow!("Invalid JSON schema: {e}"))?;
            serde_json::json!({
                "model": model,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{
                    "name": "structured_output",
                    "description": "Return the result in the required structured format.",
                    "input_schema": input_schema,
                }],
                "tool_choice": {"type": "tool", "name": "structured_output"},
            })
        } else {
            serde_json::json!({
                "model": model,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
            })
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(self.timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .build()?;

        let resp = client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!("Anthropic API request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API returned {status}: {body_text}");
        }

        let parsed: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| anyhow!("Failed to parse Anthropic API response: {e}"))?;

        let mut result_text = String::new();
        if let Some(content_arr) = parsed.get("content").and_then(|c| c.as_array()) {
            for block in content_arr {
                let block_type = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match block_type {
                    "text" => {
                        if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                            if !result_text.is_empty() {
                                result_text.push('\n');
                            }
                            result_text.push_str(t);
                        }
                    }
                    "tool_use" => {
                        if let Some(input) = block.get("input") {
                            result_text = serde_json::to_string(input).unwrap_or_default();
                        }
                    }
                    _ => {}
                }
            }
        }

        let cost = parsed.get("usage").and_then(|u| {
            let input_tokens = u
                .get("input_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let output_tokens = u
                .get("output_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let cache_read = u
                .get("cache_read_input_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let cache_create = u
                .get("cache_creation_input_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            estimate_cost_usd(
                &model,
                input_tokens,
                output_tokens,
                cache_read,
                cache_create,
            )
        });

        Ok(LlmResponse {
            result: result_text,
            total_cost_usd: cost,
            session_id: parsed
                .get("id")
                .and_then(|v| v.as_str())
                .map(std::string::ToString::to_string),
            is_error: false,
        })
    }

    /// `OpenRouter` (OpenAI-compatible) chat-completions provider.
    ///
    /// Mirrors `generate_anthropic_api` but talks to `OpenRouter`'s OpenAI-format
    /// endpoint. Structured output uses function/tool-calling with a forced
    /// `structured_output` tool — the same reliable mechanism the Anthropic path
    /// uses — because plain JSON-mode is inconsistent across `OpenRouter` models.
    /// Reads the key from `OPENROUTER_API_KEY` (independent of the Anthropic key).
    async fn generate_openrouter(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<LlmResponse> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("OPENROUTER_API_KEY not set"))?;

        let body = if let Some(schema) = json_schema {
            let params: serde_json::Value =
                serde_json::from_str(schema).map_err(|e| anyhow!("Invalid JSON schema: {e}"))?;
            serde_json::json!({
                "model": self.model,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "structured_output",
                        "description": "Return the result in the required structured format.",
                        "parameters": params,
                    },
                }],
                "tool_choice": {"type": "function", "function": {"name": "structured_output"}},
            })
        } else {
            serde_json::json!({
                "model": self.model,
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
            })
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(self.timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .build()?;

        let resp = client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .header("Authorization", format!("Bearer {api_key}"))
            .header("content-type", "application/json")
            .header("X-Title", "c0")
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!("OpenRouter API request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();
            anyhow::bail!("OpenRouter API returned {status}: {body_text}");
        }

        let parsed: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| anyhow!("Failed to parse OpenRouter API response: {e}"))?;

        let message = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .and_then(|choice| choice.get("message"));

        let mut result_text = String::new();
        if let Some(message) = message {
            // Prefer the forced tool call's arguments (the structured JSON).
            if let Some(tool_calls) = message.get("tool_calls").and_then(|t| t.as_array())
                && let Some(first) = tool_calls.first()
                && let Some(args) = first
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
            {
                result_text = args.to_string();
            }
            // Fall back to plain content (non-schema calls, or models that
            // answer in the content field instead of a tool call).
            if result_text.is_empty()
                && let Some(content) = message.get("content").and_then(|c| c.as_str())
            {
                result_text = content.to_string();
            }
        }

        let cost = parsed.get("usage").and_then(|u| {
            let input_tokens = u
                .get("prompt_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let output_tokens = u
                .get("completion_tokens")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            estimate_cost_usd(&self.model, input_tokens, output_tokens, 0.0, 0.0)
        });

        Ok(LlmResponse {
            result: result_text,
            total_cost_usd: cost,
            session_id: parsed
                .get("id")
                .and_then(|v| v.as_str())
                .map(std::string::ToString::to_string),
            is_error: false,
        })
    }

    async fn generate_droid(
        &self,
        prompt: &str,
        resume_session: Option<&str>,
    ) -> Result<LlmResponse> {
        // Deliberately never pass `--auto`: droid defaults to read-only
        // (no file/system modifications) without it, which is what a
        // classification/extraction call processing untrusted text needs.
        // `--auto low|medium|high` or `--skip-permissions-unsafe` would grant
        // it write/shell access -- do not add them here.
        let mut args = vec![
            "exec".to_string(),
            "--output-format".to_string(),
            "json".to_string(),
        ];

        if !self.model.is_empty() {
            args.push("--model".to_string());
            args.push(self.model.clone());
        }

        if let Some(session_id) = resume_session {
            args.push("--session-id".to_string());
            args.push(session_id.to_string());
        }

        args.push(prompt.to_string());

        let output = self.run_cli(&args, None).await?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_json_response(&stdout)
    }

    async fn generate_codex(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
        resume_session: Option<&str>,
    ) -> Result<LlmResponse> {
        let output_path = temp_file_path("codex-output", "txt");
        let schema_path = if let Some(schema) = json_schema {
            let path = temp_file_path("codex-schema", "json");
            std::fs::write(&path, schema)?;
            Some(path)
        } else {
            None
        };

        let mut args = vec!["exec".to_string()];
        if resume_session.is_some() {
            args.push("resume".to_string());
        }
        // EXPERIMENTAL provider, not exercised by the maintainer. Relies on
        // `codex exec` being read-only by default. If you actually use codex,
        // verify against your installed version whether an explicit
        // `--sandbox read-only` / `--ask-for-approval never` is needed to keep
        // this classification/extraction call from touching the filesystem.

        if let Some(schema_path) = &schema_path {
            args.push("--output-schema".to_string());
            args.push(schema_path.to_string_lossy().to_string());
        }

        args.push("--output-last-message".to_string());
        args.push(output_path.to_string_lossy().to_string());

        if !self.model.is_empty() {
            args.push("--model".to_string());
            args.push(self.model.clone());
        }

        if let Some(session_id) = resume_session {
            args.push(session_id.to_string());
        }

        args.push(prompt.to_string());

        let output = self.run_cli(&args, None).await?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let result = std::fs::read_to_string(&output_path).unwrap_or(stdout);

        let _ = std::fs::remove_file(&output_path);
        if let Some(schema_path) = schema_path {
            let _ = std::fs::remove_file(schema_path);
        }

        Ok(response_from_text(&result))
    }

    async fn generate_gemini(
        &self,
        prompt: &str,
        json_schema: Option<&str>,
    ) -> Result<LlmResponse> {
        let has_schema = json_schema.is_some();

        let effective_prompt = if let Some(schema) = json_schema {
            format!(
                "{prompt}\n\nRespond with ONLY a JSON object matching this schema. \
                 No prose, no markdown fences, no explanation.\n\nSchema:\n{schema}"
            )
        } else {
            prompt.to_string()
        };

        let mut args = vec![
            "-p".to_string(),
            effective_prompt,
            "--allowed-tools".to_string(),
            String::new(),
            "--allowed-mcp-server-names".to_string(),
            String::new(),
            "-o".to_string(),
            "json".to_string(),
        ];

        if !self.model.is_empty() {
            args.push("-m".to_string());
            args.push(self.model.clone());
        }

        let output = self.run_cli(&args, None).await?;
        let stdout = String::from_utf8_lossy(&output.stdout);

        let wrapper: serde_json::Value = serde_json::from_str(stdout.trim()).map_err(|e| {
            anyhow!(
                "Failed to parse gemini -o json output: {e}\nOutput: {}",
                stdout.trim()
            )
        })?;

        let response_text = wrapper
            .get("response")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                anyhow!(
                    "gemini wrapper missing .response field\nOutput: {}",
                    stdout.trim()
                )
            })?
            .trim();

        let session_id = wrapper
            .get("session_id")
            .and_then(|v| v.as_str())
            .map(std::string::ToString::to_string);

        if has_schema {
            let stripped = if response_text.starts_with("```") {
                response_text
                    .trim_start_matches("```json")
                    .trim_start_matches("```")
                    .trim_end_matches("```")
                    .trim()
            } else {
                response_text
            };
            serde_json::from_str::<serde_json::Value>(stripped).map_err(|e| {
                anyhow!(
                    "Gemini returned non-JSON inside .response despite schema request: {e}\nInner: {stripped}"
                )
            })?;
            Ok(LlmResponse {
                result: stripped.to_string(),
                total_cost_usd: Some(0.0),
                session_id,
                is_error: false,
            })
        } else {
            Ok(LlmResponse {
                result: response_text.to_string(),
                total_cost_usd: Some(0.0),
                session_id,
                is_error: false,
            })
        }
    }

    async fn generate_kilo(&self, prompt: &str) -> Result<LlmResponse> {
        // EXPERIMENTAL provider, not exercised by the maintainer. The intent
        // is to avoid `--auto` (auto-approve all permissions) and instead run
        // the built-in read-only `plan` agent so this untrusted-text call
        // can't edit files or run arbitrary shell. The exact `run --agent plan`
        // invocation is UNVERIFIED against a live kilo install -- if you use
        // kilo, confirm these flags and the `plan` agent's permissions.
        let args = vec![
            "run".to_string(),
            "--agent".to_string(),
            "plan".to_string(),
            prompt.to_string(),
        ];

        let output = self.run_cli(&args, None).await?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(response_from_text(&stdout))
    }

    async fn run_cli(
        &self,
        args: &[String],
        stdin_payload: Option<&str>,
    ) -> Result<std::process::Output> {
        let timeout = Duration::from_secs(self.timeout_secs);
        let binary = self.binary.clone();
        let args = args.to_vec();
        let strip_claude_env =
            matches!(self.provider, LlmProvider::Claude | LlmProvider::ClaudeCli);
        let force_subscription = matches!(self.provider, LlmProvider::ClaudeCli);
        let sandbox_dir = if matches!(self.provider, LlmProvider::Gemini) {
            let base = dirs::cache_dir().unwrap_or_else(std::env::temp_dir);
            let dir = base.join("c0/gemini-sandbox");
            std::fs::create_dir_all(&dir).ok();
            Some(dir)
        } else {
            None
        };

        let result = tokio::time::timeout(timeout, async move {
            let mut cmd = Command::new(&binary);
            cmd.args(&args)
                .env("C0_NO_HOOKS", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            if let Some(ref dir) = sandbox_dir {
                cmd.current_dir(dir);
            }
            if strip_claude_env {
                for var in [
                    "CLAUDECODE",
                    "CLAUDE_CODE_SESSION_ID",
                    "CLAUDE_CODE_ENTRYPOINT",
                    "CLAUDE_CODE_EXECPATH",
                    "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS",
                    "CLAUDE_EFFORT",
                    "CLAUDE_PROJECT_DIR",
                ] {
                    cmd.env_remove(var);
                }
            }
            if force_subscription {
                cmd.env_remove("ANTHROPIC_API_KEY");
                cmd.env_remove("ANTHROPIC_AUTH_TOKEN");
            }
            let mut child = cmd
                .spawn()
                .map_err(|e| anyhow!("Failed to spawn {binary} process: {e}"))?;

            if let Some(mut stdin) = child.stdin.take() {
                if let Some(payload) = stdin_payload {
                    stdin.write_all(payload.as_bytes()).await?;
                }
                stdin.shutdown().await?;
            }

            let output = child
                .wait_with_output()
                .await
                .map_err(|e| anyhow!("Failed to wait for {binary} process: {e}"))?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(anyhow!(
                    "{} CLI failed ({}): {}",
                    binary,
                    output.status,
                    stderr
                ));
            }

            Ok(output)
        })
        .await;

        match result {
            Ok(output) => output,
            Err(_) => Err(anyhow!(
                "{} CLI timed out after {} seconds",
                self.binary,
                self.timeout_secs
            )),
        }
    }

    fn parse_claude_stream_output(&self, output: &str) -> Result<LlmResponse> {
        let mut result_content = String::new();
        let mut total_cost: Option<f64> = None;
        let mut session_id: Option<String> = None;
        let mut is_error = false;

        for line in output.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(msg) = serde_json::from_str::<ClaudeStreamMessage>(line) {
                match msg.msg_type.as_str() {
                    "assistant" => {
                        if let Some(content) = msg.content {
                            result_content.push_str(&content);
                        }
                    }
                    "result" => {
                        if let Some(r) = msg.result {
                            result_content = r;
                        }
                        if let Some(cost) = msg.total_cost_usd {
                            total_cost = Some(cost);
                        }
                        if let Some(sid) = msg.session_id {
                            session_id = Some(sid);
                        }
                        if let Some(err) = msg.is_error {
                            is_error = err;
                        }
                    }
                    _ => {}
                }
            }
        }

        if result_content.is_empty() && !output.is_empty() {
            if let Ok(direct) = serde_json::from_str::<LlmResponse>(output.trim()) {
                return Ok(direct);
            }
            result_content = output.to_string();
        }

        Ok(LlmResponse {
            result: result_content,
            total_cost_usd: total_cost,
            session_id,
            is_error,
        })
    }
}

fn resolve_anthropic_model_alias(model: &str) -> String {
    match model.to_lowercase().as_str() {
        "haiku" | "haiku-4-5" | "claude-haiku-4-5" => "claude-haiku-4-5".to_string(),
        "sonnet" | "sonnet-4-6" | "claude-sonnet-4-6" => "claude-sonnet-4-6".to_string(),
        "opus" | "opus-4-7" | "claude-opus-4-7" => "claude-opus-4-7".to_string(),
        _ => model.to_string(),
    }
}

fn estimate_cost_usd(
    model: &str,
    input_tokens: f64,
    output_tokens: f64,
    cache_read_tokens: f64,
    cache_create_tokens: f64,
) -> Option<f64> {
    let (in_rate, out_rate) = match resolve_anthropic_model_alias(model).as_str() {
        "claude-haiku-4-5" => (1.0, 5.0),
        "claude-sonnet-4-6" => (3.0, 15.0),
        "claude-opus-4-7" => (15.0, 75.0),
        _ => return None,
    };
    let cache_read_rate = in_rate * 0.1;
    let cache_create_rate = in_rate * 1.25;
    let cost = (input_tokens * in_rate
        + output_tokens * out_rate
        + cache_read_tokens * cache_read_rate
        + cache_create_tokens * cache_create_rate)
        / 1_000_000.0;
    Some(cost)
}

fn provider_binary(provider: LlmProvider, binaries: &LlmBinaries) -> String {
    match provider {
        LlmProvider::Claude | LlmProvider::ClaudeCli => binaries.claude.clone(),
        LlmProvider::Droid => binaries.droid.clone(),
        LlmProvider::Codex => binaries.codex.clone(),
        LlmProvider::Kilo => binaries.kilo.clone(),
        LlmProvider::Gemini => binaries.gemini.clone(),
        LlmProvider::Ollama | LlmProvider::OpenRouter => String::new(),
    }
}

fn temp_file_path(prefix: &str, extension: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_secs(0))
        .as_nanos();
    path.push(format!(
        "c0-{}-{}-{}.{}",
        prefix,
        std::process::id(),
        nanos,
        extension
    ));
    path
}

fn parse_json_response(output: &str) -> Result<LlmResponse> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Ok(response_from_text(""));
    }
    if let Ok(parsed) = serde_json::from_str::<LlmResponse>(trimmed) {
        return Ok(parsed);
    }
    Ok(response_from_text(output))
}

/// Parse the output of `claude -p --output-format json --json-schema X`
/// (without `--verbose`). The structured payload lives in the
/// `structured_output` field, not `result`.
fn parse_claude_json_output(output: &str) -> Result<LlmResponse> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        anyhow::bail!("claude CLI returned empty output");
    }
    let value: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|e| anyhow!("Failed to parse claude JSON output: {e}\nOutput: {trimmed}"))?;

    let obj = if value.is_array() {
        // --verbose form: an array of events; find the final `result` event.
        value
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .rev()
                    .find(|v| v.get("type").and_then(|t| t.as_str()) == Some("result"))
            })
            .cloned()
            .unwrap_or(value)
    } else {
        value
    };

    let result_text =
        if let Some(structured) = obj.get("structured_output").filter(|v| !v.is_null()) {
            serde_json::to_string(structured).unwrap_or_default()
        } else {
            // Fall back to the `result` string (used by non-schema responses
            // that happen to come through this path).
            obj.get("result")
                .and_then(|r| r.as_str())
                .unwrap_or("")
                .to_string()
        };

    if result_text.is_empty() {
        anyhow::bail!("claude CLI returned no structured_output or result\nOutput: {trimmed}");
    }

    let is_error = obj
        .get("is_error")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let session_id = obj
        .get("session_id")
        .and_then(|v| v.as_str())
        .map(std::string::ToString::to_string);
    let total_cost_usd = obj
        .get("total_cost_usd")
        .and_then(serde_json::Value::as_f64);

    Ok(LlmResponse {
        result: result_text,
        total_cost_usd,
        session_id,
        is_error,
    })
}

/// Parse the output of `claude-p --output-format json` when the schema
/// was inlined into the prompt (the wrapper has no `--json-schema`
/// flag, so the model returns plain JSON in the `.result` field
/// instead of a `structured_output` block).
fn parse_claude_p_schema_output(output: &str) -> Result<LlmResponse> {
    let trimmed = output.trim();
    if trimmed.is_empty() {
        anyhow::bail!("claude-p returned empty output");
    }
    let obj: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|e| anyhow!("Failed to parse claude-p JSON output: {e}\nOutput: {trimmed}"))?;

    let result_str = obj
        .get("result")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("claude-p output missing .result\nOutput: {trimmed}"))?
        .trim();

    let stripped = if result_str.starts_with("```") {
        result_str
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim()
    } else {
        result_str
    };

    serde_json::from_str::<serde_json::Value>(stripped).map_err(|e| {
        anyhow!("claude-p .result is not valid JSON despite inline schema: {e}\nInner: {stripped}")
    })?;

    Ok(LlmResponse {
        result: stripped.to_string(),
        total_cost_usd: obj
            .get("total_cost_usd")
            .and_then(serde_json::Value::as_f64),
        session_id: obj
            .get("session_id")
            .and_then(|v| v.as_str())
            .map(String::from),
        is_error: obj
            .get("is_error")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
    })
}

fn response_from_text(output: &str) -> LlmResponse {
    LlmResponse {
        result: output.trim().to_string(),
        total_cost_usd: None,
        session_id: None,
        is_error: false,
    }
}

pub fn log_usage(task: &str, model: &str, cost_usd: f64) {
    if let Some(home) = dirs::home_dir() {
        let usage_path = home.join(".c0/usage.jsonl");
        let entry = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "kind": "llm",
            "task": task,
            "model": model,
            "cost_usd": cost_usd,
        });
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(usage_path)
        {
            let _ = writeln!(f, "{entry}");
        }
    }
}

pub fn log_cmd(cmd: &str, ns: &str, latency_ms: u64) {
    if let Some(home) = dirs::home_dir() {
        let usage_path = home.join(".c0/usage.jsonl");
        let entry = serde_json::json!({
            "ts": chrono::Utc::now().to_rfc3339(),
            "kind": "cmd",
            "cmd": cmd,
            "ns": ns,
            "latency_ms": latency_ms,
        });
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(usage_path)
        {
            let _ = writeln!(f, "{entry}");
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ConceptExtractionResult {
    pub known: Vec<String>,
    pub unknown: Vec<String>,
    pub queued: bool,
}

#[cfg(feature = "sessions")]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ExtractedConcept {
    pub name: String,
    pub description: String,
    /// Optional topic label proposed by the classifier. When per-topic
    /// namespace routing is enabled it is snapped onto the known-namespace
    /// vocabulary; otherwise it is ignored and the source namespace is used.
    #[serde(default)]
    pub topic: Option<String>,
}

#[cfg(feature = "sessions")]
pub(crate) const SESSION_CONCEPT_PROMPT: &str = r#"You are a knowledge curator. Extract distinct technology concepts, libraries, frameworks, patterns, methodologies, or domain ideas discussed in this Claude Code session.

For each concept return:
- name: lowercase kebab-case identifier (e.g. "rust-async", "neo4j-vector-index", "systemd-timer")
- description: one-sentence summary of what was discussed about it (max 200 chars)

Rules:
- Extract up to {max} distinct concepts, ranked by relevance
- Names must be lowercase kebab-case, alphanumeric + hyphens only
- Skip generic terms: database, api, code, app, file, function, variable, system, hook, type, stuff, things, service
- Skip pronouns, articles, and one-off local names (file paths, variable names)
- Skip people's names
- Each concept should be something you'd actually want to look up later

Return ONLY valid JSON in this exact format (no prose, no markdown):
{"concepts": [{"name": "...", "description": "..."}]}

If no extractable concepts, return: {"concepts": []}

Session text:
{text}"#;

#[cfg(feature = "sessions")]
const SESSION_CONCEPT_SCHEMA: &str = r#"{"type":"object","properties":{"concepts":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"description":{"type":"string"}},"required":["name","description"],"additionalProperties":false}}},"required":["concepts"],"additionalProperties":false}"#;

/// Topic-aware variant of the session concept prompt. Used only when per-topic
/// namespace routing is enabled: each concept also carries a `topic` label the
/// router snaps onto the allowed-namespace set. `{known}` is replaced with the
/// session's own namespace ancestry (self + parents + global) plus the
/// configured allow-list — the ONLY buckets a concept may be filed under.
#[cfg(feature = "sessions")]
pub(crate) const SESSION_CONCEPT_TOPIC_PROMPT: &str = r#"You are a knowledge curator. Extract distinct technology concepts, libraries, frameworks, patterns, methodologies, or domain ideas discussed in this Claude Code session.

For each concept return:
- name: lowercase kebab-case identifier (e.g. "rust-async", "neo4j-vector-index", "systemd-timer")
- description: one-sentence summary of what was discussed about it (max 200 chars)
- topic: which of these buckets this concept belongs in, chosen from this list: {known}. Pick the single best-fitting bucket. If none of them clearly fit, use the first (the session's own namespace). Do NOT invent bucket names outside this list.

Rules:
- Extract up to {max} distinct concepts, ranked by relevance
- Names must be lowercase kebab-case, alphanumeric + hyphens only
- Skip generic terms: database, api, code, app, file, function, variable, system, hook, type, stuff, things, service
- Skip pronouns, articles, and one-off local names (file paths, variable names)
- Skip people's names
- Each concept should be something you'd actually want to look up later

Return ONLY valid JSON in this exact format (no prose, no markdown):
{"concepts": [{"name": "...", "description": "...", "topic": "..."}]}

If no extractable concepts, return: {"concepts": []}

Session text:
{text}"#;

#[cfg(feature = "sessions")]
const SESSION_CONCEPT_TOPIC_SCHEMA: &str = r#"{"type":"object","properties":{"concepts":{"type":"array","items":{"type":"object","properties":{"name":{"type":"string"},"description":{"type":"string"},"topic":{"type":"string"}},"required":["name","description","topic"],"additionalProperties":false}}},"required":["concepts"],"additionalProperties":false}"#;

/// Normalize a raw topic label into a namespace-safe token: lowercase,
/// kebab-case, alphanumeric + hyphens only. Returns `None` for empty, missing,
/// or fully-invalid labels so callers fall back to the source namespace.
pub fn sanitize_topic_label(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let mut token = String::with_capacity(raw.len());
    let mut prev_hyphen = false;
    for ch in raw.trim().to_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            token.push(ch);
            prev_hyphen = false;
        } else if (ch == '-' || ch == '_' || ch == ' ' || ch == '/') && !prev_hyphen {
            token.push('-');
            prev_hyphen = true;
        }
    }
    let trimmed = token.trim_matches('-').to_string();
    if trimmed.len() < 2 || trimmed.len() > 60 {
        return None;
    }
    Some(trimmed)
}

pub(crate) const CONCEPT_EXTRACTION_PROMPT: &str = r#"Extract 1-3 specific technology concepts from this prompt that would benefit from knowledge lookup.

Rules:
- ONLY extract concrete, named technologies, APIs, or tools (e.g., "Shopify", "Redis", "webhooks", "Neo4j")
- DO NOT extract generic terms like "database", "api", "code", "app", "stuff", "things"
- DO NOT extract words from these instructions
- If the prompt contains NO specific technology concepts, respond with exactly: NONE
- Normalize to lowercase, kebab-case

Prompt: "{prompt}"

Output (concepts separated by commas, or NONE):"#;

impl LlmClient {
    pub async fn extract_concepts(
        &self,
        prompt: &str,
        _namespace: &str,
        max_concepts: usize,
    ) -> Result<Vec<String>> {
        let formatted_prompt = CONCEPT_EXTRACTION_PROMPT.replace("{prompt}", prompt);

        let response = self.generate(&formatted_prompt, None).await?;

        let result = response.result.trim().to_lowercase();

        if result == "none" || result.is_empty() {
            if let Some(cost) = response.total_cost_usd {
                log_usage("concept-extraction", &self.model, cost);
            }
            return Ok(Vec::new());
        }

        let bad_patterns = [
            "type", "system", "hook", "subtype", "empty", "none", "database", "api", "code", "app",
            "stuff", "things", "service", "domain", "specific", "terms", "concepts",
        ];

        let concepts: Vec<String> = response
            .result
            .trim()
            .split(',')
            .map(|s| s.trim().to_lowercase().replace(' ', "-"))
            .filter(|s| {
                !s.is_empty()
                    && s.len() > 2
                    && s.len() < 50
                    && s.chars().all(|c| c.is_alphanumeric() || c == '-')
                    && !bad_patterns.iter().any(|p| s.contains(p))
            })
            .take(max_concepts)
            .collect();

        if let Some(cost) = response.total_cost_usd {
            log_usage("concept-extraction", &self.model, cost);
        }

        Ok(concepts)
    }

    #[cfg(feature = "sessions")]
    pub async fn extract_session_concepts(
        &self,
        text: &str,
        max_concepts: usize,
    ) -> Result<Vec<ExtractedConcept>> {
        let prompt = SESSION_CONCEPT_PROMPT
            .replace("{max}", &max_concepts.to_string())
            .replace("{text}", text);

        let response = self.generate(&prompt, Some(SESSION_CONCEPT_SCHEMA)).await?;

        if let Some(cost) = response.total_cost_usd {
            log_usage("session-enrichment", &self.model, cost);
        }

        parse_session_concepts(&response.result, max_concepts)
    }

    /// Topic-aware extraction: each concept also carries a `topic` label the
    /// caller snaps onto the known-namespace vocabulary. `known` is the current
    /// controlled vocabulary offered to the model to encourage reuse.
    #[cfg(feature = "sessions")]
    pub async fn extract_session_concepts_with_topics(
        &self,
        text: &str,
        max_concepts: usize,
        known: &[String],
    ) -> Result<Vec<ExtractedConcept>> {
        let known_list = if known.is_empty() {
            "(none yet — propose concise topic labels)".to_string()
        } else {
            known.join(", ")
        };
        let prompt = SESSION_CONCEPT_TOPIC_PROMPT
            .replace("{max}", &max_concepts.to_string())
            .replace("{known}", &known_list)
            .replace("{text}", text);

        let response = self
            .generate(&prompt, Some(SESSION_CONCEPT_TOPIC_SCHEMA))
            .await?;

        if let Some(cost) = response.total_cost_usd {
            log_usage("session-enrichment", &self.model, cost);
        }

        parse_session_concepts(&response.result, max_concepts)
    }
}

#[cfg(feature = "sessions")]
#[derive(Deserialize)]
struct SessionConceptsResponse {
    #[serde(default)]
    concepts: Vec<ExtractedConcept>,
}

#[cfg(feature = "sessions")]
fn parse_session_concepts(raw: &str, max: usize) -> Result<Vec<ExtractedConcept>> {
    let trimmed = raw.trim();
    let cleaned = trimmed
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let parsed: SessionConceptsResponse = serde_json::from_str(cleaned)
        .map_err(|e| anyhow!("Failed to parse session concepts JSON: {e}\nRaw: {cleaned}"))?;

    let bad_patterns = [
        "type", "system", "hook", "subtype", "empty", "none", "database", "api", "code", "app",
        "stuff", "things", "service", "domain", "generic", "term", "concept",
    ];

    let out: Vec<ExtractedConcept> = parsed
        .concepts
        .into_iter()
        .filter_map(|c| {
            let name = c.name.trim().to_lowercase().replace(' ', "-");
            if name.is_empty() || name.len() < 3 || name.len() > 60 {
                return None;
            }
            if !name.chars().all(|ch| ch.is_alphanumeric() || ch == '-') {
                return None;
            }
            if bad_patterns.iter().any(|p| name == *p) {
                return None;
            }
            let description = c.description.trim().to_string();
            if description.is_empty() {
                return None;
            }
            let description = if description.len() > 220 {
                let mut end = 220;
                while !description.is_char_boundary(end) && end > 0 {
                    end -= 1;
                }
                format!("{}...", &description[..end])
            } else {
                description
            };
            Some(ExtractedConcept {
                name,
                description,
                topic: sanitize_topic_label(c.topic.as_deref()),
            })
        })
        .take(max)
        .collect();

    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_stream_output() {
        let binaries = LlmBinaries::default();
        let client = LlmClient {
            provider: LlmProvider::Claude,
            model: "haiku".to_string(),
            timeout_secs: 60,
            max_budget_usd: None,
            binary: binaries.claude,
            api_key: None,
            ollama_host: None,
        };

        let output = r#"{"type":"assistant","content":"Hello"}
{"type":"result","result":"Hello world","total_cost_usd":0.001,"session_id":"abc123"}"#;

        let response = client.parse_claude_stream_output(output).unwrap();
        assert_eq!(response.result, "Hello world");
        assert_eq!(response.total_cost_usd, Some(0.001));
        assert_eq!(response.session_id, Some("abc123".to_string()));
    }

    #[test]
    fn test_client_creation() {
        let config = ClaudeConfig::default();
        let client = LlmClient::from_config_with_timeout(&config, "sonnet", 120);
        assert_eq!(client.model, "sonnet");
        assert_eq!(client.timeout_secs, 120);
        assert_eq!(client.max_budget_usd, config.max_budget_usd);
    }

    #[test]
    fn test_openrouter_provider_parses_and_names_correctly() {
        assert_eq!(LlmProvider::parse("openrouter"), LlmProvider::OpenRouter);
        assert_eq!(LlmProvider::parse("OpenRouter"), LlmProvider::OpenRouter);

        let binaries = LlmBinaries::default();
        let client = LlmClient {
            provider: LlmProvider::OpenRouter,
            model: "openai/gpt-4o".to_string(),
            timeout_secs: 60,
            max_budget_usd: None,
            binary: binaries.claude,
            api_key: None,
            ollama_host: None,
        };
        assert_eq!(client.provider_name(), "openrouter");
    }

    #[tokio::test]
    async fn test_generate_openrouter_errors_without_api_key() {
        if std::env::var("OPENROUTER_API_KEY").is_ok() {
            // Can't safely unset env vars under `unsafe_code = "forbid"`; skip
            // rather than assert against a key that's actually configured.
            return;
        }

        let binaries = LlmBinaries::default();
        let client = LlmClient {
            provider: LlmProvider::OpenRouter,
            model: "openai/gpt-4o".to_string(),
            timeout_secs: 60,
            max_budget_usd: None,
            binary: binaries.claude,
            api_key: None,
            ollama_host: None,
        };

        let err = client
            .generate_internal("hello", None, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("OPENROUTER_API_KEY not set"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn sanitize_topic_label_normalizes_to_kebab() {
        assert_eq!(
            sanitize_topic_label(Some("  ISSA Project ")),
            Some("issa-project".to_string())
        );
        assert_eq!(
            sanitize_topic_label(Some("home_school")),
            Some("home-school".to_string())
        );
        assert_eq!(
            sanitize_topic_label(Some("c0/graph")),
            Some("c0-graph".to_string())
        );
    }

    #[test]
    fn sanitize_topic_label_collapses_and_trims_separators() {
        assert_eq!(
            sanitize_topic_label(Some("--foo   bar--")),
            Some("foo-bar".to_string())
        );
        assert_eq!(
            sanitize_topic_label(Some("a !!! b")),
            Some("a-b".to_string())
        );
    }

    #[test]
    fn sanitize_topic_label_rejects_empty_or_invalid() {
        assert_eq!(sanitize_topic_label(None), None);
        assert_eq!(sanitize_topic_label(Some("")), None);
        assert_eq!(sanitize_topic_label(Some("   ")), None);
        assert_eq!(sanitize_topic_label(Some("!!!")), None);
        // Single alphanumeric char is below the 2-char floor.
        assert_eq!(sanitize_topic_label(Some("x")), None);
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn parse_session_concepts_reads_topic_field() {
        let raw = r#"{"concepts":[
            {"name":"neo4j-vector-index","description":"Vector search in Neo4j","topic":"C0"},
            {"name":"issa-enrollment","description":"ISSA student enrollment flow","topic":"issa"}
        ]}"#;
        let out = parse_session_concepts(raw, 5).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].topic.as_deref(), Some("c0"));
        assert_eq!(out[1].topic.as_deref(), Some("issa"));
    }

    #[cfg(feature = "sessions")]
    #[test]
    fn parse_session_concepts_tolerates_missing_topic() {
        // Legacy schema (no topic) must still parse; topic defaults to None.
        let raw = r#"{"concepts":[{"name":"rust-async","description":"async runtime"}]}"#;
        let out = parse_session_concepts(raw, 5).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].topic, None);
    }
}
