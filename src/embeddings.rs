use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct OllamaClient {
    host: String,
    model: String,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    prompt: &'a str,
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    embedding: Vec<f32>,
}

impl OllamaClient {
    pub fn new(host: &str, model: &str, timeout_ms: u64) -> Self {
        // Build the HTTP client once and reuse it across every `embed()` call so
        // connection pooling actually kicks in — call sites loop over hundreds of
        // items (backfill, sessions index, bench seeding). `reqwest::Client` is
        // `Arc` internally, so cloning `OllamaClient` shares the same pool.
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(timeout_ms))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self {
            host: host.trim_end_matches('/').to_string(),
            model: model.to_string(),
            client,
        }
    }

    pub fn from_config(config: &crate::config::SemanticConfig) -> Option<Self> {
        if !config.enabled {
            return None;
        }
        Some(Self::new(
            &config.ollama_host,
            &config.ollama_model,
            config.ollama_timeout_ms,
        ))
    }

    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!("{}/api/embeddings", self.host);

        let request = EmbeddingRequest {
            model: &self.model,
            prompt: text,
        };

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await
            .map_err(|e| anyhow!("Failed to connect to Ollama at {}: {}", self.host, e))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!("Ollama returned error {status}: {body}"));
        }

        let result: EmbeddingResponse = response
            .json()
            .await
            .map_err(|e| anyhow!("Failed to parse Ollama response: {e}"))?;

        Ok(result.embedding)
    }

    pub async fn test_connection(&self) -> Result<()> {
        let _ = self.embed("test").await?;
        Ok(())
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

pub fn index_score_to_cosine(score: f32) -> f32 {
    (2.0 * score - 1.0).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_score_converts_back_to_raw_cosine() {
        for raw in [-1.0f32, -0.25, 0.0, 0.5, 0.6862, 0.86, 1.0] {
            let normalised = (1.0 + raw) / 2.0;
            assert!(
                (index_score_to_cosine(normalised) - raw).abs() < 1e-5,
                "normalised {normalised} should map back to {raw}"
            );
        }
    }

    #[test]
    fn index_score_to_cosine_stays_in_range() {
        assert!((index_score_to_cosine(0.0) - (-1.0)).abs() < 1e-6);
        assert!((index_score_to_cosine(1.0) - 1.0).abs() < 1e-6);
        assert!((index_score_to_cosine(1.5) - 1.0).abs() < 1e-6);
        assert!((index_score_to_cosine(-0.5) - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.0001);

        let c = vec![0.0, 1.0, 0.0];
        assert!(cosine_similarity(&a, &c).abs() < 0.0001);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &d) - (-1.0)).abs() < 0.0001);
    }
}
