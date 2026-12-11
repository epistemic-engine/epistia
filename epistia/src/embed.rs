//! Embedder capability — plain HTTP, provider-agnostic (G7/D16).
//!
//! Phase 2 ships the Ollama `/api/embed` client. OpenAI-compatible
//! `/v1/embeddings` is the same trait with a different body (later).
//! Embeddings are **always requested in batches** (D32): 41 ms/vector
//! batched vs a 4.96 s cold single call.
//!
//! Verified against Ollama (`/api/embed`):
//! `dimensions` is honoured on `/api/embed`; native dim 2560;
//! `cosine(full[:1024], truncated@1024) = 1.000000` (true MRL prefix, D27).

use async_trait::async_trait;

use crate::error::{Error, Result};

#[async_trait]
pub trait Embedder: Send + Sync {
    fn model(&self) -> &str;
    fn dim(&self) -> usize;
    /// Embed a batch of texts; one vector per input, in order.
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// What gets embedded for a node: label + body. Relations therefore embed
/// their prose definition — which is exactly what P5 canonicalization needs.
/// Default safe character cap for `embed_text` (~3k tokens, well below local & cloud
/// embedding model context limits so long documents/articles never trigger HTTP 400).
/// The full `node.body` is always stored intact in SQLite and indexed in FTS5.
pub const DEFAULT_MAX_EMBED_CHARS: usize = 12_000;

pub fn embed_text(label: &str, body: &str) -> String {
    embed_text_capped(label, body, DEFAULT_MAX_EMBED_CHARS)
}

/// Build the string sent to the embedder, truncated safely on UTF-8 char boundaries
/// to at most `max_chars` characters (`0` disables truncation), without allocating
/// the full uncropped string when `body` exceeds `max_chars`.
pub fn embed_text_capped(label: &str, body: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return if body.is_empty() {
            label.to_string()
        } else {
            format!("{label}\n{body}")
        };
    }

    if body.is_empty() {
        let end = label
            .char_indices()
            .nth(max_chars)
            .map(|(idx, _)| idx)
            .unwrap_or(label.len());
        return label[..end].to_string();
    }

    let mut label_chars = 0usize;
    for (idx, _) in label.char_indices() {
        if label_chars == max_chars {
            return label[..idx].to_string();
        }
        label_chars += 1;
    }

    if label_chars == max_chars {
        return label.to_string();
    }
    if label_chars + 1 == max_chars {
        let mut out = String::with_capacity(label.len() + 1);
        out.push_str(label);
        out.push('\n');
        return out;
    }

    let rem = max_chars - label_chars - 1;
    let body_end = body
        .char_indices()
        .nth(rem)
        .map(|(idx, _)| idx)
        .unwrap_or(body.len());
    let mut out = String::with_capacity(label.len() + 1 + body_end);
    out.push_str(label);
    out.push('\n');
    out.push_str(&body[..body_end]);
    out
}

/// Convenience constructor matching the §10 sketch (`Embedder::ollama(...)`
/// is a trait in the implementation, so the constructor lives here).
pub fn ollama(base_url: impl Into<String>, model: impl Into<String>, dim: usize) -> OllamaEmbedder {
    OllamaEmbedder::new(base_url, model, dim)
}

/// OpenAI-compatible embeddings — works with OpenAI (`/v1`), OpenRouter (`/api/v1`),
/// Google Gemini OpenAI-compat (`/v1beta/openai`), vLLM, llama.cpp, and HuggingFace TEI.
pub fn openai_compat(
    base_url: impl Into<String>,
    model: impl Into<String>,
    dim: usize,
    api_key: Option<String>,
) -> OpenAiEmbedder {
    OpenAiEmbedder::new(base_url, model, dim, api_key)
}

/// Native Voyage AI embeddings (`POST https://api.voyageai.com/v1/embeddings`),
/// sending `output_dimension` instead of OpenAI's `dimensions` key.
pub fn voyage(
    base_url: impl Into<String>,
    model: impl Into<String>,
    dim: usize,
    api_key: Option<String>,
) -> OpenAiEmbedder {
    OpenAiEmbedder::new(base_url, model, dim, api_key).with_voyage_mode(true)
}

pub struct OllamaEmbedder {
    client: reqwest::Client,
    base_url: String,
    model: String,
    dim: usize,
}

impl OllamaEmbedder {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>, dim: usize) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("reqwest client"),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            dim,
        }
    }
}

#[derive(serde::Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
}

#[derive(serde::Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

#[async_trait]
impl Embedder for OllamaEmbedder {
    fn model(&self) -> &str {
        &self.model
    }

    fn dim(&self) -> usize {
        self.dim
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let resp = self
            .client
            .post(format!("{}/api/embed", self.base_url))
            .json(&EmbedRequest { model: &self.model, input: texts, dimensions: self.dim })
            .send()
            .await?
            .error_for_status()?;
        let body: EmbedResponse = resp.json().await?;
        if body.embeddings.len() != texts.len() {
            return Err(Error::Embed(format!(
                "embedder returned {} vectors for {} inputs",
                body.embeddings.len(),
                texts.len()
            )));
        }
        // Defensive MRL truncation: the prefix is exact (measured), and a
        // server that ignores `dimensions` must still yield the configured
        // dimension. Shorter vectors are a hard error — never pad.
        body.embeddings
            .into_iter()
            .map(|mut v| {
                if v.len() < self.dim {
                    return Err(Error::Embed(format!(
                        "embedder returned {} dims, configured {}",
                        v.len(),
                        self.dim
                    )));
                }
                if v.len() > self.dim {
                    v.truncate(self.dim);
                    // Re-normalize after MRL prefix truncation so stored vectors
                    // remain unit-length even when the server ignores `dimensions`.
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for x in &mut v {
                            *x /= norm;
                        }
                    }
                }
                Ok(v)
            })
            .collect()
    }
}

#[async_trait]
impl Embedder for std::sync::Arc<dyn Embedder> {
    fn model(&self) -> &str { (**self).model() }
    fn dim(&self) -> usize { (**self).dim() }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> { (**self).embed(texts).await }
}

#[async_trait]
impl Embedder for Box<dyn Embedder> {
    fn model(&self) -> &str { (**self).model() }
    fn dim(&self) -> usize { (**self).dim() }
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> { (**self).embed(texts).await }
}

/// OpenAI-compatible embeddings client (also supports Google Gemini `/v1beta/openai`,
/// OpenRouter `/api/v1`, and Voyage AI `output_dimension`).
pub struct OpenAiEmbedder {
    client: reqwest::Client,
    base_url: String,
    model: String,
    dim: usize,
    api_key: Option<String>,
    voyage_mode: bool,
}

impl OpenAiEmbedder {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        dim: usize,
        api_key: Option<String>,
    ) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let voyage_mode = base_url.to_ascii_lowercase().contains("voyageai.com");
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("reqwest client"),
            base_url,
            model: model.into(),
            dim,
            api_key,
            voyage_mode,
        }
    }

    pub fn with_voyage_mode(mut self, enabled: bool) -> Self {
        self.voyage_mode = enabled;
        self
    }

    pub fn endpoint_url(&self) -> String {
        resolve_embeddings_url(&self.base_url)
    }

    pub fn request_body(&self, texts: &[String]) -> serde_json::Value {
        if self.voyage_mode {
            serde_json::json!({
                "model": self.model,
                "input": texts,
                "output_dimension": self.dim,
            })
        } else {
            serde_json::json!({
                "model": self.model,
                "input": texts,
                "dimensions": self.dim,
            })
        }
    }
}

pub(crate) fn resolve_embeddings_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/embeddings") {
        base.to_string()
    } else if base.ends_with("/v1")
        || base.ends_with("/api/v1")
        || base.ends_with("/v1beta/openai")
        || base.ends_with("/openai")
    {
        format!("{base}/embeddings")
    } else {
        format!("{base}/v1/embeddings")
    }
}

#[derive(serde::Deserialize)]
struct OpenAiEmbedding {
    embedding: Vec<f32>,
    #[serde(default)]
    index: usize,
}

#[derive(serde::Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedding>,
}

#[async_trait]
impl Embedder for OpenAiEmbedder {
    fn model(&self) -> &str {
        &self.model
    }

    fn dim(&self) -> usize {
        self.dim
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut req = self
            .client
            .post(self.endpoint_url())
            .json(&self.request_body(texts));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await?.error_for_status()?;
        let body: OpenAiEmbedResponse = resp.json().await?;
        if body.data.len() != texts.len() {
            return Err(Error::Embed(format!(
                "embedder returned {} vectors for {} inputs",
                body.data.len(),
                texts.len()
            )));
        }
        let mut data = body.data;
        data.sort_by_key(|d| d.index);
        data.into_iter()
            .map(|d| {
                let mut v = d.embedding;
                if v.len() < self.dim {
                    return Err(Error::Embed(format!(
                        "embedder returned {} dims, configured {}",
                        v.len(),
                        self.dim
                    )));
                }
                if v.len() > self.dim {
                    v.truncate(self.dim);
                    // Re-normalize after MRL prefix truncation so stored vectors
                    // remain unit-length even when the server ignores `dimensions`.
                    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for x in &mut v {
                            *x /= norm;
                        }
                    }
                }
                Ok(v)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_openai_gemini_openrouter_and_voyage_urls() {
        assert_eq!(
            resolve_embeddings_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"
        );
        assert_eq!(
            resolve_embeddings_url("https://api.voyageai.com/v1"),
            "https://api.voyageai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_embeddings_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080/v1/embeddings"
        );
    }

    #[test]
    fn voyage_uses_output_dimension_while_openai_uses_dimensions() {
        let texts = vec!["hello".to_string()];
        let oa = OpenAiEmbedder::new("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-embedding-001", 768, Some("k".into()));
        let oa_body = oa.request_body(&texts);
        assert_eq!(oa_body["dimensions"], 768);
        assert!(oa_body.get("output_dimension").is_none());

        let vy = OpenAiEmbedder::new("https://api.voyageai.com/v1", "voyage-3.5", 1024, Some("k".into()));
        let vy_body = vy.request_body(&texts);
        assert_eq!(vy_body["output_dimension"], 1024);
        assert!(vy_body.get("dimensions").is_none());
    }
}
