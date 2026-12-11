//! Typed errors. Provider HTTP errors (4xx/5xx) will map here in Phase 3 —
//! never branch on a specific status code (C3, Appendix A).

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[cfg(feature = "postgres")]
    #[error("postgres: {0}")]
    Postgres(String),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// D17: the store was embedded with a different model/dimension.
    /// Switching embedders is an explicit re-embed, never silent corruption.
    #[error(
        "embedder mismatch: store holds {stored_model} @ {stored_dim} dims, \
         configured {model} @ {dim} dims — an explicit reembed is required (D17)"
    )]
    EmbedderMismatch {
        stored_model: String,
        stored_dim: String,
        model: String,
        dim: usize,
    },

    #[error("no embedder configured")]
    NoEmbedder,

    #[error("no judge configured")]
    NoJudge,

    /// All provider 4xx/5xx land here — never branch on a specific code
    /// (observed 400/413/500 where docs said 422; Appendix A).
    #[error("judge HTTP {status}: {message}")]
    Judge { status: u16, message: String },

    #[error("state + questions = {bytes} bytes exceeds budget {budget} (D31)")]
    StateTooLarge { bytes: usize, budget: usize },

    #[error("{got} options exceeds discovered max_choice {max} (C2)")]
    TooManyOptions { got: usize, max: usize },

    #[error("{got} options below discovered min_choice {min} (C2)")]
    TooFewOptions { got: usize, min: usize },

    #[error("{got} questions exceeds discovered max_questions {max}")]
    TooManyQuestions { got: usize, max: usize },

    #[error("no candidates survived the funnel")]
    NoCandidates,

    /// D35: universally-quantified or negated claims fail silently on both
    /// measured judges. Epistia authors P1/P5 templates atomically; free-text
    /// claims must be decomposed to atomic positive claims before judging.
    #[error("quantified/negated claim must be decomposed to atomic positive claims (D35): {claim}")]
    QuantifiedClaim { claim: String },

    #[error("embedder: {0}")]
    Embed(String),

    #[error("http: {0}")]
    Http(#[from] reqwest::Error),

    #[error("blocking task: {0}")]
    Join(#[from] tokio::task::JoinError),

    #[error("schema: {0}")]
    Schema(String),

    #[error("config: {0}")]
    Config(String),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;
