//! Search arms and fusion. Both arms run over the same `node` rows and are
//! fused by rank (RRF, k=60). `rrf` is a rank statistic, never a probability
//! (D38); `p_relevant` comes only from a judge call (Phase 4).

pub mod hybrid;
pub mod text;

/// Reciprocal Rank Fusion constant (§7).
pub const RRF_K: f32 = 60.0;
