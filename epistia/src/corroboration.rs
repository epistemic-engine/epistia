//! Probabilistic edge certainty bands, damped log-odds multi-source corroboration,
//! and weak-link answer confidence propagation.

use crate::model::EdgeStatus;

/// Default lower bound for `tentative` (`proposed`) edges participating in
/// graph traversal, PPR, and reasoning.
pub const DEFAULT_MIN_TENTATIVE_P: f32 = 0.50;

/// Default correlation-damping factor `alpha` (0.0..=1.0) for combining
/// entailment probabilities from multiple independent `source_id`s.
pub const DEFAULT_CORROBORATION_ALPHA: f32 = 0.70;

/// Lower bound for the `low` (doubtful) band used only for explicit fallback
/// when no confirmed or tentative answer is found.
pub const DEFAULT_LOW_CONFIDENCE_MIN_P: f32 = 0.30;

/// Probability clamp epsilon for log-odds arithmetic to prevent ±infinity.
const LOGIT_EPS: f64 = 0.01;

/// Log-odds transform `ln(p / (1 - p))`, clamped to `[LOGIT_EPS, 1 - LOGIT_EPS]`.
pub fn logit(p: f64) -> f64 {
    let c = p.clamp(LOGIT_EPS, 1.0 - LOGIT_EPS);
    (c / (1.0 - c)).ln()
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Combine entailment probabilities from multiple **distinct** sources using
/// damped log-odds over positive evidence (`p_i > 0.50`):
///
/// `logit(p_comb) = logit(p_max) + alpha * sum_{i != max, p_i > 0.50} logit(p_i)`
///
/// Properties:
/// - Single source `[p]` returns `p` verbatim (clamped to `[0.0, 1.0]`).
/// - Repeated weak-positive sources (`2x ~0.62`, `3x ~0.59`) cross `0.70`.
/// - Repeated negative sources (`3x 0.25`) NEVER inflate (`max = 0.25`).
/// - A strong later source (`0.85`) rehabilitates an earlier weak/vague source (`0.25`).
pub fn combine_corroboration_p(scores: &[f32], alpha: f32) -> Option<f32> {
    let finite: Vec<f32> = scores
        .iter()
        .copied()
        .filter(|p| p.is_finite())
        .map(|p| p.clamp(0.0, 1.0))
        .collect();
    if finite.is_empty() {
        return None;
    }

    let (max_idx, &p_max) = finite
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;

    let alpha_clamped = (alpha as f64).clamp(0.0, 1.0);
    let mut extra_logit = 0.0f64;
    let mut has_extra_positive = false;
    for (i, &p) in finite.iter().enumerate() {
        if i != max_idx && p > 0.50 {
            extra_logit += alpha_clamped * logit(p as f64);
            has_extra_positive = true;
        }
    }

    if !has_extra_positive || alpha_clamped == 0.0 {
        return Some(p_max);
    }

    let combined = sigmoid(logit(p_max as f64) + extra_logit);
    Some(combined.clamp(0.0, 0.995) as f32)
}

/// Map an effective entailment probability + decision margin to an `EdgeStatus`
/// using the same IEEE-754 boundary tolerance (`1e-6`) as `SystemOneJudge`.
pub fn classify_edge_status(effective_p: f32, margin: f32) -> EdgeStatus {
    let dist = (effective_p - 0.5).abs();
    if dist + 1e-6 >= margin {
        if effective_p >= 0.5 {
            EdgeStatus::Confirmed
        } else {
            EdgeStatus::Rejected
        }
    } else {
        EdgeStatus::Proposed
    }
}

/// Epistemic certainty band label for an edge (used in Kev states, MCP, Ask, and Studio).
pub fn edge_certainty_band(
    status: &str,
    judge_p: Option<f64>,
    min_tentative_p: f32,
) -> &'static str {
    match status {
        "confirmed" => "confirmed",
        "rejected" => "rejected",
        "superseded" => "superseded",
        "proposed" => match judge_p {
            Some(p) if p + 1e-6 >= min_tentative_p as f64 => "tentative",
            Some(_) => "low",
            None => "unjudged",
        },
        _ => "low",
    }
}

/// Effective confidence weight for graph traversal and PPR.
///
/// - `confirmed` edges keep full confidence (`judge_p.unwrap_or(weight)`).
/// - `proposed` (tentative / low) edges are quadratically damped (`p^2`),
///   ensuring confirmed paths always outrank tentative paths while still
///   allowing tentative neighborhoods to participate.
pub fn edge_confidence_weight(status: &str, judge_p: Option<f64>, weight: f64) -> f64 {
    let base = judge_p.unwrap_or(weight).clamp(0.0, 1.0);
    if status == "confirmed" {
        base
    } else {
        base * base
    }
}

/// Weak-link answer confidence propagation: an answer cannot be more certain
/// than the supporting graph path it depends on.
pub fn combine_answer_and_path_p(
    answer_p: f32,
    min_edge_p: Option<f32>,
    path_p: Option<f32>,
) -> f32 {
    let ans = answer_p.clamp(0.0, 1.0);
    match (min_edge_p, path_p) {
        (Some(min_e), Some(pp)) => (ans * pp).min(ans).min(min_e).clamp(0.0, 1.0),
        (Some(min_e), None) => (ans * min_e).min(ans).min(min_e).clamp(0.0, 1.0),
        (None, Some(pp)) => (ans * pp).min(ans).clamp(0.0, 1.0),
        (None, None) => ans,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_source_is_preserved() {
        assert_eq!(combine_corroboration_p(&[], 0.70), None);
        assert!((combine_corroboration_p(&[0.62], 0.70).unwrap() - 0.62).abs() < 1e-6);
        assert!((combine_corroboration_p(&[0.002], 0.70).unwrap() - 0.002).abs() < 1e-6);
    }

    #[test]
    fn two_weak_positive_sources_promote_to_confirmed() {
        let p = combine_corroboration_p(&[0.62, 0.64], DEFAULT_CORROBORATION_ALPHA).unwrap();
        assert!(p >= 0.70, "expected >= 0.70, got {p}");
        assert!(p < 0.75, "expected damped boost < 0.75, got {p}");
        assert_eq!(classify_edge_status(p, 0.20), EdgeStatus::Confirmed);
    }

    #[test]
    fn three_moderate_sources_promote_to_confirmed() {
        let p = combine_corroboration_p(&[0.58, 0.60, 0.59], DEFAULT_CORROBORATION_ALPHA).unwrap();
        assert!(p >= 0.70, "expected >= 0.70, got {p}");
        assert_eq!(classify_edge_status(p, 0.20), EdgeStatus::Confirmed);
    }

    #[test]
    fn repeated_negative_sources_never_inflate() {
        let p = combine_corroboration_p(&[0.25, 0.20, 0.30], DEFAULT_CORROBORATION_ALPHA).unwrap();
        assert!((p - 0.30).abs() < 1e-6, "expected 0.30, got {p}");
        assert_eq!(classify_edge_status(p, 0.20), EdgeStatus::Rejected);
    }

    #[test]
    fn strong_later_source_rehabilitates_weak_earlier_source() {
        let p = combine_corroboration_p(&[0.25, 0.85], DEFAULT_CORROBORATION_ALPHA).unwrap();
        assert!((p - 0.85).abs() < 1e-6, "expected 0.85, got {p}");
        assert_eq!(classify_edge_status(p, 0.20), EdgeStatus::Confirmed);

        let p2 = combine_corroboration_p(&[0.55, 0.88], DEFAULT_CORROBORATION_ALPHA).unwrap();
        assert!(p2 > 0.89 && p2 < 0.92, "expected ~0.894, got {p2}");
    }

    #[test]
    fn ieee754_boundary_confirmed_and_rejected() {
        assert_eq!(classify_edge_status(0.70, 0.20), EdgeStatus::Confirmed);
        assert_eq!(classify_edge_status(0.30, 0.20), EdgeStatus::Rejected);
        assert_eq!(classify_edge_status(0.699, 0.20), EdgeStatus::Proposed);
        assert_eq!(classify_edge_status(0.301, 0.20), EdgeStatus::Proposed);
    }

    #[test]
    fn confidence_weight_favors_confirmed_over_tentative() {
        let w_conf = edge_confidence_weight("confirmed", Some(0.85), 0.5);
        let w_tent = edge_confidence_weight("proposed", Some(0.65), 0.5);
        assert!((w_conf - 0.85).abs() < 1e-9);
        assert!((w_tent - 0.4225).abs() < 1e-9);
        assert!(w_conf > 2.0 * w_tent);
    }

    #[test]
    fn weak_link_caps_effective_answer_probability() {
        let eff = combine_answer_and_path_p(0.88, Some(0.60), Some(0.60));
        assert!((eff - 0.528).abs() < 1e-3, "got {eff}");
        assert!(eff <= 0.60);
    }
}
