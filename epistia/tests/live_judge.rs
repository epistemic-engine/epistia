//! Live Phase 3 verification against `kev:9b-nvfp4` on 192.0.2.29.
//! Ignored by default — run with:
//!   cargo test --test live_judge -- --ignored --nocapture
//!
//! ONE test so capability discovery (the expensive part: boundary probes
//! with real prefills) runs once: discover caps, assert the measured
//! profile, then a full round-trip over all three question types with the
//! gate and the decision log (D8). Keep one judge resident (C3).

use epistia::judge::{self, Judge};
use epistia::{AnswerValue, Epistia, Gate, Questions};
use serde_json::json;

const BASE: &str = "http://127.0.0.1:11434";
const MODEL: &str = "kev:9b-nvfp4";

#[tokio::test]
#[ignore = "needs the live Ollama server on 192.0.2.29; discovery takes ~1-2 min"]
async fn live_judge_verification() {
    let j = judge::systemone(BASE, MODEL, None);

    // 1) capability discovery (D30) — boundaries probed, not assumed
    let caps = j.caps().await.unwrap();
    eprintln!("discovered caps: {caps:?}");
    assert_eq!(caps.max_choice, 255);
    assert_eq!(caps.min_choice, 1);
    assert_eq!(caps.max_score, 255);
    assert_eq!(caps.min_score, 1);
    assert!(caps.max_state_bytes >= 64 * 1024);
    let caps2 = j.caps().await.unwrap(); // cached
    assert_eq!(caps2.max_choice, caps.max_choice);

    // 2) round-trip through the facade: all three question types, one state (C1)
    let c = Epistia::builder()
        .sqlite(":memory:")
        .namespace("servers")
        .judge(j.clone())
        .build()
        .await
        .unwrap();
    let state = json!(
        "Mimir is the PostgreSQL server at 192.0.2.55. Saga is the wiki server at 192.0.2.75."
    );
    let q = Questions::new()
        .noul("mimir_db", "Judging ONLY from the state: does Mimir provide PostgreSQL?")
        .choice_with_none(
            "wiki",
            "Which server provides the wiki?",
            &[("mimir", "Mimir at 192.0.2.55"), ("saga", "Saga at 192.0.2.75")],
        )
        .score(
            "support",
            "How well supported is: Mimir provides PostgreSQL?",
            &["unsupported", "weakly supported", "well supported", "entailed"],
        );
    let jud = c.judge(state.clone(), q).await.unwrap();
    eprintln!("answers:");
    for (id, a) in &jud.answers {
        eprintln!("  {id}: {:?} p={:.4} margin={:.4} gate={:?}", a.value, a.probability, a.margin, a.gate);
    }
    assert_eq!(jud.answers["mimir_db"].value, AnswerValue::Bool(true));
    assert_eq!(jud.answers["mimir_db"].gate, Gate::Accepted);
    assert_eq!(jud.answers["wiki"].value, AnswerValue::Choice("saga".into()));
    if let AnswerValue::Score(mean) = jud.answers["support"].value {
        assert!(mean > 1.5, "well-supported statement should grade above 'weakly'");
    } else {
        panic!("score answer missing");
    }
    assert_eq!(jud.usage.output_tokens, 0); // decision models generate nothing
    assert!(jud.answers["wiki"].probabilities.contains_key("none")); // D41

    // 3) decision log: replayable (D8)
    let id = jud.decision_id.clone().expect("decision logged");
    let rec = c.store().get_decision(&id).await.unwrap().unwrap();
    assert_eq!(rec.state_sha256, jud.state_sha256);
    assert_eq!(rec.qtype, "mixed");
    assert!(rec.request.contains("mimir_db") && rec.request.contains(MODEL));
    assert!(rec.response.contains("answers"));
    eprintln!("decision {id} logged, sha256={}", rec.state_sha256);
}
