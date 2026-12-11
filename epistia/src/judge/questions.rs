//! Typed question builders (Appendix A request shape).
//!
//! C1: all questions in one request share one state — batch questions
//! against a subgraph, never unrelated pairs.

use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub enum Question {
    Noul {
        instructions: String,
        true_desc: String,
        false_desc: String,
    },
    Choice {
        instructions: String,
        /// label → description (or null, which the API accepts).
        options: Vec<(String, Option<String>)>,
    },
    Score {
        instructions: String,
        levels: Vec<String>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct Questions {
    items: Vec<(String, Question)>,
}

impl Questions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Binary entailment with default criteria descriptions.
    pub fn noul(self, id: impl Into<String>, instructions: impl Into<String>) -> Self {
        self.noul_with(
            id,
            instructions,
            "The state supports this statement.",
            "The state does not support it, or contradicts it.",
        )
    }

    pub fn noul_with(
        mut self,
        id: impl Into<String>,
        instructions: impl Into<String>,
        true_desc: impl Into<String>,
        false_desc: impl Into<String>,
    ) -> Self {
        self.items.push((
            id.into(),
            Question::Noul {
                instructions: instructions.into(),
                true_desc: true_desc.into(),
                false_desc: false_desc.into(),
            },
        ));
        self
    }

    pub fn choice(
        self,
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: &[(&str, &str)],
    ) -> Self {
        let opts = options.iter().map(|(l, d)| (l.to_string(), Some(d.to_string()))).collect();
        self.choice_dyn(id, instructions, opts)
    }

    /// P2/P5 shape: candidates **plus a `none` option** (D41) — without it
    /// the distribution sums to 1 over the funnel and "nothing is relevant"
    /// is inexpressible.
    pub fn choice_with_none(
        self,
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: &[(&str, &str)],
    ) -> Self {
        let mut opts: Vec<(String, Option<String>)> =
            options.iter().map(|(l, d)| (l.to_string(), Some(d.to_string()))).collect();
        opts.push(("none".to_string(), None));
        self.choice_dyn(id, instructions, opts)
    }

    pub fn choice_dyn(
        mut self,
        id: impl Into<String>,
        instructions: impl Into<String>,
        options: Vec<(String, Option<String>)>,
    ) -> Self {
        self.items.push((
            id.into(),
            Question::Choice { instructions: instructions.into(), options },
        ));
        self
    }

    pub fn score(
        mut self,
        id: impl Into<String>,
        instructions: impl Into<String>,
        levels: &[&str],
    ) -> Self {
        self.items.push((
            id.into(),
            Question::Score {
                instructions: instructions.into(),
                levels: levels.iter().map(|s| s.to_string()).collect(),
            },
        ));
        self
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Question)> {
        self.items.iter().map(|(id, q)| (id, q))
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Largest option count across choice questions (funnel invariant, C2).
    pub fn max_choice_used(&self) -> usize {
        self.items
            .iter()
            .map(|(_, q)| match q {
                Question::Choice { options, .. } => options.len(),
                Question::Score { levels, .. } => levels.len(),
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// Smallest option count across choice questions (min_choice check).
    pub fn min_choice_used(&self) -> usize {
        self.items
            .iter()
            .filter_map(|(_, q)| match q {
                Question::Choice { options, .. } => Some(options.len()),
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX)
    }

    pub fn qtype_label(&self) -> &'static str {
        let mut kinds = self.items.iter().map(|(_, q)| match q {
            Question::Noul { .. } => "noul",
            Question::Choice { .. } => "choice",
            Question::Score { .. } => "score",
        });
        let first = kinds.next().unwrap_or("empty");
        if kinds.all(|k| k == first) {
            first
        } else {
            "mixed"
        }
    }

    pub fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (id, q) in &self.items {
            map.insert(id.clone(), question_json(q));
        }
        Value::Object(map)
    }

    /// Serialize questions in Google Gemini Decisions API (`gemini-decision-1`) format:
    /// - `noul` omits System One's `criteria: {"true": ..., "false": ...}` object (rejected by Gemini).
    /// - Question IDs and `choice` option keys that violate Gemini's `1..=64` `[A-Za-z0-9_-]+`
    ///   constraint (such as `<edge_uuid>::<mention_uuid>`) are transparently aliased and recorded
    ///   in the returned [`GeminiIdMap`] so responses remap losslessly back to caller IDs.
    pub fn to_gemini_json(&self) -> Value {
        self.to_gemini_json_mapped().0
    }

    pub fn to_gemini_json_mapped(&self) -> (Value, GeminiIdMap) {
        let mut used_qids: std::collections::HashSet<String> = self
            .items
            .iter()
            .filter(|(id, _)| is_valid_gemini_id(id))
            .map(|(id, _)| id.clone())
            .collect();
        let mut qid_idx = 0usize;
        let mut map = serde_json::Map::new();
        let mut id_map = GeminiIdMap::default();

        for (orig_id, q) in &self.items {
            let wire_id = if is_valid_gemini_id(orig_id) {
                orig_id.clone()
            } else {
                let alias = next_unused_id("q_", &mut qid_idx, &mut used_qids);
                id_map.question_ids.insert(alias.clone(), orig_id.clone());
                alias
            };

            let q_val = match q {
                Question::Noul { instructions, .. } => json!({
                    "type": "noul",
                    "instructions": instructions,
                }),
                Question::Choice { instructions, options } => {
                    let mut used_opts: std::collections::HashSet<String> = options
                        .iter()
                        .filter(|(l, _)| is_valid_gemini_id(l))
                        .map(|(l, _)| l.clone())
                        .collect();
                    let mut opt_idx = 0usize;
                    let mut opt_aliases = std::collections::HashMap::new();
                    let mut criteria = serde_json::Map::new();
                    for (orig_opt, desc) in options {
                        let wire_opt = if is_valid_gemini_id(orig_opt) {
                            orig_opt.clone()
                        } else {
                            let alias = next_unused_id("opt_", &mut opt_idx, &mut used_opts);
                            opt_aliases.insert(alias.clone(), orig_opt.clone());
                            alias
                        };
                        criteria.insert(
                            wire_opt,
                            desc.clone().map(Value::String).unwrap_or(Value::Null),
                        );
                    }
                    if !opt_aliases.is_empty() {
                        id_map.choice_options.insert(wire_id.clone(), opt_aliases);
                    }
                    json!({
                        "type": "choice",
                        "instructions": instructions,
                        "criteria": criteria,
                    })
                }
                Question::Score { .. } => question_json(q),
            };
            map.insert(wire_id, q_val);
        }
        (Value::Object(map), id_map)
    }

    pub fn serialized_len(&self) -> usize {
        self.to_json().to_string().len()
    }
}

/// Lossless reverse-mapping for question IDs and choice option keys that had to be
/// aliased to satisfy Google Gemini Decisions API's `[A-Za-z0-9_-]{1,64}` identifier rule.
#[derive(Debug, Clone, Default)]
pub struct GeminiIdMap {
    question_ids: std::collections::HashMap<String, String>,
    choice_options: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
}

impl GeminiIdMap {
    pub fn is_empty(&self) -> bool {
        self.question_ids.is_empty() && self.choice_options.is_empty()
    }

    /// Remap `response["answers"]` in place from Gemini wire IDs back to original caller IDs.
    pub fn remap_response(&self, response: &mut Value) {
        if self.is_empty() {
            return;
        }
        let Some(answers) = response.get_mut("answers").and_then(|v| v.as_object_mut()) else {
            return;
        };
        let old_entries: Vec<(String, Value)> = std::mem::take(answers).into_iter().collect();
        for (wire_qid, mut ans_val) in old_entries {
            if let Some(opt_map) = self.choice_options.get(&wire_qid) {
                if let Some(ans_obj) = ans_val.as_object_mut() {
                    if let Some(winner) = ans_obj.get("choice").and_then(|v| v.as_str()).map(String::from) {
                        if let Some(orig_opt) = opt_map.get(&winner) {
                            ans_obj.insert("choice".to_string(), Value::String(orig_opt.clone()));
                        }
                    }
                    if let Some(probs) = ans_obj.get_mut("probabilities").and_then(|v| v.as_object_mut()) {
                        let old_probs: Vec<(String, Value)> = std::mem::take(probs).into_iter().collect();
                        for (wire_opt, pval) in old_probs {
                            let orig_opt = opt_map.get(&wire_opt).cloned().unwrap_or(wire_opt);
                            probs.insert(orig_opt, pval);
                        }
                    }
                }
            }
            let orig_qid = self.question_ids.get(&wire_qid).cloned().unwrap_or(wire_qid);
            answers.insert(orig_qid, ans_val);
        }
    }
}

fn is_valid_gemini_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn next_unused_id(
    prefix: &str,
    counter: &mut usize,
    used: &mut std::collections::HashSet<String>,
) -> String {
    loop {
        let candidate = format!("{prefix}{}", *counter);
        *counter += 1;
        if used.insert(candidate.clone()) {
            return candidate;
        }
    }
}

fn question_json(q: &Question) -> Value {
    match q {
        Question::Noul { instructions, true_desc, false_desc } => json!({
            "type": "noul",
            "instructions": instructions,
            "criteria": { "true": true_desc, "false": false_desc },
        }),
        Question::Choice { instructions, options } => {
            let criteria: serde_json::Map<String, Value> = options
                .iter()
                .map(|(l, d)| (l.clone(), d.clone().map(Value::String).unwrap_or(Value::Null)))
                .collect();
            json!({ "type": "choice", "instructions": instructions, "criteria": criteria })
        }
        Question::Score { instructions, levels } => json!({
            "type": "score",
            "instructions": instructions,
            "criteria": levels,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_shape_matches_appendix_a() {
        let q = Questions::new()
            .noul("holds", "Does the relation hold?")
            .choice_with_none("best", "Which node answers the query?", &[("n_a", "desc a"), ("n_b", "desc b")])
            .score("strength", "How well supported?", &["unsupported", "entailed"]);
        let v = q.to_json();
        assert_eq!(v["holds"]["type"], "noul");
        assert_eq!(v["holds"]["criteria"]["true"], "The state supports this statement.");
        assert_eq!(v["best"]["criteria"]["none"], Value::Null);
        assert_eq!(v["best"]["criteria"]["n_a"], "desc a");
        assert_eq!(v["strength"]["criteria"][1], "entailed");
        assert_eq!(q.qtype_label(), "mixed");
        assert_eq!(q.max_choice_used(), 3); // 2 candidates + none
        assert_eq!(Questions::new().noul("x", "y").qtype_label(), "noul");
    }

    #[test]
    fn gemini_id_mapping_aliases_composite_ids_and_remaps_answers_losslessly() {
        let composite_qid =
            "01a251f7-bf79-74c5-861b-007701637a61::01a251f7-be14-7454-9a09-981a1e577e5f";
        let q = Questions::new()
            .noul("q_0", "Existing valid ID should not collide")
            .noul(composite_qid, "Does the relation hold?")
            .choice_with_none(
                "pick::winner",
                "Which candidate matches?",
                &[("node::alpha", "Alpha desc"), ("simple_node", "Simple desc")],
            );

        let (wire, id_map) = q.to_gemini_json_mapped();
        let obj = wire.as_object().unwrap();
        // Existing valid IDs are preserved verbatim; composite IDs get aliased cleanly.
        assert!(obj.contains_key("q_0"));
        assert!(obj.contains_key("q_1"));
        assert!(obj.contains_key("q_2"));
        assert!(!obj.contains_key(composite_qid));
        assert!(obj["q_1"].get("criteria").is_none()); // noul omits criteria for Gemini
        assert!(obj["q_2"]["criteria"].get("opt_0").is_some());
        assert!(obj["q_2"]["criteria"].get("simple_node").is_some());
        assert!(obj["q_2"]["criteria"].get("none").is_some());

        // Simulate Gemini Decisions API response using the wire IDs
        let mut resp = json!({
            "answers": {
                "q_0": { "type": "noul", "noul": 0.91 },
                "q_1": { "type": "noul", "noul": 0.87 },
                "q_2": {
                    "type": "choice",
                    "choice": "opt_0",
                    "probabilities": { "opt_0": 0.85, "simple_node": 0.10, "none": 0.05 },
                    "confidence": 0.85
                }
            }
        });
        id_map.remap_response(&mut resp);
        let answers = resp["answers"].as_object().unwrap();
        assert_eq!(answers["q_0"]["noul"], 0.91);
        assert_eq!(answers[composite_qid]["noul"], 0.87);
        assert_eq!(answers["pick::winner"]["choice"], "node::alpha");
        assert_eq!(answers["pick::winner"]["probabilities"]["node::alpha"], 0.85);
        assert_eq!(answers["pick::winner"]["probabilities"]["simple_node"], 0.10);
        assert_eq!(answers["pick::winner"]["probabilities"]["none"], 0.05);
    }
}
