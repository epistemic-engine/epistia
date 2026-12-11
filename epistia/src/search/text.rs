//! Text arm: FTS5 query construction.

/// High-frequency multilingual stopwords (EN/NL/DE/FR/ES/IT/PT) that otherwise
/// cause OR-joined FTS queries to match short relation prose ("The subject is
/// hosted on the object...") and outrank domain entities (Findings §2).
const STOPWORDS: &[&str] = &[
    // English
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with",
    // Dutch
    "de", "het", "een", "en", "van", "op", "te", "dat", "die", "zijn", "voor", "met", "als", "aan",
    "om", "ook", "wat", "waar", "hoe", "wie", "welke", "naar", "uit", "bij",
    // German
    "der", "das", "und", "ist", "nicht", "mit", "für", "auf", "von", "ein", "eine", "sind", "oder",
    "nach", "über", "wie", "wo", "wer", "welche",
    // French
    "le", "la", "les", "des", "une", "dans", "pour", "avec", "que", "qui", "est", "sont", "par",
    "sur", "mais", "cette", "où", "comment",
    // Spanish
    "el", "los", "las", "del", "una", "para", "con", "por", "como", "pero", "esta", "son", "qué",
    "dónde", "cómo",
    // Italian
    "il", "gli", "della", "delle", "degli", "nella", "che", "non", "per", "sono", "anche", "dove",
    // Portuguese
    "os", "as", "dos", "das", "uma", "não", "são", "pelo", "pela", "onde",
];

fn is_stopword(token: &str) -> bool {
    let cleaned = token.trim_matches(|c: char| !c.is_alphanumeric());
    if cleaned.is_empty() {
        return true;
    }
    let lower = cleaned.to_lowercase();
    STOPWORDS.contains(&lower.as_str())
}

/// Quote each whitespace token so user input cannot inject FTS5 syntax.
/// Stopwords are stripped before OR-joining (falling back to the raw tokens if
/// every token was a stopword, so no non-empty query ever turns blank).
pub fn fts_query(query: &str) -> String {
    let raw: Vec<&str> = query.split_whitespace().collect();
    if raw.is_empty() {
        return String::new();
    }
    let filtered: Vec<&str> = raw.iter().copied().filter(|t| !is_stopword(t)).collect();
    let terms = if filtered.is_empty() { &raw } else { &filtered };
    terms
        .iter()
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_user_input() {
        assert_eq!(fts_query("hello world"), "\"hello\" OR \"world\"");
        assert_eq!(fts_query("a\"b"), "\"a\"\"b\"");
        assert_eq!(fts_query("   "), "");
    }

    #[test]
    fn strips_stopwords_with_fallback() {
        assert_eq!(
            fts_query("where is the relational database?"),
            "\"relational\" OR \"database?\""
        );
        assert_eq!(
            fts_query("waar is de database van het project"),
            "\"database\" OR \"project\""
        );
        // All-stopword query falls back to raw tokens rather than returning empty
        assert_eq!(fts_query("where is the"), "\"where\" OR \"is\" OR \"the\"");
    }
}
