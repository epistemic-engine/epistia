//! Pure-Rust, zero-LLM deterministic relative date resolution anchored to `reference_date`.
//!
//! Resolves English and Dutch relative temporal phrases (e.g. `yesterday`, `last Saturday`,
//! `3 weeks ago`, `next month`, `gisteren`, `vorige week`) into explicit ISO-8601 dates or
//! intervals relative to a document/session `reference_date`.
//!
//! **Quote-anchor invariant:** Epistia never mutates the raw source text (preserving exact
//! character offsets and verbatim quotes); instead, [`format_temporal_anchors`] renders a
//! compact reference table prepended to the extraction prompt context so LLM extractors can
//! populate `valid_from` / `valid_until` and notes without calendar arithmetic errors.

use std::collections::HashSet;

/// Civil Gregorian calendar date (`YYYY-MM-DD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SimpleDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

impl SimpleDate {
    /// Parse the leading `YYYY-MM-DD` date from any ISO-8601 date or timestamp string
    /// (e.g. `"2023-05-25"`, `"2023-05-25T13:14:00Z"`).
    pub fn parse_iso(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        let bytes = trimmed.as_bytes();
        if bytes.len() < 10 || bytes[4] != b'-' || bytes[7] != b'-' {
            return None;
        }
        let year: i32 = trimmed[0..4].parse().ok()?;
        let month: u8 = trimmed[5..7].parse().ok()?;
        let day: u8 = trimmed[8..10].parse().ok()?;
        if !(1..=12).contains(&month) {
            return None;
        }
        let max_d = days_in_month(year, month);
        if day < 1 || day > max_d {
            return None;
        }
        Some(Self { year, month, day })
    }

    pub fn format_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    pub fn format_ym(self) -> String {
        format!("{:04}-{:02}", self.year, self.month)
    }

    /// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
    pub fn to_days_since_epoch(self) -> i64 {
        let y = self.year as i64 - if self.month <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = self.month as u64;
        let d = self.day as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe as i64 - 719_468
    }

    /// Inverse of [`Self::to_days_since_epoch`].
    pub fn from_days_since_epoch(z: i64) -> Self {
        let z = z + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe as i64 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
        Self {
            year,
            month: m as u8,
            day: d as u8,
        }
    }

    pub fn add_days(self, delta: i64) -> Self {
        Self::from_days_since_epoch(self.to_days_since_epoch() + delta)
    }

    pub fn add_months(self, delta_months: i32) -> Self {
        let total = (self.year * 12 + (self.month as i32 - 1)) + delta_months;
        let year = total.div_euclid(12);
        let month = (total.rem_euclid(12) + 1) as u8;
        let day = self.day.min(days_in_month(year, month));
        Self { year, month, day }
    }

    pub fn add_years(self, delta_years: i32) -> Self {
        let year = self.year + delta_years;
        let day = self.day.min(days_in_month(year, self.month));
        Self {
            year,
            month: self.month,
            day,
        }
    }

    /// Day of week: `0 = Monday, 1 = Tuesday, ..., 6 = Sunday`.
    pub fn weekday_mon0(self) -> u8 {
        // 1970-01-01 was a Thursday (index 3 in Mon=0..Sun=6)
        (self.to_days_since_epoch() + 3).rem_euclid(7) as u8
    }

    pub fn weekday_name_en(self) -> &'static str {
        match self.weekday_mon0() {
            0 => "Monday",
            1 => "Tuesday",
            2 => "Wednesday",
            3 => "Thursday",
            4 => "Friday",
            5 => "Saturday",
            _ => "Sunday",
        }
    }

    /// Most recent occurrence of `target_wd` strictly before `self` (`-1..-7` days).
    pub fn prev_weekday(self, target_wd: u8) -> Self {
        let cur = self.weekday_mon0() as i64;
        let tgt = (target_wd % 7) as i64;
        let mut back = (cur - tgt).rem_euclid(7);
        if back == 0 {
            back = 7;
        }
        self.add_days(-back)
    }

    /// Earliest occurrence of `target_wd` strictly after `self` (`+1..+7` days).
    pub fn next_weekday(self, target_wd: u8) -> Self {
        let cur = self.weekday_mon0() as i64;
        let tgt = (target_wd % 7) as i64;
        let mut fwd = (tgt - cur).rem_euclid(7);
        if fwd == 0 {
            fwd = 7;
        }
        self.add_days(fwd)
    }
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap_year(year) { 29 } else { 28 },
        _ => 30,
    }
}

/// A resolved relative temporal expression found in text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRelativeDate {
    pub phrase: String,
    pub resolved: String,
}

fn parse_weekday(tok: &str) -> Option<u8> {
    match tok {
        "monday" | "maandag" => Some(0),
        "tuesday" | "dinsdag" => Some(1),
        "wednesday" | "woensdag" => Some(2),
        "thursday" | "donderdag" => Some(3),
        "friday" | "vrijdag" => Some(4),
        "saturday" | "zaterdag" => Some(5),
        "sunday" | "zondag" => Some(6),
        _ => None,
    }
}

fn parse_small_number(tok: &str) -> Option<i32> {
    if let Ok(n) = tok.parse::<i32>() {
        if (1..=1000).contains(&n) {
            return Some(n);
        }
    }
    match tok {
        "a" | "an" | "one" | "een" => Some(1),
        "two" | "twee" | "couple" => Some(2),
        "three" | "drie" => Some(3),
        "four" | "vier" => Some(4),
        "five" | "vijf" => Some(5),
        "six" | "zes" => Some(6),
        "seven" | "zeven" => Some(7),
        "eight" | "acht" => Some(8),
        "nine" | "negen" => Some(9),
        "ten" | "tien" => Some(10),
        "eleven" | "elf" => Some(11),
        "twelve" | "twaalf" => Some(12),
        _ => None,
    }
}

/// Deterministically scan `text` for English and Dutch relative temporal phrases and
/// resolve them against `reference_date` (`YYYY-MM-DD` or ISO-8601 timestamp).
/// Returns deduplicated `(phrase, resolved_iso)` pairs in order of first appearance.
pub fn resolve_relative_dates(text: &str, reference_date: &str) -> Vec<ResolvedRelativeDate> {
    let Some(anchor) = SimpleDate::parse_iso(reference_date) else {
        return Vec::new();
    };

    // Tokenize into lowercase alphanumeric words while preserving order.
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |phrase: String, resolved: String| {
        let key = format!("{phrase}=>{resolved}");
        if seen.insert(key) {
            out.push(ResolvedRelativeDate { phrase, resolved });
        }
    };

    let n = tokens.len();
    let mut i = 0;
    while i < n {
        let t0 = tokens[i].as_str();

        // 4-word phrases: "the day before yesterday" / "the day after tomorrow"
        if i + 3 < n
            && t0 == "the"
            && tokens[i + 1] == "day"
            && tokens[i + 2] == "before"
            && tokens[i + 3] == "yesterday"
        {
            push(
                "the day before yesterday".into(),
                anchor.add_days(-2).format_iso(),
            );
            i += 4;
            continue;
        }
        if i + 3 < n
            && t0 == "the"
            && tokens[i + 1] == "day"
            && tokens[i + 2] == "after"
            && tokens[i + 3] == "tomorrow"
        {
            push(
                "the day after tomorrow".into(),
                anchor.add_days(2).format_iso(),
            );
            i += 4;
            continue;
        }

        // 3-word phrases: "<N> days/weeks/months/years ago" / "<N> dagen/weken/maanden/jaar geleden"
        // or "in <N> days/weeks/months/years" / "over <N> dagen/weken/maanden/jaar"
        if i + 2 < n {
            let t1 = tokens[i + 1].as_str();
            let t2 = tokens[i + 2].as_str();

            if t2 == "ago" || t2 == "geleden" {
                if let Some(qty) = parse_small_number(t0) {
                    let resolved = match t1 {
                        "day" | "days" | "dag" | "dagen" => Some(anchor.add_days(-(qty as i64)).format_iso()),
                        "week" | "weeks" | "weken" => Some(anchor.add_days(-(qty as i64 * 7)).format_iso()),
                        "month" | "months" | "maand" | "maanden" => Some(anchor.add_months(-qty).format_ym()),
                        "year" | "years" | "jaar" | "jaren" => Some(format!("{:04}", anchor.add_years(-qty).year)),
                        _ => None,
                    };
                    if let Some(res) = resolved {
                        push(format!("{t0} {t1} {t2}"), res);
                        i += 3;
                        continue;
                    }
                }
            }

            if t0 == "in" || t0 == "over" {
                if let Some(qty) = parse_small_number(t1) {
                    let resolved = match t2 {
                        "day" | "days" | "dag" | "dagen" => Some(anchor.add_days(qty as i64).format_iso()),
                        "week" | "weeks" | "weken" => Some(anchor.add_days(qty as i64 * 7).format_iso()),
                        "month" | "months" | "maand" | "maanden" => Some(anchor.add_months(qty).format_ym()),
                        "year" | "years" | "jaar" | "jaren" => Some(format!("{:04}", anchor.add_years(qty).year)),
                        _ => None,
                    };
                    if let Some(res) = resolved {
                        push(format!("{t0} {t1} {t2}"), res);
                        i += 3;
                        continue;
                    }
                }
            }
        }

        // 2-word phrases: "last/next <weekday|week|month|year>" and Dutch "vorige/vorig/volgende/volgend ..."
        if i + 1 < n {
            let t1 = tokens[i + 1].as_str();
            if matches!(t0, "last" | "vorige" | "vorig" | "afgelopen") {
                if let Some(wd) = parse_weekday(t1) {
                    push(format!("{t0} {t1}"), anchor.prev_weekday(wd).format_iso());
                    i += 2;
                    continue;
                }
                match t1 {
                    "week" => {
                        let end = anchor.add_days(-(anchor.weekday_mon0() as i64) - 1);
                        let start = end.add_days(-6);
                        push(format!("{t0} {t1}"), format!("{}..{}", start.format_iso(), end.format_iso()));
                        i += 2;
                        continue;
                    }
                    "month" | "maand" => {
                        push(format!("{t0} {t1}"), anchor.add_months(-1).format_ym());
                        i += 2;
                        continue;
                    }
                    "year" | "jaar" => {
                        push(format!("{t0} {t1}"), format!("{:04}", anchor.year - 1));
                        i += 2;
                        continue;
                    }
                    "weekend" => {
                        let sun = anchor.prev_weekday(6);
                        let sat = sun.add_days(-1);
                        push(format!("{t0} {t1}"), format!("{}..{}", sat.format_iso(), sun.format_iso()));
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            } else if matches!(t0, "next" | "volgende" | "volgend" | "komende") {
                if let Some(wd) = parse_weekday(t1) {
                    push(format!("{t0} {t1}"), anchor.next_weekday(wd).format_iso());
                    i += 2;
                    continue;
                }
                match t1 {
                    "week" => {
                        let start = anchor.add_days(7 - anchor.weekday_mon0() as i64);
                        let end = start.add_days(6);
                        push(format!("{t0} {t1}"), format!("{}..{}", start.format_iso(), end.format_iso()));
                        i += 2;
                        continue;
                    }
                    "month" | "maand" => {
                        push(format!("{t0} {t1}"), anchor.add_months(1).format_ym());
                        i += 2;
                        continue;
                    }
                    "year" | "jaar" => {
                        push(format!("{t0} {t1}"), format!("{:04}", anchor.year + 1));
                        i += 2;
                        continue;
                    }
                    "weekend" => {
                        let sat = anchor.next_weekday(5);
                        let sun = sat.add_days(1);
                        push(format!("{t0} {t1}"), format!("{}..{}", sat.format_iso(), sun.format_iso()));
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            } else if matches!(t0, "this" | "deze" | "dit") {
                match t1 {
                    "month" | "maand" => {
                        push(format!("{t0} {t1}"), anchor.format_ym());
                        i += 2;
                        continue;
                    }
                    "year" | "jaar" => {
                        push(format!("{t0} {t1}"), format!("{:04}", anchor.year));
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
        }

        // Single-word relative anchors
        match t0 {
            "today" | "vandaag" => push(t0.into(), anchor.format_iso()),
            "yesterday" | "gisteren" => push(t0.into(), anchor.add_days(-1).format_iso()),
            "eergisteren" => push(t0.into(), anchor.add_days(-2).format_iso()),
            "tomorrow" | "morgen" => push(t0.into(), anchor.add_days(1).format_iso()),
            "overmorgen" => push(t0.into(), anchor.add_days(2).format_iso()),
            _ => {}
        }

        i += 1;
    }

    out
}

/// Format a compact deterministic temporal anchor block for extraction prompts when
/// `reference_date` is provided and at least one relative date phrase is found in `text`.
/// Returns `None` if `reference_date` is not parseable or no relative phrases appear.
pub fn format_temporal_anchors(text: &str, reference_date: &str) -> Option<String> {
    let anchor = SimpleDate::parse_iso(reference_date)?;
    let resolved = resolve_relative_dates(text, reference_date);
    if resolved.is_empty() {
        return None;
    }
    let pairs: Vec<String> = resolved
        .into_iter()
        .take(16)
        .map(|r| format!("\"{}\" => {}", r.phrase, r.resolved))
        .collect();
    Some(format!(
        "Resolved relative dates (anchored to {} {}): [{}]. Use these exact ISO dates when setting `valid_from`/`valid_until` or temporal notes; keep `quote` verbatim from the text.\n",
        anchor.format_iso(),
        anchor.weekday_name_en(),
        pairs.join("; ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso_dates_and_weekdays() {
        // 2023-05-25 was a Thursday (from LoCoMo session_2!)
        let d = SimpleDate::parse_iso("2023-05-25T13:14:00Z").unwrap();
        assert_eq!(d.format_iso(), "2023-05-25");
        assert_eq!(d.weekday_name_en(), "Thursday");
        assert_eq!(d.prev_weekday(5).format_iso(), "2023-05-20"); // last Saturday
        assert_eq!(d.next_weekday(0).format_iso(), "2023-05-29"); // next Monday
    }

    #[test]
    fn handles_leap_year_month_arithmetic() {
        let d = SimpleDate::parse_iso("2024-02-29").unwrap();
        assert_eq!(d.add_years(1).format_iso(), "2025-02-28");
        assert_eq!(d.add_days(1).format_iso(), "2024-03-01");
        let jan31 = SimpleDate::parse_iso("2024-01-31").unwrap();
        assert_eq!(jan31.add_months(1).format_iso(), "2024-02-29");
    }

    #[test]
    fn resolves_english_and_dutch_relative_phrases() {
        let text = "I ran a charity race last Saturday and started training 3 weeks ago. Tomorrow I meet Melanie, and next month we travel. Gisteren belde ik en vorige maand verhuisden we.";
        let res = resolve_relative_dates(text, "2023-05-25");
        let map: std::collections::HashMap<_, _> =
            res.into_iter().map(|r| (r.phrase, r.resolved)).collect();
        assert_eq!(map.get("last saturday").map(String::as_str), Some("2023-05-20"));
        assert_eq!(map.get("3 weeks ago").map(String::as_str), Some("2023-05-04"));
        assert_eq!(map.get("tomorrow").map(String::as_str), Some("2023-05-26"));
        assert_eq!(map.get("next month").map(String::as_str), Some("2023-06"));
        assert_eq!(map.get("gisteren").map(String::as_str), Some("2023-05-24"));
        assert_eq!(map.get("vorige maand").map(String::as_str), Some("2023-04"));
    }

    #[test]
    fn format_temporal_anchors_omits_when_no_relative_phrases() {
        assert!(format_temporal_anchors("Epistia uses SQLite and pgvector.", "2026-12-11").is_none());
        let block = format_temporal_anchors("We deployed yesterday.", "2026-12-11").unwrap();
        assert!(block.contains("\"yesterday\" => 2026-12-10"));
        assert!(block.contains("2026-12-11 Friday"));
    }
}
