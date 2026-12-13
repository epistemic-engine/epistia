//! Bi-temporal edge validity helpers (TODO #3, Zep/Graphiti-inspired).
//!
//! Epistia tracks two orthogonal timelines per edge:
//! - **Transaction / system time (`created_at`, `evidence.superseded.at`):**
//!   when the edge entered or was superseded in the graph.
//! - **Real-world validity time (`valid_from`, `valid_until`):**
//!   half-open interval `[valid_from, valid_until)` during which the relation
//!   holds in the world (`NULL` = unbounded).
//!
//! All timestamps are normalized to fixed-width 24-char UTC RFC3339 milliseconds
//! (`YYYY-MM-DDTHH:MM:SS.mmmZ`), matching SQLite's `strftime('%Y-%m-%dT%H:%M:%fZ','now')`
//! byte-for-byte so pure lexicographical SQL comparisons (`<=`, `>`) are exact.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};

/// Current UTC timestamp formatted identically to SQLite `strftime('%Y-%m-%dT%H:%M:%fZ','now')`
/// (`YYYY-MM-DDTHH:MM:SS.mmmZ`, 24 ASCII bytes).
pub fn now_utc_iso() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    format_unix_utc(total_secs, millis)
}

/// Strictly monotonic UTC timestamp (`> prev_ts`) used for append-only transaction-time
/// intervals `[tx_from, tx_until)` in `node_version` and `edge_history` (Schema v10).
/// Returns `now_utc_iso()` when strictly later than `prev_ts`; otherwise advances `prev_ts`
/// by `+1 ms` so back-to-back updates within the same millisecond never create empty intervals.
pub fn next_monotonic_utc(prev_ts: &str) -> String {
    let now = now_utc_iso();
    let prev = prev_ts.trim();
    if prev.is_empty() || now.as_str() > prev {
        return now;
    }
    if let Ok((secs, millis)) = parse_to_unix_utc(prev) {
        let next_ms = millis + 1;
        if next_ms < 1000 {
            return format_unix_utc(secs, next_ms);
        }
        return format_unix_utc(secs + 1, 0);
    }
    now
}

/// Validate that an optional half-open interval `[valid_from, valid_until)` is non-empty
/// (`valid_from < valid_until` when both bounds are present).
pub fn validate_validity_interval(
    valid_from: Option<&str>,
    valid_until: Option<&str>,
) -> Result<()> {
    if let (Some(f), Some(u)) = (valid_from, valid_until) {
        if f >= u {
            return Err(Error::Other(format!(
                "valid_from ({f}) must be strictly earlier than valid_until ({u})"
            )));
        }
    }
    Ok(())
}

/// Normalize a flexible ISO-8601 date/timestamp input into canonical 24-char UTC
/// `YYYY-MM-DDTHH:MM:SS.mmmZ`:
/// - `"2025"` -> `"2025-01-01T00:00:00.000Z"`
/// - `"2025-06"` -> `"2025-06-01T00:00:00.000Z"`
/// - `"2025-06-15"` -> `"2025-06-15T00:00:00.000Z"`
/// - `"2025-06-15T14:30:00Z"` -> `"2025-06-15T14:30:00.000Z"`
/// - `"2025-06-15T16:30:00+02:00"` -> `"2025-06-15T14:30:00.000Z"`
/// - `"2025-06-15 14:30:00.123Z"` -> `"2025-06-15T14:30:00.123Z"`
pub fn normalize_timestamp(raw: &str) -> Result<String> {
    let (utc_secs, millis) = parse_to_unix_utc(raw)?;
    Ok(format_unix_utc(utc_secs, millis))
}

fn parse_to_unix_utc(raw: &str) -> Result<(i64, u32)> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(Error::Other("timestamp must not be empty".into()));
    }

    // Split date and optional time part on 'T', 't', or ' '
    let (date_part, time_part) = match s.find(['T', 't', ' ']) {
        Some(idx) => (&s[..idx], Some(s[idx + 1..].trim())),
        None => (s, None),
    };

    let dparts: Vec<&str> = date_part.split('-').collect();
    if dparts.is_empty() || dparts.len() > 3 {
        return Err(Error::Other(format!("invalid ISO-8601 date '{raw}'")));
    }
    if dparts[0].len() != 4 || !dparts[0].chars().all(|c| c.is_ascii_digit()) {
        return Err(Error::Other(format!("invalid ISO-8601 year in '{raw}'")));
    }
    let year: i32 = dparts[0]
        .parse()
        .map_err(|_| Error::Other(format!("invalid year in '{raw}'")))?;
    let month: u32 = if dparts.len() >= 2 {
        parse_2digit(dparts[1], 1, 12, raw)?
    } else {
        1
    };
    let max_day = days_in_month(year, month);
    let day: u32 = if dparts.len() == 3 {
        parse_2digit(dparts[2], 1, max_day, raw)?
    } else {
        1
    };

    let (hour, minute, second, millis, tz_offset_secs) = if let Some(tp) = time_part {
        if tp.is_empty() {
            (0, 0, 0, 0, 0i64)
        } else {
            parse_time_and_tz(tp, raw)?
        }
    } else {
        (0, 0, 0, 0, 0i64)
    };

    let days = days_from_civil(year, month, day);
    let local_secs = days * 86_400 + (hour as i64) * 3600 + (minute as i64) * 60 + (second as i64);
    let utc_secs = local_secs - tz_offset_secs;
    Ok((utc_secs, millis))
}

/// Optional normalizer: trims empty strings to `None`, normalizes non-empty strings.
pub fn normalize_optional_timestamp(raw: Option<&str>) -> Result<Option<String>> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => Ok(Some(normalize_timestamp(s)?)),
        None => Ok(None),
    }
}

/// True iff normalized timestamp `at` lies inside the half-open interval `[valid_from, valid_until)`.
pub fn is_valid_at(valid_from: Option<&str>, valid_until: Option<&str>, at: &str) -> bool {
    let after_start = valid_from.is_none_or(|f| f <= at);
    let before_end = valid_until.is_none_or(|u| u > at);
    after_start && before_end
}

/// True iff two half-open validity intervals `[a_from, a_until)` and `[b_from, b_until)`
/// share at least one point in time. Adjacent intervals (`a_until == b_from`) do NOT overlap,
/// allowing clean sequential transitions without triggering false P4 contradictions.
pub fn intervals_overlap(
    a_from: Option<&str>,
    a_until: Option<&str>,
    b_from: Option<&str>,
    b_until: Option<&str>,
) -> bool {
    if let (Some(au), Some(bf)) = (a_until, b_from) {
        if au <= bf {
            return false;
        }
    }
    if let (Some(bu), Some(af)) = (b_until, a_from) {
        if bu <= af {
            return false;
        }
    }
    true
}

// ── pure-Rust UTC civil calendar arithmetic (Howard Hinnant algorithm) ───────

fn parse_2digit(s: &str, min: u32, max: u32, raw: &str) -> Result<u32> {
    if s.len() != 2 || !s.chars().all(|c| c.is_ascii_digit()) {
        return Err(Error::Other(format!("invalid date/time component '{s}' in '{raw}'")));
    }
    let v: u32 = s
        .parse()
        .map_err(|_| Error::Other(format!("invalid component '{s}' in '{raw}'")))?;
    if v < min || v > max {
        return Err(Error::Other(format!("out-of-range component '{s}' in '{raw}'")));
    }
    Ok(v)
}

fn parse_time_and_tz(tp: &str, raw: &str) -> Result<(u32, u32, u32, u32, i64)> {
    // Strip trailing Z/z or +HH:MM / -HH:MM offset
    let (core, tz_offset_secs) = if let Some(stripped) = tp.strip_suffix(['Z', 'z']) {
        (stripped, 0i64)
    } else if let Some(idx) = tp.rfind(['+', '-']) {
        let sign: i64 = if &tp[idx..idx + 1] == "+" { 1 } else { -1 };
        let tz = &tp[idx + 1..];
        let (th, tm) = if let Some((h, m)) = tz.split_once(':') {
            (parse_2digit(h, 0, 23, raw)?, parse_2digit(m, 0, 59, raw)?)
        } else if tz.len() == 4 {
            (parse_2digit(&tz[..2], 0, 23, raw)?, parse_2digit(&tz[2..], 0, 59, raw)?)
        } else {
            return Err(Error::Other(format!("invalid timezone offset in '{raw}'")));
        };
        (&tp[..idx], sign * ((th as i64) * 3600 + (tm as i64) * 60))
    } else {
        (tp, 0i64)
    };

    let (hms, frac) = match core.split_once('.') {
        Some((h, f)) => (h, Some(f)),
        None => (core, None),
    };
    let hparts: Vec<&str> = hms.split(':').collect();
    if hparts.len() < 2 || hparts.len() > 3 {
        return Err(Error::Other(format!("invalid time '{tp}' in '{raw}'")));
    }
    let hour = parse_2digit(hparts[0], 0, 23, raw)?;
    let minute = parse_2digit(hparts[1], 0, 59, raw)?;
    let second = if hparts.len() == 3 {
        parse_2digit(hparts[2], 0, 59, raw)?
    } else {
        0
    };
    let millis = if let Some(f) = frac {
        if f.is_empty() || !f.chars().all(|c| c.is_ascii_digit()) {
            return Err(Error::Other(format!("invalid fractional seconds in '{raw}'")));
        }
        let mut padded = f.chars().take(3).collect::<String>();
        while padded.len() < 3 {
            padded.push('0');
        }
        padded
            .parse::<u32>()
            .map_err(|_| Error::Other(format!("invalid milliseconds in '{raw}'")))?
    } else {
        0
    };
    Ok((hour, minute, second, millis, tz_offset_secs))
}

fn is_leap(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap(y) { 29 } else { 28 },
        _ => 30,
    }
}

fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = y as i64 - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = m as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32, d as u32)
}

fn format_unix_utc(secs: i64, millis: u32) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_flexible_iso_inputs_to_fixed_24_char_utc() {
        assert_eq!(normalize_timestamp("2025").unwrap(), "2025-01-01T00:00:00.000Z");
        assert_eq!(normalize_timestamp("2025-06").unwrap(), "2025-06-01T00:00:00.000Z");
        assert_eq!(normalize_timestamp("2025-06-15").unwrap(), "2025-06-15T00:00:00.000Z");
        assert_eq!(
            normalize_timestamp("2025-06-15T14:30:00Z").unwrap(),
            "2025-06-15T14:30:00.000Z"
        );
        assert_eq!(
            normalize_timestamp("2025-06-15T16:30:00+02:00").unwrap(),
            "2025-06-15T14:30:00.000Z"
        );
        assert_eq!(
            normalize_timestamp("2025-06-15 14:30:00.42Z").unwrap(),
            "2025-06-15T14:30:00.420Z"
        );
        assert!(normalize_timestamp("not-a-date").is_err());
        assert!(normalize_timestamp("2025-02-30").is_err());
    }

    #[test]
    fn half_open_validity_and_overlap_semantics() {
        let t1 = "2024-01-01T00:00:00.000Z";
        let t2 = "2025-06-01T00:00:00.000Z";
        let t3 = "2026-01-01T00:00:00.000Z";
        assert!(is_valid_at(Some(t1), Some(t2), "2025-03-01T00:00:00.000Z"));
        assert!(is_valid_at(Some(t1), Some(t2), t1));
        assert!(!is_valid_at(Some(t1), Some(t2), t2)); // exclusive upper bound
        assert!(is_valid_at(None, None, t3));

        // Adjacent intervals [t1, t2) and [t2, ∞) do NOT overlap
        assert!(!intervals_overlap(Some(t1), Some(t2), Some(t2), None));
        assert!(!intervals_overlap(Some(t2), None, Some(t1), Some(t2)));
        // Overlapping intervals [t1, t3) and [t2, ∞) DO overlap
        assert!(intervals_overlap(Some(t1), Some(t3), Some(t2), None));
        // Timeless interval overlaps everything
        assert!(intervals_overlap(None, None, Some(t2), Some(t3)));
    }

    #[test]
    fn next_monotonic_utc_advances_past_future_or_same_ms() {
        let future = "2099-12-31T23:59:59.999Z";
        assert_eq!(next_monotonic_utc(future), "2100-01-01T00:00:00.000Z");
        let mid = "2099-06-15T12:00:00.123Z";
        assert_eq!(next_monotonic_utc(mid), "2099-06-15T12:00:00.124Z");
        let past = "2020-01-01T00:00:00.000Z";
        assert!(next_monotonic_utc(past).as_str() > past);
    }
}
