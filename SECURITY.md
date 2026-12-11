# Security Policy

## Security Architecture of Epistia

Epistia is designed to be **local-first and headless-safe by default**:

- **Epistia Studio (`epistia-view`):**
  - Binds to `127.0.0.1` by default.
  - Refuses to bind to any non-localhost address unless an authentication token is provided (`--token` or `EPISTIA_VIEW_TOKEN`, enforced via constant-time Bearer token middleware).
  - Runs in **read-only mode by default**; mutating endpoints (Ingest, Review, Maintenance, Layers write, App Undo/Redo, Trash Restore, Settings save) require explicitly passing `--allow-debug`.
  - Multi-DB creation and switching strictly validates database names against path traversal (`[A-Za-z0-9_-]+` only).
- **Secrets & Sidecar Files (`<db>.yaml`):**
  - Provider API keys should always be referenced via `${ENV_VAR}` placeholders (e.g. `api_key: ${OPENROUTER_API_KEY}`), never stored in plaintext inside `.yaml` sidecar files.
  - Configuration inspection APIs redact/never return resolved secret values.
- **SQL & FTS Safety:**
  - All database queries use parameterized bindings (`?1`, `?2`, ...).
  - User search queries are quoted before passing to SQLite FTS5 to prevent FTS syntax injection.
  - `node.props` paths are strictly validated before translation to JSON path queries.

## Reporting a Vulnerability

If you discover a security vulnerability in Epistia, please **do not** open a public GitHub issue.

Instead, report it privately via GitHub Security Advisories (*Security → Advisories → Report a vulnerability*) on the repository, including:
- Affected crate/binary and version or commit SHA
- Minimal reproduction steps or proof-of-concept
- Expected vs. actual impact

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.
