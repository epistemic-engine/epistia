# Contributing to Epistia

Thank you for your interest in contributing to Epistia!

## Branching Model

- **`develop`** is the active development branch — please target Pull Requests against `develop`.
- **`main`** is reserved exclusively for tested releases.

## Prerequisites

- **Rust** (stable toolchain, edition 2021) — SQLite (`rusqlite` bundled) and `sqlite-vec` compile from source with zero external C system dependencies.
- **Node.js ≥ 20** (only required if you edit the Epistia Studio frontend under `view/frontend/`).

## Building & Testing

```bash
# Check every crate and target (0 warnings expected)
cargo check --workspace --all-targets

# Run the full offline test suite (no external LLM/Ollama required)
cargo test --workspace

# Verify the standalone external-crate quickstart example
cargo run --manifest-path examples/quickstart/Cargo.toml

# Verify rustdoc builds cleanly
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

### Editing the Epistia Studio UI (`view/frontend/`)

`epistia-view` embeds `view/frontend/dist` at compile time via `include_dir!`. Whenever you edit Svelte/CSS/JS files under `view/frontend/src/`, rebuild the bundle before running `cargo test -p epistia-view`:

```bash
npm --prefix view/frontend ci
npm --prefix view/frontend run build
cargo test -p epistia-view
```

## Architectural Guidelines

1. **Backend-agnostic traits:** Never leak SQLite (`rusqlite`) types into `GraphStore`, `AppStore`, or public DTOs (`epistia/src/model.rs`, `epistia/src/app/model.rs`).
2. **Graph purity:** Pure application state (`app_documents`, `app_threads`, `app_messages`, `app_audit_events`) and soft-deleted nodes (`deleted_at IS NOT NULL`) must never leak into `recall`, `query_nodes` (default filter), `expand`, `epistia-ask`, or the Explore graph canvas.
3. **Honest epistemic uncertainty:** Never fabricate certainty when evidence is missing, conflicting, or below margin. Preserve `open_world_unproven`, `uncertain`, and `conflicting` outcomes honestly.
4. **Documentation in sync:** Update `GUIDE.md`, `README.md`, and the relevant module `README.md` whenever user- or agent-facing capabilities change.
5. **No secrets or private endpoints:** Never commit API keys, `.db` files, or private LAN IP addresses. Use `${ENV_VAR}` references in config examples and `127.0.0.1` / RFC 5737 (`192.0.2.x`) in tests.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
