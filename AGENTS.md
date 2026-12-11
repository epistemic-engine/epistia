# Epistia Repository Rules

## Git Branching Policy (`develop` vs. `main`)

- **Always use the `develop` branch** for all regular development work, commits, and pushes (`git push origin develop`).
- **Reserve `main` exclusively for releases.** NEVER commit directly to `main` and NEVER push unrequested changes to `main`.
- **Creating a release:** Only when the user explicitly asks to create a release, merge `develop` into `main` (e.g., verify tests are green, merge `develop` → `main`, optionally tag if requested, push `main`, and switch back to `develop`).
- Before committing, check the active branch (`git branch --show-current`): if on `main` during normal development, switch to `develop` first (creating `develop` from `main` if it does not exist yet).

## Keep Documentation in Sync (`GUIDE.md` & `README.md`)

- **Always update `GUIDE.md`** (and `README.md` + `mcp/src/guide.rs` when user- or agent-facing capabilities change) whenever a new feature, query plan, schema version, ingestion/memory mode, community capability, or prerequisite is added to Epistia.
- Keep `GUIDE.md` concrete and honest about **both** capabilities and prerequisites/limitations (provider requirements, degraded offline behavior, safety guards, and operational pitfalls).
