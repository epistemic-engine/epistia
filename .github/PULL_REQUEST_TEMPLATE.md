## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation / examples
- [ ] Refactor / maintenance

## Verification Checklist

- [ ] `cargo test --workspace` passes locally
- [ ] If touching `GraphStore` / `AppStore` or SQL: checked PostgreSQL parity (`cargo check --workspace --all-targets --features epistia/postgres,epistia-view/postgres,epistia-mcp/postgres`)
- [ ] If changing user- or agent-facing capabilities: updated `README.md` / `GUIDE.md` / `docs/`
- [ ] No secrets, API keys, or private environment paths included
