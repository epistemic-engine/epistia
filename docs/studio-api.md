# Epistia Studio HTTP REST API (`epistia-view`)

Every feature of **Epistia Studio** is backed by a clean JSON HTTP API — making it easy to drive Epistia from Python, TypeScript, Go, or any web backend without writing Rust.

```bash
# Start locally with write/ingest/settings endpoints enabled
epistia-view ./knowledge.db --bind 127.0.0.1 --port 8090 --allow-debug
```

---

## Security Model

- **Localhost by default:** `epistia-view` binds to `127.0.0.1:8090`.
- **Mandatory token for remote binds:** Binding to any non-localhost address requires `--token <TOKEN>` (or `EPISTIA_VIEW_TOKEN`). Clients send `Authorization: Bearer <TOKEN>` (or `?token=<TOKEN>` on initial browser load).
- **Read-only by default:** All mutating endpoints (`POST`/`DELETE` for ingest, review, layers, maintenance, Undo/Redo, Trash restore, and settings) return `403 Forbidden` unless `--allow-debug` is passed.
- **Secret protection:** `GET /api/config` never echoes literal API keys or PostgreSQL passwords back to the browser (`${ENV_VAR}` references are preserved safely).

---

## Endpoint Reference

### Store, Databases & Settings
| Method | Endpoint | Requires `--allow-debug`? | Description |
|---|---|---|---|
| `GET` | `/api/store` | No | Active database metadata, namespaces, providers, profiles, margins |
| `GET` | `/api/databases` | No | List `.db` files in `--db-dir` |
| `POST` | `/api/databases/switch` | Yes | Switch active database (`{"name": "..."}`) |
| `POST` | `/api/databases/create` | Yes | Create new database (`{"name", "namespace", "inherit_providers"}`) |
| `POST` | `/api/profile/switch` | Yes | Switch active provider profile |
| `GET` | `/api/config` | No | Inspect sidecar & `default.yaml` configuration (secrets redacted) |
| `POST` | `/api/config` | Yes | Save `<db>.yaml` or `default.yaml` atomically and hot-reload Epistia |
| `POST` | `/api/config/test` | Yes | Live connection probe + model discovery (`embedder` / `judge` / `llm` / `docling` / `postgres`) |

### Graph, Search, Layers & Ask
| Method | Endpoint | Requires `--allow-debug`? | Description |
|---|---|---|---|
| `GET` | `/api/stats?ns=` | No | Node/edge counts, uncertain counts, open contradictions |
| `GET` | `/api/search?ns=&q=&mode=&kind=&layers=` | No | `text`, `semantic`, or `hybrid` search |
| `GET` | `/api/graph/overview?ns=&limit=&as_of=&layers=` | No | Connected-first graph overview (Cytoscape elements) |
| `GET` | `/api/node/{id}?ns=` | No | Full node detail including structured `props`, sources, and edges |
| `GET` | `/api/node/{id}/neighborhood?ns=&hops=&as_of=&layers=` | No | Bidirectional multi-hop neighborhood |
| `GET/POST` | `/api/layers` | POST: Yes | List or upsert overlay layers |
| `DELETE` | `/api/layers/{name}?ns=` | Yes | Delete a non-base overlay layer |
| `POST` | `/api/ask` | No (Yes for `auto_materialize`) | Execute a natural-language question or structured `plan` (`question`, `plan`, `mode`, `as_of`, `layers`, `margin`, `include_source_spans`, `surface_unmaterialized`, opt-in `auto_materialize`, `narrate`) |
| `POST` | `/api/materialize` | Yes | Surgically materialize selected source `node_ids` into `target_layer` (`epistia-ingest::materialize_nodes`) |
| `POST` | `/api/explain` | No | Explain why a decision, edge, or node is uncertain |
| `GET` | `/api/decisions`, `/api/decisions/{id}` | No | Inspect archived judge decisions |
| `POST` | `/api/replay` | No | Non-mutating replay of an archived judge decision |

### Isolated App State & Trash
| Method | Endpoint | Requires `--allow-debug`? | Description |
|---|---|---|---|
| `GET` | `/api/app/overview?ns=` | No | Document kinds/counts, chat threads, `AuditSummary`, `deleted_count` |
| `GET` | `/api/app/documents?ns=&kind=&limit=&offset=` | No | List structured app documents (`app_documents`) |
| `GET` | `/api/app/messages?ns=&thread_key=&limit=&offset=` | No | List ordered messages in a chat thread (`app_messages`) |
| `GET` | `/api/app/audit?ns=&scope=&origin=&limit=&offset=` | No | Filterable audit timeline + Undo/Redo availability |
| `GET` | `/api/app/audit/markdown?ns=&scope=` | No | Export audit trail as Markdown |
| `GET` | `/api/app/deleted?ns=&limit=&offset=` | No | List soft-deleted nodes in Trash |
| `POST` | `/api/app/undo`, `/api/app/redo` | Yes | Execute atomic graph Undo or Redo (`{"ns", "actor"}`) |
| `POST` | `/api/app/deleted/{id}/restore` | Yes | Restore a soft-deleted node (reports note if old slug conflicted) |

### Ingest & Maintenance
| Method | Endpoint | Requires `--allow-debug`? | Description |
|---|---|---|---|
| `GET` | `/api/ingest/status`, `/api/ingest/jobs` | No | Ingest provider readiness & background job progress |
| `POST` | `/api/ingest/upload`, `/api/ingest/url`, `/api/ingest/text` | Yes | Ingest PDF/DOCX/HTML/MD or structured CSV/TSV/JSON/XML (auto-routed to `ingest_structured`), web URLs, or Markdown into a target layer |
| `GET` | `/api/maintenance/health`, `/api/maintenance/contradictions` | No | Graph health diagnostics & open contradictions |
| `POST` | `/api/maintenance/contradictions/{id}/resolve` | Yes | Resolve or dismiss a contradiction |
| `POST` | `/api/maintenance/build-summaries` | Yes | Build or incrementally refresh the verified 2-level Louvain `summaries` layer |
| `POST` | `/api/maintenance/entail-pending`, `/api/maintenance/link-variants`, `/api/maintenance/cluster-relations` | Yes | Batch edge verification, entity variant linking, and relation clustering |
