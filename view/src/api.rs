//! Axum handlers — thin wrappers over the service layer (VD7: the same
//! service functions back the standalone binary, the embedded router and
//! the future Tauri shell).

use std::path::{Path as FsPath, PathBuf};
use std::sync::{Arc, RwLock};

use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use epistia::{Epistia, LayerMeta};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ingest::{IngestManager, IngestRequestOpts, UploadedFile};
use crate::service;
use crate::studio::{
    self, AskRequest, BuildSummariesReq, ClusterRelationsReq, EntailPendingReq, LinkVariantsReq,
    ResolveContradictionReq,
};

#[derive(Clone)]
pub struct AppState {
    pub epistia: Arc<RwLock<Arc<Epistia>>>,
    pub token: Option<String>,
    pub allow_debug: bool,
    pub core_path: Arc<RwLock<Option<PathBuf>>>,
    pub db_dir: Option<PathBuf>,
    pub ingest: IngestManager,
}

impl AppState {
    pub fn epistia(&self) -> Arc<Epistia> {
        self.epistia.read().expect("epistia lock").clone()
    }

    pub fn core_path(&self) -> Option<PathBuf> {
        self.core_path.read().expect("core_path lock").clone()
    }

    pub fn active_db_name(&self) -> Option<String> {
        self.core_path().and_then(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .map(String::from)
        })
    }

    pub fn swap_active(&self, new_epistia: Arc<Epistia>, new_path: PathBuf) {
        *self.epistia.write().expect("epistia write lock") = new_epistia;
        *self.core_path.write().expect("core_path write lock") = Some(new_path);
    }
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/api/store", get(store))
        .route("/api/databases", get(databases_list))
        .route("/api/databases/switch", post(databases_switch))
        .route("/api/databases/create", post(databases_create))
        .route("/api/profile/switch", post(profile_switch))
        .route("/api/ask", post(ask_studio))
        .route("/api/materialize", post(materialize_studio))
        .route("/api/explain", post(explain_score))
        .route("/api/maintenance/health", get(maintenance_health))
        .route("/api/maintenance/contradictions", get(maintenance_contradictions))
        .route(
            "/api/maintenance/contradictions/{id}/resolve",
            post(maintenance_resolve_contradiction),
        )
        .route("/api/maintenance/link-variants", post(maintenance_link_variants))
        .route("/api/maintenance/cluster-relations", post(maintenance_cluster_relations))
        .route("/api/maintenance/entail-pending", post(maintenance_entail_pending))
        .route("/api/maintenance/build-summaries", post(maintenance_build_summaries))
        .route("/api/caps", get(caps))
        .route("/api/search", get(search))
        .route("/api/graph/overview", get(graph_overview))
        .route("/api/node/{id}", get(node))
        .route("/api/node/{id}/neighborhood", get(neighborhood))
        .route("/api/relations", get(relations))
        .route("/api/stats", get(stats))
        .route("/api/decisions", get(decisions))
        .route("/api/decisions/{id}", get(decision))
        .route("/api/replay", post(replay))
        .route("/api/reason", post(reason))
        .route("/api/review", get(review))
        .route("/api/manage/report", get(manage_report))
        .route("/api/tags", get(tags_list))
        .route("/api/tags/{id}", get(tag_members))
        .route("/api/tags/suggest", get(tags_suggest))
        .route("/api/layers", get(layers_list).post(layers_upsert))
        .route("/api/layers/import", post(layers_import))
        .route("/api/layers/{name}", delete(layers_delete))
        .route("/api/ingest/status", get(ingest_status))
        .route("/api/ingest/jobs", get(ingest_jobs))
        .route("/api/ingest/jobs/{id}", get(ingest_job_detail))
        .route(
            "/api/ingest/upload",
            post(ingest_upload).layer(DefaultBodyLimit::max(100 * 1024 * 1024)),
        )
        .route("/api/ingest/url", post(ingest_url))
        .route("/api/ingest/text", post(ingest_text))
        .route("/api/debug/edge/{id}/status", post(edge_status))
        .route("/api/debug/entail", post(entail))
        .route("/api/debug/unmerge", post(unmerge))
        .route("/api/app/overview", get(app_overview))
        .route("/api/app/documents", get(app_documents))
        .route("/api/app/messages", get(app_messages))
        .route("/api/app/audit", get(app_audit))
        .route("/api/app/audit/markdown", get(app_audit_markdown))
        .route("/api/app/deleted", get(app_deleted))
        .route("/api/app/undo", post(app_undo))
        .route("/api/app/redo", post(app_redo))
        .route("/api/app/deleted/{id}/restore", post(app_restore_node))
        .route("/api/config", get(config_get).post(config_save))
        .route("/api/config/test", post(config_test))
}

/// Typed errors → HTTP (the core's error discipline, surfaced).
struct ApiError(epistia::Error);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            epistia::Error::NoEmbedder | epistia::Error::NoJudge => StatusCode::BAD_REQUEST,
            epistia::Error::QuantifiedClaim { .. } => StatusCode::BAD_REQUEST,
            epistia::Error::StateTooLarge { .. }
            | epistia::Error::TooManyOptions { .. }
            | epistia::Error::TooFewOptions { .. }
            | epistia::Error::TooManyQuestions { .. } => StatusCode::BAD_REQUEST,
            epistia::Error::Other(msg) if msg.contains("not found") => StatusCode::NOT_FOUND,
            epistia::Error::Other(msg) if msg.contains("invalid") || msg.contains("timestamp") => {
                StatusCode::BAD_REQUEST
            }
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(json!({ "error": self.0.to_string() }))).into_response()
    }
}

impl From<epistia::Error> for ApiError {
    fn from(e: epistia::Error) -> Self {
        Self(e)
    }
}

/// Heap-boxed Axum error response keeping `Result<_, ApiResponseErr>` small on the stack.
struct ApiResponseErr(Box<Response>);

impl IntoResponse for ApiResponseErr {
    fn into_response(self) -> Response {
        *self.0
    }
}

impl From<Response> for ApiResponseErr {
    fn from(r: Response) -> Self {
        Self(Box::new(r))
    }
}

impl From<ApiError> for ApiResponseErr {
    fn from(e: ApiError) -> Self {
        Self(Box::new(e.into_response()))
    }
}

impl From<epistia::Error> for ApiResponseErr {
    fn from(e: epistia::Error) -> Self {
        Self(Box::new(ApiError(e).into_response()))
    }
}

type ApiResult = Result<Json<serde_json::Value>, ApiError>;

#[derive(Deserialize)]
struct NsQuery {
    ns: Option<String>,
}

async fn build_store_payload(s: &AppState) -> Value {
    let c = s.epistia();
    let mut v = service::store_info(&c).await;
    v["allow_debug"] = json!(s.allow_debug);
    v["active_db"] = json!(s.active_db_name());
    v["active_path"] = json!(s.core_path().map(|p| p.display().to_string()));
    v["db_dir"] = json!(s.db_dir.as_ref().map(|p| p.display().to_string()));
    v["default_namespace"] = json!(c.namespace());
    v
}

async fn store(State(s): State<AppState>) -> ApiResult {
    Ok(Json(build_store_payload(&s).await))
}

async fn caps(State(s): State<AppState>) -> ApiResult {
    let c = s.epistia();
    match c.judge_provider() {
        Some(j) => {
            let caps = j.caps().await?;
            Ok(Json(json!({
                "max_choice": caps.max_choice, "min_choice": caps.min_choice,
                "max_score": caps.max_score, "min_score": caps.min_score,
                "max_state_bytes": caps.max_state_bytes, "max_batch": caps.max_batch,
                "max_questions": caps.max_questions,
            })))
        }
        None => Ok(Json(json!({"error": "no judge configured"}))),
    }
}

fn parse_csv_layers(raw: Option<&str>) -> Option<Vec<String>> {
    let list: Vec<String> = raw?
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if list.is_empty() {
        None
    } else {
        Some(list)
    }
}

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
    ns: Option<String>,
    #[serde(default = "default_mode")]
    mode: String,
    kind: Option<String>,
    #[serde(default = "default_limit")]
    limit: usize,
    layers: Option<String>,
}

fn default_mode() -> String {
    "text".to_string()
}
fn default_limit() -> usize {
    25
}

async fn search(State(s): State<AppState>, Query(p): Query<SearchQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    let limit = p.limit.clamp(1, 255);
    let layers = parse_csv_layers(p.layers.as_deref());
    Ok(Json(
        service::search_filtered(&c, &ns, &p.q, &p.mode, p.kind.as_deref(), limit, layers).await?,
    ))
}

async fn node(State(s): State<AppState>, Path(id): Path<String>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(service::node_detail(&c, &ns, &id).await?))
}

#[derive(Deserialize)]
struct OverviewQuery {
    ns: Option<String>,
    #[serde(default = "default_overview_limit")]
    limit: usize,
    #[serde(default)]
    proposed: bool,
    tentative: Option<bool>,
    #[serde(default)]
    superseded: bool,
    as_of: Option<String>,
    layers: Option<String>,
}

fn default_overview_limit() -> usize {
    160
}

async fn graph_overview(State(s): State<AppState>, Query(p): Query<OverviewQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    let layers = parse_csv_layers(p.layers.as_deref());
    Ok(Json(
        service::graph_overview_filtered(
            &c,
            &ns,
            p.limit.clamp(10, 500),
            p.proposed,
            p.tentative,
            p.superseded,
            p.as_of.as_deref(),
            layers.as_deref(),
        )
        .await?,
    ))
}

#[derive(Deserialize)]
struct NeighborhoodQuery {
    ns: Option<String>,
    #[serde(default = "default_hops")]
    hops: u8,
    /// Comma-separated relation ids (the two-step relation filter, §7).
    via: Option<String>,
    #[serde(default)]
    inverses: bool,
    #[serde(default)]
    proposed: bool,
    tentative: Option<bool>,
    #[serde(default)]
    superseded: bool,
    /// Traversal direction for visual exploration: "both" (default), "out", or "in".
    #[serde(default = "default_direction")]
    direction: String,
    as_of: Option<String>,
    layers: Option<String>,
}

fn default_hops() -> u8 {
    2
}

fn default_direction() -> String {
    "both".to_string()
}

async fn neighborhood(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Query(p): Query<NeighborhoodQuery>,
) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    let via = p
        .via
        .as_deref()
        .map(|v| v.split(',').filter(|s| !s.is_empty()).map(String::from).collect::<Vec<_>>());
    let layers = parse_csv_layers(p.layers.as_deref());
    Ok(Json(
        service::neighborhood_filtered(
            &c,
            &ns,
            &id,
            p.hops.clamp(1, 5),
            via,
            p.inverses,
            p.proposed,
            p.tentative,
            p.superseded,
            &p.direction,
            p.as_of.as_deref(),
            layers.as_deref(),
        )
        .await?,
    ))
}

// -- Overlay layers CRUD & external import -----------------------------------

async fn layers_list(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    let layers = c.store().list_layers(&ns).await?;
    Ok(Json(json!({ "namespace": ns, "layers": layers })))
}

#[derive(Deserialize)]
struct UpsertLayerBody {
    ns: Option<String>,
    name: String,
    label: Option<String>,
    color: Option<String>,
    description: Option<String>,
    #[serde(default)]
    readonly: bool,
    source_ref: Option<String>,
    #[serde(default)]
    sort_order: i64,
}

async fn layers_upsert(
    State(s): State<AppState>,
    Json(body): Json<UpsertLayerBody>,
) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, body.ns.as_deref()).await;
    let meta = LayerMeta {
        name: body.name,
        label: body.label,
        color: body.color,
        description: body.description,
        readonly: body.readonly,
        source_ref: body.source_ref,
        sort_order: body.sort_order,
    };
    c.store().upsert_layer(&ns, meta).await?;
    let layers = c.store().list_layers(&ns).await?;
    Ok(Json(json!({ "namespace": ns, "layers": layers })))
}

async fn layers_delete(
    State(s): State<AppState>,
    Path(name): Path<String>,
    Query(p): Query<NsQuery>,
) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    let (nodes_deleted, edges_deleted) = c.store().delete_layer(&ns, &name).await?;
    let layers = c.store().list_layers(&ns).await?;
    Ok(Json(json!({
        "namespace": ns,
        "deleted": name,
        "nodes_deleted": nodes_deleted,
        "edges_deleted": edges_deleted,
        "layers": layers,
    })))
}

#[derive(Deserialize)]
struct ImportLayerBody {
    ns: Option<String>,
    name: String,
    source_db: String,
    #[serde(default = "default_import_ns")]
    source_namespace: String,
    source_layers: Option<Vec<String>>,
    #[serde(default = "default_import_readonly")]
    readonly: bool,
}

fn default_import_ns() -> String {
    "default".to_string()
}

fn default_import_readonly() -> bool {
    true
}

async fn layers_import(
    State(s): State<AppState>,
    Json(body): Json<ImportLayerBody>,
) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, body.ns.as_deref()).await;
    let scoped = c.with_namespace(&ns);
    let report = scoped
        .import_layer_from_sqlite(
            &body.source_db,
            &body.source_namespace,
            body.source_layers.as_deref(),
            &body.name,
            body.readonly,
        )
        .await?;
    let layers = c.store().list_layers(&ns).await?;
    Ok(Json(json!({
        "namespace": ns,
        "report": report,
        "layers": layers,
    })))
}

async fn relations(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(service::relations(&c, &ns).await?))
}

async fn stats(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(service::stats(&c, &ns).await))
}

// -- Multi-DB switcher & New Graph creation ----------------------------------

fn validate_db_name(raw: &str) -> Result<String, ApiResponseErr> {
    let name = raw.trim().strip_suffix(".db").unwrap_or(raw.trim());
    let valid = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && !name.ends_with(".manage");
    if !valid {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "graph name must be 1–64 characters of letters, digits, '-' or '_'"})),
        )
            .into_response().into());
    }
    Ok(name.to_string())
}

fn list_db_entries(dir: &FsPath, active_path: Option<&FsPath>) -> Vec<Value> {
    let active_canon = active_path.and_then(|p| std::fs::canonicalize(p).ok());
    let mut entries = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return entries;
    };
    let mut paths: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("db")
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .ends_with(".manage.db")
        })
        .collect();
    paths.sort();

    for p in paths {
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let size_bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        let sidecar_yaml = PathBuf::from(format!("{}.yaml", p.display()));
        let sidecar_toml = PathBuf::from(format!("{}.toml", p.display()));
        let has_sidecar = sidecar_yaml.is_file() || sidecar_toml.is_file();
        let is_active = match (&active_canon, std::fs::canonicalize(&p).ok()) {
            (Some(a), Some(b)) => a == &b,
            _ => active_path.is_some_and(|a| a == p),
        };
        entries.push(json!({
            "name": stem,
            "path": p.display().to_string(),
            "size_bytes": size_bytes,
            "has_sidecar": has_sidecar,
            "active": is_active,
        }));
    }
    entries
}

fn databases_payload(s: &AppState) -> Value {
    let active_path = s.core_path();
    let dbs = match &s.db_dir {
        Some(dir) => list_db_entries(dir, active_path.as_deref()),
        None => Vec::new(),
    };
    json!({
        "db_dir": s.db_dir.as_ref().map(|p| p.display().to_string()),
        "active_db": s.active_db_name(),
        "active_path": active_path.as_ref().map(|p| p.display().to_string()),
        "can_switch": s.db_dir.is_some(),
        "can_create": s.db_dir.is_some() && s.allow_debug,
        "databases": dbs,
    })
}

async fn databases_list(State(s): State<AppState>) -> ApiResult {
    Ok(Json(databases_payload(&s)))
}

#[derive(Deserialize)]
struct SwitchDbBody {
    name: String,
}

async fn databases_switch(
    State(s): State<AppState>,
    Json(b): Json<SwitchDbBody>,
) -> Result<Json<Value>, ApiResponseErr> {
    let Some(dir) = &s.db_dir else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "multi-DB switching unavailable (no db directory configured)"})),
        )
            .into_response().into());
    };
    let name = validate_db_name(&b.name)?;
    let target = dir.join(format!("{name}.db"));
    if !target.is_file() {
        return Err((
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("graph '{name}' not found in {}", dir.display())})),
        )
            .into_response().into());
    }
    let new_epistia = Epistia::builder()
        .sqlite(&target)
        .build()
        .await
        .map_err(ApiError)?;
    s.swap_active(Arc::new(new_epistia), target);

    let mut payload = databases_payload(&s);
    payload["store"] = build_store_payload(&s).await;
    Ok(Json(payload))
}

#[derive(Deserialize)]
struct CreateDbBody {
    name: String,
    namespace: Option<String>,
    #[serde(default = "default_true_flag")]
    inherit_providers: bool,
}

fn default_true_flag() -> bool {
    true
}

async fn databases_create(
    State(s): State<AppState>,
    Json(b): Json<CreateDbBody>,
) -> Result<(StatusCode, Json<Value>), ApiResponseErr> {
    require_debug(&s)?;
    let Some(dir) = &s.db_dir else {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "cannot create new graph without a db directory"})),
        )
            .into_response().into());
    };
    std::fs::create_dir_all(dir).map_err(|e| {
        (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": format!("create db_dir: {e}")}))).into_response()
    })?;

    let name = validate_db_name(&b.name)?;
    let target = dir.join(format!("{name}.db"));
    if target.exists() {
        return Err((
            StatusCode::CONFLICT,
            Json(json!({"error": format!("graph '{name}' already exists")})),
        )
            .into_response().into());
    }

    // Inherit active provider sidecar if no shared default.yaml/toml exists in db_dir.
    if b.inherit_providers && !dir.join("default.yaml").is_file() && !dir.join("default.toml").is_file() {
        if let Some(active) = s.core_path() {
            for ext in ["yaml", "toml"] {
                let src_sidecar = PathBuf::from(format!("{}.{ext}", active.display()));
                if src_sidecar.is_file() {
                    let dst_sidecar = PathBuf::from(format!("{}.{ext}", target.display()));
                    if !dst_sidecar.exists() {
                        let _ = std::fs::copy(&src_sidecar, &dst_sidecar);
                    }
                    break;
                }
            }
        }
    }

    let ns = b
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .unwrap_or("default")
        .to_string();

    let new_epistia = Epistia::builder()
        .sqlite(&target)
        .namespace(&ns)
        .build()
        .await
        .map_err(ApiError)?;
    s.swap_active(Arc::new(new_epistia), target);

    let mut payload = databases_payload(&s);
    payload["namespace"] = json!(ns);
    payload["store"] = build_store_payload(&s).await;
    Ok((StatusCode::CREATED, Json(payload)))
}

// -- V2: decision inspector + reason inspector -------------------------------

#[derive(Deserialize)]
struct DecisionsQuery {
    ns: Option<String>,
    qtype: Option<String>,
    #[serde(default = "default_dec_limit")]
    limit: usize,
}

fn default_dec_limit() -> usize {
    50
}

async fn decisions(State(s): State<AppState>, Query(p): Query<DecisionsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::decisions_list(&c, &ns, p.qtype.as_deref(), p.limit).await,
    ))
}

#[derive(Deserialize)]
struct MarginQuery {
    #[serde(default = "default_margin")]
    margin: f32,
}

fn default_margin() -> f32 {
    0.20
}

async fn decision(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Query(p): Query<MarginQuery>,
) -> ApiResult {
    let c = s.epistia();
    Ok(Json(service::decision_detail(&c, &id, p.margin).await?))
}

#[derive(Deserialize)]
struct ReplayBody {
    decision_id: String,
    #[serde(default = "default_margin")]
    margin: f32,
}

async fn replay(State(s): State<AppState>, Json(b): Json<ReplayBody>) -> ApiResult {
    let c = s.epistia();
    Ok(Json(service::replay(&c, &b.decision_id, b.margin).await?))
}

#[derive(Deserialize)]
struct ReasonBody {
    query: String,
    ns: Option<String>,
    #[serde(default = "default_funnel")]
    funnel: usize,
    #[serde(default = "default_hops")]
    hops: u8,
    #[serde(default = "default_margin")]
    margin: f32,
}

fn default_funnel() -> usize {
    25
}

async fn reason(State(s): State<AppState>, Json(b): Json<ReasonBody>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, b.ns.as_deref()).await;
    Ok(Json(
        service::reason_inspect(
            &c,
            &ns,
            &b.query,
            b.funnel.clamp(1, 255),
            b.hops.clamp(1, 5),
            b.margin,
        )
        .await?,
    ))
}

// -- V3: review queue + debug actions (VD3: core API only, opt-in) -----------

fn require_debug(s: &AppState) -> Result<(), ApiResponseErr> {
    if s.allow_debug {
        Ok(())
    } else {
        Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "debug mode disabled — start with --allow-debug (VD3); all debug writes go through the core API"})),
        )
            .into_response().into())
    }
}

#[derive(Deserialize)]
struct ReviewQuery {
    ns: Option<String>,
    #[serde(default = "default_margin")]
    margin: f32,
}

async fn review(State(s): State<AppState>, Query(p): Query<ReviewQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(service::review_queue(&c, &ns, p.margin).await))
}

async fn manage_report(State(s): State<AppState>) -> ApiResult {
    match s.core_path() {
        Some(p) => match epistia_manage::latest_report(&p) {
            Some(r) => Ok(Json(serde_json::to_value(r).unwrap_or(Value::Null))),
            None => Ok(Json(
                json!({"error": "no manage report yet — run: epistia-manage <db> --mode report"}),
            )),
        },
        None => Ok(Json(json!({"error": "core path not configured"}))),
    }
}

async fn tags_list(State(s): State<AppState>) -> ApiResult {
    match s.core_path() {
        Some(p) => Ok(Json(
            serde_json::to_value(
                epistia_manage::tags::list_tags(&p)
                    .await
                    .map_err(|e| ApiError(epistia::Error::Other(e)))?,
            )
            .unwrap_or(Value::Null),
        )),
        None => Ok(Json(json!({"error": "core path not configured"}))),
    }
}

async fn tag_members(State(s): State<AppState>, Path(id): Path<String>) -> ApiResult {
    match s.core_path() {
        Some(p) => Ok(Json(
            serde_json::to_value(
                epistia_manage::tags::tag_members(&p, &id)
                    .map_err(|e| ApiError(epistia::Error::Other(e)))?,
            )
            .unwrap_or(Value::Null),
        )),
        None => Ok(Json(json!({"error": "core path not configured"}))),
    }
}

#[derive(Deserialize)]
struct SuggestQuery {
    q: String,
}

async fn tags_suggest(State(s): State<AppState>, Query(p): Query<SuggestQuery>) -> ApiResult {
    let c = s.epistia();
    let e = c.embedder().ok_or(ApiError(epistia::Error::NoEmbedder))?;
    let v = e.embed(&[p.q]).await.map_err(ApiError)?;
    let sug = c.store().action_suggestions(&v[0], 5).await;
    Ok(Json(json!({"suggestions": sug.iter().map(|(tags, score)| json!({"tags": tags, "score": score})).collect::<Vec<_>>()})))
}

#[derive(Deserialize)]
struct EdgeStatusBody {
    ns: Option<String>,
    status: String,
}

async fn edge_status(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Json(b): Json<EdgeStatusBody>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    if !matches!(b.status.as_str(), "proposed" | "tentative" | "confirmed" | "rejected") {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "status must be proposed|tentative|confirmed|rejected"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, b.ns.as_deref()).await;
    let ok = c
        .store()
        .set_edge_status(&ns, &id, &b.status)
        .await
        .map_err(ApiError)?;
    Ok(Json(json!({"edge": id, "status": b.status, "updated": ok})))
}

#[derive(Deserialize)]
struct EntailBody {
    ns: Option<String>,
    edge_ids: Vec<String>,
    #[serde(default = "default_margin")]
    margin: f32,
}

async fn entail(State(s): State<AppState>, Json(b): Json<EntailBody>) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let j = c
        .judge_provider()
        .ok_or_else(|| ApiError(epistia::Error::NoJudge))?;
    let ns = service::resolve_ns(&c, b.ns.as_deref()).await;
    let results = epistia::reason::entail_selection(
        c.store(),
        j.as_ref(),
        &ns,
        &b.edge_ids,
        &epistia::ReasonOpts {
            margin: b.margin,
            ..Default::default()
        },
    )
    .await
    .map_err(ApiError)?;
    Ok(Json(json!({"results": results.iter().map(|r| json!({
        "edge_id": r.edge_id,
        "status": r.status.as_str(),
        "probability": r.answer.probability,
        "gate": match r.answer.gate { epistia::Gate::Accepted => "accepted", epistia::Gate::BelowMargin => "below_margin" },
    })).collect::<Vec<_>>()})))
}

#[derive(Deserialize)]
struct UnmergeBody {
    ns: Option<String>,
    alias_id: String,
}

async fn unmerge(State(s): State<AppState>, Json(b): Json<UnmergeBody>) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, b.ns.as_deref()).await;
    let removed = c.store().remove_alias(&ns, &b.alias_id).await.map_err(ApiError)?;
    Ok(Json(json!({"alias_id": b.alias_id, "removed": removed})))
}

// -- Epistia Studio Phase 2: Ingest Studio -----------------------------------

async fn ingest_status(State(s): State<AppState>) -> ApiResult {
    let c = s.epistia();
    let cp = s.core_path();
    Ok(Json(
        s.ingest.status(&c, cp.as_deref(), s.allow_debug).await,
    ))
}

async fn ingest_jobs(State(s): State<AppState>) -> ApiResult {
    Ok(Json(json!({ "jobs": s.ingest.list() })))
}

async fn ingest_job_detail(
    State(s): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiResponseErr> {
    match s.ingest.get(&id) {
        Some(job) => Ok(Json(serde_json::to_value(job).unwrap_or(Value::Null))),
        None => Err((
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("ingest job {id} not found")})),
        )
            .into_response().into()),
    }
}

fn parse_bool_field(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

async fn ingest_upload(
    State(s): State<AppState>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<Value>), ApiResponseErr> {
    require_debug(&s)?;

    let mut opts = IngestRequestOpts::default();
    let mut files: Vec<UploadedFile> = Vec::new();

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("multipart parse: {e}")})),
        )
            .into_response()
    })? {
        let name = field.name().unwrap_or("").to_string();
        if let Some(fname) = field.file_name().map(String::from) {
            let ct = field.content_type().map(String::from);
            let bytes = field.bytes().await.map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": format!("read upload {fname}: {e}")})),
                )
                    .into_response()
            })?;
            if !bytes.is_empty() {
                files.push(UploadedFile {
                    filename: fname,
                    content_type: ct,
                    bytes: bytes.to_vec(),
                });
            }
        } else {
            let val = field.text().await.unwrap_or_default();
            match name.as_str() {
                "ns" => {
                    let t = val.trim();
                    if !t.is_empty() {
                        opts.ns = Some(t.to_string());
                    }
                }
                "layer" => {
                    let t = val.trim();
                    if !t.is_empty() {
                        opts.layer = Some(t.to_string());
                    }
                }
                "title" => {
                    let t = val.trim();
                    if !t.is_empty() {
                        opts.title = Some(t.to_string());
                    }
                }
                "reference_date" => {
                    let t = val.trim();
                    if !t.is_empty() {
                        opts.reference_date = Some(t.to_string());
                    }
                }
                "max_unit_chars" => {
                    if let Ok(n) = val.trim().parse::<usize>() {
                        opts.max_unit_chars = n;
                    }
                }
                "concurrency" => {
                    if let Ok(n) = val.trim().parse::<usize>() {
                        opts.concurrency = n;
                    }
                }
                "entail_concurrency" => {
                    if let Ok(n) = val.trim().parse::<usize>() {
                        opts.entail_concurrency = n;
                    }
                }
                "entail" => opts.entail = parse_bool_field(&val),
                "semantic_chunking" => opts.semantic_chunking = parse_bool_field(&val),
                "check_contradictions" => opts.check_contradictions = parse_bool_field(&val),
                "link_variants" => opts.link_variants = parse_bool_field(&val),
                "force" => opts.force = parse_bool_field(&val),
                "update_existing" => opts.update_existing = parse_bool_field(&val),
                _ => {}
            }
        }
    }

    if files.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "no non-empty file uploaded"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, opts.ns.as_deref()).await;
    let job_id = s
        .ingest
        .spawn_files(c, s.core_path(), ns.clone(), files, opts);
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({ "job_id": job_id, "namespace": ns, "status": "queued" })),
    ))
}

#[derive(Deserialize)]
struct IngestUrlBody {
    url: String,
    #[serde(flatten)]
    opts: IngestRequestOpts,
}

async fn ingest_url(
    State(s): State<AppState>,
    Json(b): Json<IngestUrlBody>,
) -> Result<(StatusCode, Json<Value>), ApiResponseErr> {
    require_debug(&s)?;
    let url = b.url.trim().to_string();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "url must start with http:// or https://"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, b.opts.ns.as_deref()).await;
    let job_id = s.ingest.spawn_url(c, s.core_path(), ns.clone(), url, b.opts);
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({ "job_id": job_id, "namespace": ns, "status": "queued" })),
    ))
}

#[derive(Deserialize)]
struct IngestTextBody {
    title: String,
    markdown: String,
    uri: Option<String>,
    #[serde(flatten)]
    opts: IngestRequestOpts,
}

async fn ingest_text(
    State(s): State<AppState>,
    Json(b): Json<IngestTextBody>,
) -> Result<(StatusCode, Json<Value>), ApiResponseErr> {
    require_debug(&s)?;
    if b.markdown.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "markdown content must not be empty"})),
        )
            .into_response().into());
    }
    let title = if b.title.trim().is_empty() {
        "Untitled Note".to_string()
    } else {
        b.title.trim().to_string()
    };
    let uri = b
        .uri
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| format!("studio://note/{}", uuid::Uuid::now_v7()));
    let c = s.epistia();
    let ns = service::resolve_ns(&c, b.opts.ns.as_deref()).await;
    let job_id = s
        .ingest
        .spawn_text(c, s.core_path(), ns.clone(), title, uri, b.markdown, b.opts);
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({ "job_id": job_id, "namespace": ns, "status": "queued" })),
    ))
}

// -- Epistia Studio Phase 3: Ask, Maintenance & Live Profile Switcher ---------

#[derive(Deserialize)]
struct ProfileSwitchBody {
    profile: String,
}

async fn profile_switch(
    State(s): State<AppState>,
    Json(b): Json<ProfileSwitchBody>,
) -> Result<Json<Value>, ApiResponseErr> {
    let target_profile = b.profile.trim().to_string();
    if target_profile.is_empty() {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": "profile name must not be empty"}))).into_response().into());
    }
    let Some(path) = s.core_path() else {
        return Err((StatusCode::BAD_REQUEST, Json(json!({"error": "cannot switch profile on in-memory store"}))).into_response().into());
    };
    let cur = s.epistia();
    let avail = cur.available_profiles();
    if !avail.is_empty() && !avail.iter().any(|p| p == &target_profile) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("unknown profile '{target_profile}' (available: {})", avail.join(", "))})),
        )
            .into_response().into());
    }
    let cur_ns = cur.namespace().to_string();
    let new_epistia = Epistia::builder()
        .sqlite(&path)
        .namespace(&cur_ns)
        .profile(&target_profile)
        .build()
        .await
        .map_err(ApiError)?;
    s.swap_active(Arc::new(new_epistia), path);
    Ok(Json(build_store_payload(&s).await))
}

async fn ask_studio(
    State(s): State<AppState>,
    Json(req): Json<AskRequest>,
) -> Result<Json<Value>, ApiResponseErr> {
    if req.auto_materialize && !s.allow_debug {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "auto_materialize requires --allow-debug"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let cp = s.core_path();
    let out = studio::run_ask(&c, cp.as_deref(), &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn materialize_studio(
    State(s): State<AppState>,
    Json(req): Json<studio::MaterializeRequest>,
) -> Result<Json<Value>, ApiResponseErr> {
    if !s.allow_debug {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "materialize requires --allow-debug"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let cp = s.core_path();
    let out = studio::run_materialize(&c, cp.as_deref(), &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn maintenance_health(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(studio::maintenance_health(&c, &ns).await))
}

async fn maintenance_contradictions(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(studio::list_contradictions(&c, &ns).await))
}

async fn maintenance_resolve_contradiction(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<ResolveContradictionReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let out = studio::resolve_contradiction(&c, &ns, &id, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn maintenance_link_variants(
    State(s): State<AppState>,
    Json(req): Json<LinkVariantsReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    if !req.dry_run {
        require_debug(&s)?;
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let out = studio::run_link_variants(&c, &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn maintenance_cluster_relations(
    State(s): State<AppState>,
    Json(req): Json<ClusterRelationsReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let out = studio::run_cluster_relations(&c, &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn maintenance_entail_pending(
    State(s): State<AppState>,
    Json(req): Json<EntailPendingReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let out = studio::run_entail_pending(&c, &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn maintenance_build_summaries(
    State(s): State<AppState>,
    Json(req): Json<BuildSummariesReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let cp = s.core_path();
    let out = studio::run_build_summaries(&c, cp.as_deref(), &ns, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

#[derive(Deserialize)]
struct ExplainScoreReq {
    ns: Option<String>,
    edge_id: Option<String>,
    decision_id: Option<String>,
    #[serde(default)]
    motivate: bool,
}

async fn explain_score(
    State(s): State<AppState>,
    Json(req): Json<ExplainScoreReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    if req.edge_id.is_none() && req.decision_id.is_none() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "provide edge_id or decision_id"})),
        )
            .into_response().into());
    }
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let mut reasons: Vec<String> = Vec::new();
    let mut edge_info = Value::Null;
    let mut decision_info = Value::Null;
    let mut decision_req_for_llm = Value::Null;

    if let Some(eid) = &req.edge_id {
        let Some(e) = c
            .store()
            .get_edge(&ns, eid)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response())?
        else {
            return Err((StatusCode::NOT_FOUND, Json(json!({"error": format!("edge {eid} not found")}))).into_response().into());
        };
        let nodes = c
            .store()
            .nodes_by_ids(&ns, &[e.src.clone(), e.dst.clone(), e.rel_id.clone()])
            .await
            .unwrap_or_default();
        let lbl = |id: &str| {
            nodes
                .iter()
                .find(|n| n.id.as_deref() == Some(id))
                .map(|n| n.label.clone())
                .unwrap_or_else(|| id.to_string())
        };
        let corr = c
            .store()
            .edge_evidence_for_edges(&ns, std::slice::from_ref(eid))
            .await
            .unwrap_or_default()
            .remove(eid)
            .unwrap_or_default();
        let certainty = epistia::edge_certainty_band(&e.status, e.judge_p, c.min_tentative_p());
        let margin = e.judge_p.map(|p| (p - 0.5).abs());
        if e.status == "proposed" && e.judge_p.is_none() {
            reasons.push("Edge has not yet been judged.".into());
        } else if matches!(e.status.as_str(), "tentative" | "proposed") {
            reasons.push(format!(
                "Edge is in band '{certainty}' (judge_p={:.3}, margin={:.3} < gate {:.2}).",
                e.judge_p.unwrap_or(0.5),
                margin.unwrap_or(0.0),
                c.default_margin(),
            ));
        }
        if corr.len() >= 2 {
            let ps: Vec<String> = corr
                .iter()
                .filter_map(|r| r.judge_p.map(|p| format!("{p:.3}")))
                .collect();
            reasons.push(format!(
                "Corroborated across {} distinct sources (per-source p=[{}], alpha={:.2} -> effective {:.3}).",
                corr.len(),
                ps.join(", "),
                c.corroboration_alpha(),
                e.judge_p.unwrap_or(0.5),
            ));
        } else if corr.len() == 1 && matches!(e.status.as_str(), "tentative" | "proposed") {
            reasons.push("Only 1 source recorded; a second independent source can boost confidence automatically.".into());
        }
        let ev_val: Value = e
            .evidence
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok())
            .unwrap_or(Value::Null);
        edge_info = json!({
            "id": e.id,
            "triple": format!("{} --[{}]--> {}", lbl(&e.src), lbl(&e.rel_id), lbl(&e.dst)),
            "status": e.status,
            "certainty": certainty,
            "judge_p": e.judge_p,
            "margin": margin,
            "source_count": corr.len(),
            "corroborations": corr,
            "evidence": ev_val,
        });
    }

    if let Some(did) = &req.decision_id {
        if let Ok(Some(rec)) = c.store().get_decision(did).await {
            let req_v: Value = serde_json::from_str(&rec.request).unwrap_or(Value::Null);
            let resp_v: Value = serde_json::from_str(&rec.response).unwrap_or(Value::Null);
            if req.motivate {
                decision_req_for_llm = req_v;
            }
            decision_info = json!({
                "id": rec.id,
                "qtype": rec.qtype,
                "model": rec.model,
                "created_at": rec.created_at,
                "response": resp_v,
            });
        }
    }

    let mut out = json!({
        "namespace": ns,
        "uncertainty_reasons": reasons,
        "edge": edge_info,
        "decision": decision_info,
    });

    if req.motivate {
        let db_path = s.core_path();
        let (llm_cfg, fb_cfg, cooldown) =
            epistia_ask::LlmConfig::load_with_fallback(db_path.as_deref(), c.active_profile());
        match epistia_ask::build_llm(llm_cfg, fb_cfg, cooldown) {
            Ok(llm) => {
                let mut llm_ctx = out.clone();
                if !decision_req_for_llm.is_null() {
                    llm_ctx["logged_decision_request"] = decision_req_for_llm;
                }
                match epistia_ask::motivate_score(llm.as_ref(), &llm_ctx).await {
                    Ok(text) => {
                        out["motivation"] = json!({ "text": text, "model": llm.model() });
                    }
                    Err(e) => {
                        out["motivation_error"] = json!(e);
                    }
                }
            }
            Err(e) => {
                out["motivation_error"] = json!(e);
            }
        }
    }

    Ok(Json(out))
}

// ── Schema v9 App State & Deleted Nodes ("Trash") ─────────────────────────────

#[derive(Deserialize)]
struct AppDocumentsQuery {
    ns: Option<String>,
    kind: String,
    #[serde(default = "default_app_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize)]
struct AppMessagesQuery {
    ns: Option<String>,
    thread_key: String,
    #[serde(default = "default_app_msg_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize)]
struct AppAuditQuery {
    ns: Option<String>,
    scope: Option<String>,
    origin: Option<String>,
    #[serde(default = "default_app_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize)]
struct AppAuditMarkdownQuery {
    ns: Option<String>,
    scope: Option<String>,
}

#[derive(Deserialize)]
struct AppDeletedQuery {
    ns: Option<String>,
    #[serde(default = "default_app_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize)]
struct AppUndoRedoReq {
    ns: Option<String>,
    actor: Option<String>,
}

#[derive(Deserialize)]
struct AppRestoreReq {
    ns: Option<String>,
}

fn default_app_limit() -> usize {
    100
}

fn default_app_msg_limit() -> usize {
    250
}

async fn app_overview(State(s): State<AppState>, Query(p): Query<NsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(service::app_overview(&c, &ns).await?))
}

async fn app_documents(State(s): State<AppState>, Query(p): Query<AppDocumentsQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::app_documents(&c, &ns, &p.kind, p.limit, p.offset).await?,
    ))
}

async fn app_messages(State(s): State<AppState>, Query(p): Query<AppMessagesQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::app_messages(&c, &ns, &p.thread_key, p.limit, p.offset).await?,
    ))
}

async fn app_audit(State(s): State<AppState>, Query(p): Query<AppAuditQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::app_audit(
            &c,
            &ns,
            p.scope.as_deref(),
            p.origin.as_deref(),
            p.limit,
            p.offset,
        )
        .await?,
    ))
}

async fn app_audit_markdown(
    State(s): State<AppState>,
    Query(p): Query<AppAuditMarkdownQuery>,
) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::app_audit_markdown(&c, &ns, p.scope.as_deref()).await?,
    ))
}

async fn app_deleted(State(s): State<AppState>, Query(p): Query<AppDeletedQuery>) -> ApiResult {
    let c = s.epistia();
    let ns = service::resolve_ns(&c, p.ns.as_deref()).await;
    Ok(Json(
        service::app_deleted_nodes(&c, &ns, p.limit, p.offset).await?,
    ))
}

async fn app_undo(
    State(s): State<AppState>,
    Json(req): Json<AppUndoRedoReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let actor = req
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .unwrap_or("studio");
    let out = service::app_undo(&c, &ns, actor)
        .await
        .map_err(|e| ApiError(e).into_response())?;
    Ok(Json(out))
}

async fn app_redo(
    State(s): State<AppState>,
    Json(req): Json<AppUndoRedoReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let actor = req
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .unwrap_or("studio");
    let out = service::app_redo(&c, &ns, actor)
        .await
        .map_err(|e| ApiError(e).into_response())?;
    Ok(Json(out))
}

async fn app_restore_node(
    State(s): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<AppRestoreReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let c = s.epistia();
    let ns = service::resolve_ns(&c, req.ns.as_deref()).await;
    let out = service::app_restore_node(&c, &ns, &id)
        .await
        .map_err(|e| ApiError(e).into_response())?;
    Ok(Json(out))
}

// ── Studio Settings & Server Configuration ────────────────────────────────────

async fn config_get(State(s): State<AppState>) -> ApiResult {
    Ok(Json(crate::config_api::read_config_payload(&s)))
}

async fn config_save(
    State(s): State<AppState>,
    Json(req): Json<crate::config_api::SaveConfigReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    let out = crate::config_api::save_config(&s, req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response())?;
    Ok(Json(out))
}

async fn config_test(
    State(s): State<AppState>,
    Json(req): Json<crate::config_api::TestConnectionReq>,
) -> Result<Json<Value>, ApiResponseErr> {
    require_debug(&s)?;
    Ok(Json(crate::config_api::test_connection(req).await))
}
