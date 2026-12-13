//! Async `GraphStore` trait implementation delegating synchronous `rusqlite` calls onto blocking threads.

use async_trait::async_trait;

use crate::error::Result;
use crate::graph::{self, Decay, ExpandOpts, Subgraph};
use crate::model::{
    BatchOp, BatchReport, CommunityEdge, ContradictionDetail, Decision, DecisionRecord,
    DecisionSummary, Edge, EdgeEvidenceInput, EdgeEvidenceRow, EdgeFilter, EdgeHistoryRow, EdgeRow,
    EdgeStatus, EdgeUpdate, ExistingEdgeMatch, GlobalUsageSummary, Hit, LayerImportReport,
    LayerInfo, LayerMeta, LayerSnapshot, NamespaceStats, Node, NodeAliasRow, NodeFilter,
    NodeMention, NodeSummary, NodeUpdate, NodeVersion, RecallOpts, RelationAliasRow,
    RelationInverseRow, ResolvedEdgeRow, RestoreOutcome, SourceSpan,
};

use super::super::GraphStore;
use super::SqliteStore;

// -- async seam (Q7): sync store on blocking threads -------------------------

#[async_trait]
impl GraphStore for SqliteStore {
    async fn add_node(&self, namespace: &str, node: Node) -> Result<String> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_node(&ns, node)).await?
    }

    async fn add_nodes_with_vectors(
        &self,
        namespace: &str,
        items: Vec<(Node, Option<Vec<f32>>)>,
    ) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_nodes_with_vectors(&ns, items)).await?
    }

    async fn get_node(&self, namespace: &str, id: &str) -> Result<Option<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_node(&ns, &id)).await?
    }

    async fn get_node_by_slug(&self, namespace: &str, slug: &str) -> Result<Option<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let slug = slug.to_string();
        tokio::task::spawn_blocking(move || s.get_node_by_slug(&ns, &slug)).await?
    }

    async fn get_node_at(
        &self,
        namespace: &str,
        id: &str,
        as_of: Option<&str>,
        known_at: Option<&str>,
    ) -> Result<Option<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let ao = as_of.map(str::to_string);
        let ka = known_at.map(str::to_string);
        tokio::task::spawn_blocking(move || s.get_node_at(&ns, &id, ao.as_deref(), ka.as_deref()))
            .await?
    }

    async fn node_history(&self, namespace: &str, id: &str) -> Result<Vec<NodeVersion>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.node_history(&ns, &id)).await?
    }

    async fn edge_history(&self, namespace: &str, edge_id: &str) -> Result<Vec<EdgeHistoryRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = edge_id.to_string();
        tokio::task::spawn_blocking(move || s.edge_history(&ns, &eid)).await?
    }

    async fn soft_delete_node(&self, namespace: &str, id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.soft_delete_node(&ns, &id)).await?
    }

    async fn restore_node(&self, namespace: &str, id: &str) -> Result<RestoreOutcome> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.restore_node(&ns, &id)).await?
    }

    async fn apply_batch(&self, namespace: &str, ops: Vec<BatchOp>) -> Result<BatchReport> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.apply_batch(&ns, ops)).await?
    }

    async fn alias_node(
        &self,
        namespace: &str,
        alias_id: &str,
        canonical_id: &str,
        source_id: Option<&str>,
        judge_p: Option<f64>,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let aid = alias_id.to_string();
        let cid = canonical_id.to_string();
        let sid = source_id.map(str::to_string);
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.alias_node(&ns, &aid, &cid, sid.as_deref(), judge_p, did.as_deref())
        })
        .await?
    }

    async fn unalias_node(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let aid = alias_id.to_string();
        tokio::task::spawn_blocking(move || s.unalias_node(&ns, &aid)).await?
    }

    async fn list_node_aliases(
        &self,
        namespace: &str,
        canonical_id: Option<&str>,
    ) -> Result<Vec<NodeAliasRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let cid = canonical_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.list_node_aliases(&ns, cid.as_deref())).await?
    }

    async fn resolve_canonical_node_id(&self, namespace: &str, id: &str) -> Result<String> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.resolve_canonical_node_id(&ns, &id)).await?
    }

    async fn edges_for_nodes_raw(
        &self,
        namespace: &str,
        node_ids: &[String],
        extra_edge_ids: &[String],
    ) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nids = node_ids.to_vec();
        let eids = extra_edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edges_for_nodes_raw(&ns, &nids, &eids)).await?
    }

    async fn node_exists(&self, namespace: &str, id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.node_exists(&ns, &id)).await?
    }

    async fn nodes_by_ids(&self, namespace: &str, ids: &[String]) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.nodes_by_ids(&ns, &ids)).await?
    }

    async fn update_node(&self, namespace: &str, id: &str, u: &NodeUpdate) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let u = u.clone();
        tokio::task::spawn_blocking(move || s.update_node(&ns, &id, &u)).await?
    }

    async fn update_node_with_vector(
        &self,
        namespace: &str,
        id: &str,
        u: &NodeUpdate,
        embedding: Option<&[f32]>,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let u = u.clone();
        let emb = embedding.map(|e| e.to_vec());
        tokio::task::spawn_blocking(move || s.update_node_with_vector(&ns, &id, &u, emb.as_deref()))
            .await?
    }

    async fn delete_node(&self, namespace: &str, id: &str) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.delete_node(&ns, &id)).await?
    }

    async fn upsert_vector(&self, namespace: &str, id: &str, embedding: &[f32]) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let v = embedding.to_vec();
        tokio::task::spawn_blocking(move || s.upsert_vector(&ns, &id, &v)).await?
    }

    async fn set_embedder(&self, model: &str, dim: usize) -> Result<()> {
        let s = self.clone();
        let model = model.to_string();
        tokio::task::spawn_blocking(move || s.set_embedder(&model, dim)).await?
    }

    async fn node_vec_exists(&self) -> bool {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.node_vec_exists())
            .await
            .unwrap_or(false)
    }

    async fn find_relation_node(
        &self,
        namespace: &str,
        label: &str,
        body: Option<&str>,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        let body = body.map(str::to_string);
        tokio::task::spawn_blocking(move || s.find_relation_node(&ns, &label, body.as_deref()))
            .await?
    }

    async fn find_content_node_by_label(
        &self,
        namespace: &str,
        label: &str,
        preferred_kind: Option<&str>,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        let pref = preferred_kind.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.find_content_node_by_label(&ns, &label, pref.as_deref())
        })
        .await?
    }

    async fn find_relation_by_label(&self, namespace: &str, label: &str) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        tokio::task::spawn_blocking(move || s.find_relation_by_label(&ns, &label)).await?
    }

    async fn find_relation_body_by_label(
        &self,
        namespace: &str,
        rel_label: &str,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.to_string();
        tokio::task::spawn_blocking(move || s.find_relation_body_by_label(&ns, &rl)).await?
    }

    async fn find_similar_relation_same_label(
        &self,
        namespace: &str,
        rel_label: &str,
        query_vec: &[f32],
        min_cosine: f32,
    ) -> Result<Option<(String, f32)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.to_string();
        let qv = query_vec.to_vec();
        tokio::task::spawn_blocking(move || {
            s.find_similar_relation_same_label(&ns, &rl, &qv, min_cosine)
        })
        .await?
    }

    async fn relation_nodes(&self, namespace: &str) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_nodes(&ns)).await?
    }

    async fn content_nodes_summary(&self, namespace: &str) -> Result<Vec<NodeSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.content_nodes_summary(&ns)).await?
    }

    async fn list_nodes_by_kind(
        &self,
        namespace: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let kind = kind.map(str::to_string);
        tokio::task::spawn_blocking(move || s.list_nodes_by_kind(&ns, kind.as_deref(), limit))
            .await?
    }

    async fn nodes_by_kind_all_namespaces(
        &self,
        kind: &str,
    ) -> Result<Vec<(String, String, String)>> {
        let s = self.clone();
        let kind = kind.to_string();
        tokio::task::spawn_blocking(move || s.nodes_by_kind_all_namespaces(&kind)).await?
    }

    async fn list_nodes_in_layer(
        &self,
        namespace: &str,
        layer: &str,
        kind: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let layer = layer.to_string();
        let kind = kind.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.list_nodes_in_layer(&ns, &layer, kind.as_deref(), limit)
        })
        .await?
    }

    async fn query_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let filter = filter.clone();
        tokio::task::spawn_blocking(move || s.query_nodes(&ns, &filter)).await?
    }

    async fn count_nodes(&self, namespace: &str, filter: &NodeFilter) -> Result<usize> {
        let s = self.clone();
        let ns = namespace.to_string();
        let filter = filter.clone();
        tokio::task::spawn_blocking(move || s.count_nodes(&ns, &filter)).await?
    }

    async fn community_graph_edges(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
        include_tentative: bool,
    ) -> Result<Vec<CommunityEdge>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let layers = layers.map(|l| l.to_vec());
        tokio::task::spawn_blocking(move || {
            s.community_graph_edges(&ns, layers.as_deref(), include_tentative)
        })
        .await?
    }

    async fn nearest_content_nodes(
        &self,
        namespace: &str,
        query_vec: &[f32],
        limit: usize,
        min_cosine: f32,
    ) -> Result<Vec<(String, String, String, f32)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let qv = query_vec.to_vec();
        tokio::task::spawn_blocking(move || s.nearest_content_nodes(&ns, &qv, limit, min_cosine))
            .await?
    }

    async fn topic_nodes_with_optional_vectors(
        &self,
        namespace: &str,
    ) -> Result<Vec<(String, String, String, Option<Vec<f32>>)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.topic_nodes_with_optional_vectors(&ns)).await?
    }

    async fn add_source(&self, uri: &str, mime: Option<&str>, payload: &str) -> Result<String> {
        let s = self.clone();
        let uri = uri.to_string();
        let mime = mime.map(str::to_string);
        let payload = payload.to_string();
        tokio::task::spawn_blocking(move || s.add_source(&uri, mime.as_deref(), &payload)).await?
    }

    async fn find_source_in_namespace(
        &self,
        namespace: &str,
        payload: &str,
    ) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let payload = payload.to_string();
        tokio::task::spawn_blocking(move || s.find_source_in_namespace(&ns, &payload)).await?
    }

    async fn find_latest_source_by_uri(
        &self,
        namespace: &str,
        uri: &str,
    ) -> Result<Option<(String, String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let uri = uri.to_string();
        tokio::task::spawn_blocking(move || s.find_latest_source_by_uri(&ns, &uri)).await?
    }

    async fn migrate_unchanged_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        new_source_id: &str,
        layer: &str,
        unchanged_sections: &[String],
    ) -> Result<usize> {
        let s = self.clone();
        let ns = namespace.to_string();
        let old_sid = old_source_id.to_string();
        let new_sid = new_source_id.to_string();
        let layer = layer.to_string();
        let secs = unchanged_sections.to_vec();
        tokio::task::spawn_blocking(move || {
            s.migrate_unchanged_source_evidence(&ns, &old_sid, &new_sid, &layer, &secs)
        })
        .await?
    }

    async fn invalidate_source_evidence(
        &self,
        namespace: &str,
        old_source_id: &str,
        layer: &str,
        sections: Option<&[String]>,
        effective_at: &str,
        new_source_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<(usize, usize, usize)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let old_sid = old_source_id.to_string();
        let layer = layer.to_string();
        let secs = sections.map(|x| x.to_vec());
        let eff = effective_at.to_string();
        let new_sid = new_source_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.invalidate_source_evidence(
                &ns,
                &old_sid,
                &layer,
                secs.as_deref(),
                &eff,
                &new_sid,
                alpha,
                margin,
            )
        })
        .await?
    }

    async fn add_mention(
        &self,
        node_id: &str,
        source_id: &str,
        char_start: i64,
        char_end: i64,
    ) -> Result<String> {
        let s = self.clone();
        let nid = node_id.to_string();
        let sid = source_id.to_string();
        tokio::task::spawn_blocking(move || s.add_mention(&nid, &sid, char_start, char_end)).await?
    }

    async fn source_spans_for_nodes(
        &self,
        namespace: &str,
        node_ids: &[String],
        margin_chars: usize,
    ) -> Result<Vec<SourceSpan>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = node_ids.to_vec();
        tokio::task::spawn_blocking(move || s.source_spans_for_nodes(&ns, &ids, margin_chars))
            .await?
    }

    async fn mentions_for_nodes(
        &self,
        ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<NodeMention>>> {
        let s = self.clone();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.mentions_for_nodes(&ids)).await?
    }

    async fn sources_by_ids(
        &self,
        source_ids: &[String],
    ) -> Result<std::collections::HashMap<String, (String, String)>> {
        let s = self.clone();
        let ids = source_ids.to_vec();
        tokio::task::spawn_blocking(move || s.sources_by_ids(&ids)).await?
    }

    async fn add_edge(&self, namespace: &str, edge: Edge) -> Result<String> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.add_edge(&ns, edge)).await?
    }

    async fn get_edge(&self, namespace: &str, id: &str) -> Result<Option<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_edge(&ns, &id)).await?
    }

    async fn update_edge(&self, namespace: &str, id: &str, u: &EdgeUpdate) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let u = u.clone();
        tokio::task::spawn_blocking(move || s.update_edge(&ns, &id, &u)).await?
    }

    async fn query_edges(
        &self,
        namespace: &str,
        filter: &EdgeFilter,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let f = filter.clone();
        tokio::task::spawn_blocking(move || s.query_edges(&ns, &f)).await?
    }

    async fn has_active_edge(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let rel = rel_label.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || s.has_active_edge(&ns, &src, &rel, &dst)).await?
    }

    async fn find_edge_by_endpoints_and_rel(
        &self,
        namespace: &str,
        src: &str,
        rel_label: &str,
        dst: &str,
    ) -> Result<Option<ExistingEdgeMatch>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let rel = rel_label.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || {
            s.find_edge_by_endpoints_and_rel(&ns, &src, &rel, &dst)
        })
        .await?
    }

    async fn upsert_edge_evidence(
        &self,
        namespace: &str,
        ev: EdgeEvidenceInput,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.upsert_edge_evidence(&ns, ev)).await?
    }

    async fn edge_evidence_for_edges(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<EdgeEvidenceRow>>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_evidence_for_edges(&ns, &ids)).await?
    }

    async fn edge_source_counts(
        &self,
        namespace: &str,
        edge_ids: &[String],
    ) -> Result<std::collections::HashMap<String, usize>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_source_counts(&ns, &ids)).await?
    }

    async fn record_edge_evidence_judgement(
        &self,
        namespace: &str,
        edge_id: &str,
        source_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = edge_id.to_string();
        let sid = source_id.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.record_edge_evidence_judgement(&ns, &eid, &sid, judge_p, did.as_deref())
        })
        .await?
    }

    async fn recompute_edge_corroboration(
        &self,
        namespace: &str,
        edge_id: &str,
        alpha: f32,
        margin: f32,
    ) -> Result<Option<(f32, EdgeStatus)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let eid = edge_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.recompute_edge_corroboration(&ns, &eid, alpha, margin)
        })
        .await?
    }

    async fn upsert_layer(&self, namespace: &str, meta: LayerMeta) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.upsert_layer(&ns, meta)).await?
    }

    async fn list_layers(&self, namespace: &str) -> Result<Vec<LayerInfo>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.list_layers(&ns)).await?
    }

    async fn delete_layer(&self, namespace: &str, layer: &str) -> Result<(usize, usize)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let l = layer.to_string();
        tokio::task::spawn_blocking(move || s.delete_layer(&ns, &l)).await?
    }

    async fn layer_is_readonly(&self, namespace: &str, layer: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let l = layer.to_string();
        tokio::task::spawn_blocking(move || s.layer_is_readonly(&ns, &l)).await?
    }

    async fn export_layer_snapshot(
        &self,
        namespace: &str,
        layers: Option<&[String]>,
    ) -> Result<LayerSnapshot> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ls = layers.map(|x| x.to_vec());
        tokio::task::spawn_blocking(move || s.export_layer_snapshot(&ns, ls.as_deref())).await?
    }

    async fn apply_layer_snapshot(
        &self,
        namespace: &str,
        target_layer: &str,
        snapshot: LayerSnapshot,
        readonly: bool,
        source_ref: Option<&str>,
    ) -> Result<LayerImportReport> {
        let s = self.clone();
        let ns = namespace.to_string();
        let tl = target_layer.to_string();
        let sr = source_ref.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.apply_layer_snapshot(&ns, &tl, snapshot, readonly, sr.as_deref())
        })
        .await?
    }

    async fn proposed_edges(&self, namespace: &str) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.proposed_edges(&ns)).await?
    }

    async fn edges_between(&self, namespace: &str, src: &str, dst: &str) -> Result<Vec<EdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let src = src.to_string();
        let dst = dst.to_string();
        tokio::task::spawn_blocking(move || s.edges_between(&ns, &src, &dst)).await?
    }

    async fn resolved_edges(
        &self,
        namespace: &str,
        statuses: &[EdgeStatus],
        as_of: Option<&str>,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let statuses = statuses.to_vec();
        let as_of = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || s.resolved_edges(&ns, &statuses, as_of.as_deref()))
            .await?
    }

    async fn resolved_edges_for_node(
        &self,
        namespace: &str,
        node_id: &str,
    ) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        tokio::task::spawn_blocking(move || s.resolved_edges_for_node(&ns, &nid)).await?
    }

    async fn resolved_edges_by_ids(&self, edge_ids: &[String]) -> Result<Vec<ResolvedEdgeRow>> {
        let s = self.clone();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.resolved_edges_by_ids(&ids)).await?
    }

    async fn edge_endpoints_for_relations(&self, rel_ids: &[String]) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        let ids = rel_ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_endpoints_for_relations(&ids)).await?
    }

    async fn set_edge_judgement(
        &self,
        namespace: &str,
        id: &str,
        judge_p: f32,
        status: &str,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let status = status.to_string();
        tokio::task::spawn_blocking(move || s.set_edge_judgement(&ns, &id, judge_p, &status)).await?
    }

    async fn set_edge_status(&self, namespace: &str, id: &str, status: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let status = status.to_string();
        tokio::task::spawn_blocking(move || s.set_edge_status(&ns, &id, &status)).await?
    }

    async fn review_edge(
        &self,
        namespace: &str,
        id: &str,
        status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let id = id.to_string();
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || s.review_edge(&ns, &id, status, reason.as_deref()))
            .await?
    }

    async fn supersede_edge(
        &self,
        namespace: &str,
        old_edge_id: &str,
        new_edge_id: &str,
        reason: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let old_id = old_edge_id.to_string();
        let new_id = new_edge_id.to_string();
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.supersede_edge(&ns, &old_id, &new_id, reason.as_deref())
        })
        .await?
    }

    async fn add_contradiction(
        &self,
        edge_a: &str,
        edge_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<String> {
        let s = self.clone();
        let a = edge_a.to_string();
        let b = edge_b.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_contradiction(&a, &b, judge_p, did.as_deref()))
            .await?
    }

    async fn resolve_contradiction(
        &self,
        namespace: &str,
        contradiction_id: &str,
        winner_edge_id: Option<&str>,
        loser_status: EdgeStatus,
        reason: Option<&str>,
    ) -> Result<(String, String)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let cid = contradiction_id.to_string();
        let win = winner_edge_id.map(str::to_string);
        let reason = reason.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.resolve_contradiction(&ns, &cid, win.as_deref(), loser_status, reason.as_deref())
        })
        .await?
    }

    async fn open_contradictions(&self, namespace: &str) -> Result<Vec<ContradictionDetail>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.open_contradictions(&ns)).await?
    }

    async fn contradictions_for_edges(
        &self,
        edge_ids: &[String],
    ) -> Result<Vec<ContradictionDetail>> {
        let s = self.clone();
        let ids = edge_ids.to_vec();
        tokio::task::spawn_blocking(move || s.contradictions_for_edges(&ids)).await?
    }

    async fn recall(
        &self,
        namespace: &str,
        query: &str,
        vec: Option<&[f32]>,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let v = vec.map(|x| x.to_vec());
        let o = opts.clone();
        tokio::task::spawn_blocking(move || match v {
            Some(v) => s.recall_vectorized(&ns, &q, &v, &o),
            None => s.recall(&ns, &q, &o),
        })
        .await?
    }

    async fn recall_text(
        &self,
        namespace: &str,
        query: &str,
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let o = opts.clone();
        tokio::task::spawn_blocking(move || s.recall_text(&ns, &q, &o)).await?
    }

    async fn recall_vectorized(
        &self,
        namespace: &str,
        query: &str,
        query_vec: &[f32],
        opts: &RecallOpts,
    ) -> Result<Vec<Hit>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let q = query.to_string();
        let v = query_vec.to_vec();
        let o = opts.clone();
        tokio::task::spawn_blocking(move || s.recall_vectorized(&ns, &q, &v, &o)).await?
    }

    async fn expand(
        &self,
        namespace: &str,
        opts: &ExpandOpts,
        decay: &Decay,
    ) -> Result<Subgraph> {
        let s = self.clone();
        let ns = namespace.to_string();
        let o = opts.clone();
        let d = decay.clone();
        tokio::task::spawn_blocking(move || s.expand(&ns, &o, &d)).await?
    }

    async fn ppr_rank(
        &self,
        namespace: &str,
        opts: &graph::PprOpts,
        decay: &Decay,
    ) -> Result<graph::PprResult> {
        let s = self.clone();
        let ns = namespace.to_string();
        let o = opts.clone();
        let d = decay.clone();
        tokio::task::spawn_blocking(move || s.ppr_rank(&ns, &o, &d)).await?
    }

    async fn shared_targets(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        tokio::task::spawn_blocking(move || s.shared_targets(&ns, rl.as_deref())).await?
    }

    async fn shared_targets_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || s.shared_targets_as_of(&ns, rl.as_deref(), ao.as_deref()))
            .await?
    }

    async fn relation_counts(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        tokio::task::spawn_blocking(move || s.relation_counts(&ns, rl.as_deref())).await?
    }

    async fn relation_counts_as_of(
        &self,
        namespace: &str,
        rel_label: Option<&str>,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::RelationCount>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rl = rel_label.map(str::to_string);
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.relation_counts_as_of(&ns, rl.as_deref(), ao.as_deref())
        })
        .await?
    }

    async fn find_exact_label_matches(
        &self,
        namespace: &str,
        text: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let text = text.to_string();
        tokio::task::spawn_blocking(move || s.find_exact_label_matches(&ns, &text, limit)).await?
    }

    async fn entity_pair_connectivity(
        &self,
        namespace: &str,
        node_ids: &[String],
    ) -> Result<crate::model::EntityConnectivity> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = node_ids.to_vec();
        tokio::task::spawn_blocking(move || s.entity_pair_connectivity(&ns, &ids)).await?
    }

    async fn nodes_missing_relation(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let rl = rel_label.to_string();
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation(&ns, k.as_deref(), &rl, outgoing)
        })
        .await?
    }

    async fn nodes_missing_relation_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        rel_label: &str,
        outgoing: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let rl = rel_label.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_as_of(&ns, k.as_deref(), &rl, outgoing, ao.as_deref())
        })
        .await?
    }

    async fn shared_targets_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        tokio::task::spawn_blocking(move || {
            s.shared_targets_for_tag(&ns, &lid, &lname, query_flipped)
        })
        .await?
    }

    async fn shared_targets_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<crate::model::SharedTargetGroup>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.shared_targets_for_tag_as_of(&ns, &lid, &lname, query_flipped, ao.as_deref())
        })
        .await?
    }

    async fn relation_counts_for_tag(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        tokio::task::spawn_blocking(move || {
            s.relation_counts_for_tag(&ns, &lid, &lname, query_flipped)
        })
        .await?
    }

    async fn relation_counts_for_tag_as_of(
        &self,
        namespace: &str,
        label_id: &str,
        label_name: &str,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<(Option<crate::model::RelationCount>, Vec<crate::model::RelationCount>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lname = label_name.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.relation_counts_for_tag_as_of(&ns, &lid, &lname, query_flipped, ao.as_deref())
        })
        .await?
    }

    async fn nodes_missing_relation_for_tag(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let lid = label_id.to_string();
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_for_tag(&ns, k.as_deref(), &lid, outgoing, query_flipped)
        })
        .await?
    }

    async fn nodes_missing_relation_for_tag_as_of(
        &self,
        namespace: &str,
        kind: Option<&str>,
        label_id: &str,
        outgoing: bool,
        query_flipped: bool,
        as_of: Option<&str>,
    ) -> Result<Vec<Node>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let k = kind.map(str::to_string);
        let lid = label_id.to_string();
        let ao = as_of.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.nodes_missing_relation_for_tag_as_of(
                &ns,
                k.as_deref(),
                &lid,
                outgoing,
                query_flipped,
                ao.as_deref(),
            )
        })
        .await?
    }

    async fn namespace_schema_summary(&self, namespace: &str) -> Result<(Vec<String>, Vec<String>)> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.namespace_schema_summary(&ns)).await?
    }

    async fn top_relation_labels(
        &self,
        namespace: &str,
        limit: usize,
    ) -> Result<Vec<(String, usize)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.top_relation_labels(&ns, limit)).await?
    }

    async fn list_relation_tags(&self, namespace: &str) -> Result<Vec<crate::model::RelationTag>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.list_relation_tags(&ns)).await?
    }

    async fn find_tag_by_label(
        &self,
        namespace: &str,
        label: &str,
    ) -> Result<Option<crate::model::RelationTag>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let label = label.to_string();
        tokio::task::spawn_blocking(move || s.find_tag_by_label(&ns, &label)).await?
    }

    async fn upsert_label_meta(
        &self,
        namespace: &str,
        label_id: &str,
        directional: bool,
        threshold: f32,
        source: &str,
        last_checked_at: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let src = source.to_string();
        let lca = last_checked_at.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.upsert_label_meta(&ns, &lid, directional, threshold, &src, lca.as_deref())
        })
        .await?
    }

    async fn update_label_watermark(
        &self,
        namespace: &str,
        label_id: &str,
        last_checked_at: &str,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        let lca = last_checked_at.to_string();
        tokio::task::spawn_blocking(move || s.update_label_watermark(&ns, &lid, &lca)).await?
    }

    async fn upsert_node_label(
        &self,
        namespace: &str,
        node_id: &str,
        label_id: &str,
        orientation: &str,
        p: f32,
        source: &str,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        let lid = label_id.to_string();
        let orient = orientation.to_string();
        let src = source.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || {
            s.upsert_node_label(&ns, &nid, &lid, &orient, p, &src, did.as_deref())
        })
        .await?
    }

    async fn tag_assignments_for_label(
        &self,
        namespace: &str,
        label_id: &str,
    ) -> Result<Vec<crate::model::TaggedRelationMember>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let lid = label_id.to_string();
        tokio::task::spawn_blocking(move || s.tag_assignments_for_label(&ns, &lid)).await?
    }

    async fn relation_nodes_with_edges(
        &self,
        namespace: &str,
        after_created_at: Option<&str>,
    ) -> Result<Vec<(Node, String, usize)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let after = after_created_at.map(str::to_string);
        tokio::task::spawn_blocking(move || s.relation_nodes_with_edges(&ns, after.as_deref()))
            .await?
    }

    async fn latest_relation_created_at(&self, namespace: &str) -> Result<Option<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.latest_relation_created_at(&ns)).await?
    }

    async fn relation_vectors(
        &self,
        namespace: &str,
        only_untagged: bool,
    ) -> Result<Vec<(String, String, String, usize, Vec<f32>)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_vectors(&ns, only_untagged)).await?
    }

    async fn embedded_relations(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<(NodeSummary, Vec<f32>)>> {
        let s = self.clone();
        let ns = namespace.map(str::to_string);
        tokio::task::spawn_blocking(move || s.embedded_relations(ns.as_deref())).await?
    }

    async fn existing_variant_alias_pairs(
        &self,
        namespace: &str,
    ) -> Result<std::collections::HashSet<(String, String)>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.existing_variant_alias_pairs(&ns)).await?
    }

    async fn inverse_ids(&self, namespace: &str, rel_id: &str) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let rid = rel_id.to_string();
        tokio::task::spawn_blocking(move || s.inverse_ids(&ns, &rid)).await?
    }

    async fn relation_aliases(&self, namespace: &str) -> Result<Vec<RelationAliasRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_aliases(&ns)).await?
    }

    async fn relation_inverses(&self, namespace: &str) -> Result<Vec<RelationInverseRow>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.relation_inverses(&ns)).await?
    }

    async fn all_relation_inverses(&self) -> Result<Vec<(String, String)>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.all_relation_inverses()).await?
    }

    async fn aliased_relation_ids(&self, namespace: &str) -> Result<Vec<String>> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.aliased_relation_ids(&ns)).await?
    }

    async fn add_alias(
        &self,
        alias_id: &str,
        canonical_id: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let a = alias_id.to_string();
        let c = canonical_id.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_alias(&a, &c, judge_p, did.as_deref())).await?
    }

    async fn remove_alias(&self, namespace: &str, alias_id: &str) -> Result<bool> {
        let s = self.clone();
        let ns = namespace.to_string();
        let a = alias_id.to_string();
        tokio::task::spawn_blocking(move || s.remove_alias(&ns, &a)).await?
    }

    async fn add_inverse(
        &self,
        rel_a: &str,
        rel_b: &str,
        judge_p: f32,
        decision_id: Option<&str>,
    ) -> Result<()> {
        let s = self.clone();
        let a = rel_a.to_string();
        let b = rel_b.to_string();
        let did = decision_id.map(str::to_string);
        tokio::task::spawn_blocking(move || s.add_inverse(&a, &b, judge_p, did.as_deref())).await?
    }

    async fn judge_caps(&self, model: &str) -> Result<Option<crate::judge::JudgeCaps>> {
        let s = self.clone();
        let m = model.to_string();
        tokio::task::spawn_blocking(move || s.judge_caps(&m)).await?
    }

    async fn set_judge_caps(&self, model: &str, caps: &crate::judge::JudgeCaps) -> Result<()> {
        let s = self.clone();
        let m = model.to_string();
        let c = caps.clone();
        tokio::task::spawn_blocking(move || s.set_judge_caps(&m, &c)).await?
    }

    async fn clear_judge_caps(&self, model: &str) -> Result<()> {
        let s = self.clone();
        let m = model.to_string();
        tokio::task::spawn_blocking(move || s.clear_judge_caps(&m)).await?
    }

    async fn log_decision(&self, d: &Decision) -> Result<()> {
        let s = self.clone();
        let d = d.clone();
        tokio::task::spawn_blocking(move || s.log_decision(&d)).await?
    }

    async fn decisions_list(
        &self,
        namespace: &str,
        qtype: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let qt = qtype.map(str::to_string);
        tokio::task::spawn_blocking(move || s.decisions_list(&ns, qt.as_deref(), limit)).await?
    }

    async fn decisions_for_node(
        &self,
        namespace: &str,
        node_id: &str,
        limit: usize,
    ) -> Result<Vec<DecisionSummary>> {
        let s = self.clone();
        let ns = namespace.to_string();
        let nid = node_id.to_string();
        tokio::task::spawn_blocking(move || s.decisions_for_node(&ns, &nid, limit)).await?
    }

    async fn get_decision(&self, id: &str) -> Result<Option<DecisionRecord>> {
        let s = self.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || s.get_decision(&id)).await?
    }

    fn record_usage(&self, ids: &[String], channel: usize) {
        SqliteStore::record_usage(self, ids, channel);
    }

    fn record_edge_usage(&self, ids: &[String], channel: usize) {
        SqliteStore::record_edge_usage(self, ids, channel);
    }

    async fn flush_usage(&self) {
        let s = self.clone();
        let _ = tokio::task::spawn_blocking(move || s.flush_usage()).await;
    }

    async fn usage_for(&self, ids: &[String]) -> std::collections::HashMap<String, (i64, f64)> {
        let s = self.clone();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.usage_for(&ids))
            .await
            .unwrap_or_default()
    }

    async fn node_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::NodeUsage> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.node_usage_stats(&ns, &ids))
            .await
            .unwrap_or_default()
    }

    async fn edge_usage_stats(
        &self,
        namespace: &str,
        ids: &[String],
    ) -> std::collections::HashMap<String, crate::model::EdgeUsage> {
        let s = self.clone();
        let ns = namespace.to_string();
        let ids = ids.to_vec();
        tokio::task::spawn_blocking(move || s.edge_usage_stats(&ns, &ids))
            .await
            .unwrap_or_default()
    }

    async fn record_action(&self, query_embedding: &[f32], tag_ids: &[String]) -> Result<()> {
        let s = self.clone();
        let q = query_embedding.to_vec();
        let tags = tag_ids.to_vec();
        tokio::task::spawn_blocking(move || s.record_action(&q, &tags)).await?
    }

    async fn action_suggestions(
        &self,
        query_embedding: &[f32],
        k: usize,
    ) -> Vec<(Vec<String>, f32)> {
        let s = self.clone();
        let q = query_embedding.to_vec();
        tokio::task::spawn_blocking(move || s.action_suggestions(&q, k))
            .await
            .unwrap_or_default()
    }

    async fn namespaces(&self) -> Result<Vec<String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.namespaces()).await?
    }

    async fn primary_namespace(&self) -> Result<Option<String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.primary_namespace()).await?
    }

    async fn meta_all(&self) -> Result<std::collections::BTreeMap<String, String>> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.meta_all()).await?
    }

    async fn namespace_stats(&self, namespace: &str) -> Result<NamespaceStats> {
        let s = self.clone();
        let ns = namespace.to_string();
        tokio::task::spawn_blocking(move || s.namespace_stats(&ns)).await?
    }

    async fn global_usage_summary(&self, top_limit: usize) -> Result<GlobalUsageSummary> {
        let s = self.clone();
        tokio::task::spawn_blocking(move || s.global_usage_summary(top_limit)).await?
    }
}

