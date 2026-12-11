//! The §14 Phase 5 exit criterion: Epistia usable from ANOTHER project with
//! ~10 lines. This crate depends on `epistia` by path, like any external user.
//! Runs fully offline (no providers — D18).
//!
//! The full-provider version is the same shape:
//!
//! ```ignore
//! let c = Epistia::builder()
//!     .sqlite("./epistia.db")
//!     .embedder(epistia::embed::ollama("http://127.0.0.1:11434", "qwen3-embedding:4b", 1024))
//!     .judge(epistia::judge::systemone("http://127.0.0.1:11434", "kev:9b-nvfp4", None))
//!     .build().await?;
//! ```
//!
//! …or one line with `epistia.toml` + env: `Epistia::configured().await?`.

use epistia::{Epistia, Node, RecallOpts};

#[tokio::main]
async fn main() -> epistia::Result<()> {
    let c = Epistia::open(":memory:")?; // no providers: graph + full-text search
    let mimir = c.add_node(Node::new("entity", "Mimir", "PostgreSQL server").slug("mimir")).await?;
    c.add_node(Node::new("entity", "Saga", "Wiki server")).await?;
    let hits = c.recall("postgresql", RecallOpts::text_only(5)).await?;
    println!("{} hit(s); top: {} ({})", hits.len(), hits[0].label, hits[0].id);
    assert_eq!(hits[0].id, mimir);
    println!("quickstart OK — core usable from another crate in ~10 lines");
    Ok(())
}
