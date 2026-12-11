//! Create a demo graph (+ sidecar) to try Epistia View:
//!   cargo run -p epistia-view --example demo -- /tmp/epistia-demo/demo.db
//!   cargo run -p epistia-view -- /tmp/epistia-demo/demo.db

use epistia::{Epistia, Edge, EdgeStatus, Node};

#[tokio::main]
async fn main() -> epistia::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "/tmp/epistia-demo/demo.db".into());
    if let Some(parent) = std::path::Path::new(&path).parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Embed at creation time — the sidecar configures FUTURE opens, it does
    // not retroactively embed. Without vectors the semantic arm stays empty.
    let c = Epistia::builder()
        .sqlite(&path)
        .namespace("servers")
        .embedder(epistia::embed::ollama("http://127.0.0.1:11434", "qwen3-embedding:4b", 1024))
        .build()
        .await?;

    let hosts = [
        ("sindri", "Sindri", "Development VM — VS Code at 192.0.2.70:3000"),
        ("brokkr", "Brokkr", "Development VM — VS Code at 192.0.2.71:6006"),
        ("heimdal", "Heimdal", "OpenLDAP directory server at 192.0.2.50"),
        ("mimir", "Mimir", "PostgreSQL server at 192.0.2.55"),
        ("saga", "Saga", "Wiki server at 192.0.2.75"),
        ("muninn", "Muninn", "Gitea source code hosting at 192.0.2.53:3000"),
        ("mac-mini", "Mac mini", "16 GB unified memory host at 192.0.2.29"),
        ("docling", "docling", "Document processing server at 192.0.2.29"),
        ("ollama", "Ollama", "Embedding and decision model server at 192.0.2.29"),
    ];
    for (id, label, body) in hosts {
        c.add_node(Node::new("entity", label, body).id(id).slug(id)).await?;
    }
    let provides = c.add_node(Node::new("relation", "provides", "The subject offers the object service to the network.").id("rel-provides")).await?;
    let runs_on = c.add_node(Node::new("relation", "runs on", "The subject is hosted and executed on the object machine.").id("rel-runs-on")).await?;

    let confirmed = |src: &str, rel: &str, dst: &str| Edge {
        status: EdgeStatus::Confirmed,
        ..Edge::proposed(src, rel, dst)
    };
    for (s, d) in [("mimir", "PostgreSQL"), ("heimdal", "OpenLDAP"), ("saga", "Wiki"), ("muninn", "Gitea")] {
        // service nodes + provides edges
        let svc = c.add_node(Node::new("concept", d, format!("{d} service"))).await?;
        c.add_edge(confirmed(s, &provides, &svc)).await?;
    }
    c.add_edge(confirmed("docling", &runs_on, "mac-mini")).await?;
    c.add_edge(confirmed("ollama", &runs_on, "mac-mini")).await?;
    // one proposed edge for the status styling demo
    c.add_edge(Edge::proposed("sindri", &runs_on, "mac-mini")).await?;

    // sidecar (D46): providers for anyone opening this db
    std::fs::write(
        format!("{path}.yaml"),
        "embedder:\n  base_url: http://127.0.0.1:11434\n  model: qwen3-embedding:4b\n  dim: 1024\njudge:\n  base_url: http://127.0.0.1:11434\n  model: kev:9b-nvfp4\n",
    )?;
    println!("demo db + sidecar: {path}");
    Ok(())
}
