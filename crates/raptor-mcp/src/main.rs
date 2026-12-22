use raptor_mcp::live_sync::DEFAULT_LIVE_SYNC_ADDR;
use raptor_mcp::{RaptorMcpServer, ServerOptions, SessionManager, build_http_router};
use rmcp::ServiceExt;
use rmcp::transport::io::stdio;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn print_help() {
    eprintln!(
        "raptor-mcp {} — Model Context Protocol server for KiCad 10 + Raptor PCB Sim

USAGE:
  raptor-mcp [OPTIONS]

OPTIONS:
  --http <addr>        Serve Streamable HTTP MCP at http://<addr>/mcp (plus GET /health)
                       instead of default stdio transport (e.g. --http 127.0.0.1:8765)
  --compact-schemas    Emit terse tool descriptions & stripped JSON schemas for local LLMs
  --read-only          Disable disk-mutating tools (patch_component_values, patch_trace_widths)
  --workspace <dir>    Restrict all file reads/patches/exports to <dir>
  --live-addr <addr>   Override raptor-app hot-reload listener address (default {DEFAULT_LIVE_SYNC_ADDR})
  --no-live-sync       Disable pushing hot-reload notifications to raptor-app GUI
  -h, --help           Show this help message
",
        env!("CARGO_PKG_VERSION")
    );
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // CRITICAL: write tracing logs strictly to stderr so stdout stays pure JSON-RPC in stdio mode.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,wgpu_core=warn,wgpu_hal=warn,naga=warn".into()),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mut http_addr: Option<String> = None;
    let mut compact_schemas = false;
    let mut read_only = false;
    let mut workspace_root: Option<PathBuf> = None;
    let mut live_sync_addr: Option<String> = Some(
        std::env::var("RAPTOR_LIVE_ADDR").unwrap_or_else(|_| DEFAULT_LIVE_SYNC_ADDR.to_string()),
    );

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--http" => {
                i += 1;
                let addr = args
                    .get(i)
                    .ok_or("missing <addr> after --http (e.g. 127.0.0.1:8765)")?;
                http_addr = Some(addr.clone());
            }
            "--compact-schemas" => compact_schemas = true,
            "--read-only" => read_only = true,
            "--workspace" => {
                i += 1;
                let dir = args.get(i).ok_or("missing <dir> after --workspace")?;
                workspace_root = Some(PathBuf::from(dir));
            }
            "--live-addr" => {
                i += 1;
                let addr = args.get(i).ok_or("missing <addr> after --live-addr")?;
                live_sync_addr = Some(addr.clone());
            }
            "--no-live-sync" => live_sync_addr = None,
            other => {
                return Err(format!("unknown argument '{other}' (use --help)").into());
            }
        }
        i += 1;
    }

    let options = ServerOptions {
        compact_schemas,
        read_only,
        workspace_root,
        live_sync_addr,
    };

    if let Some(addr) = http_addr {
        let manager = Arc::new(Mutex::new(SessionManager::new(
            options.workspace_root,
            options.read_only,
            options.live_sync_addr,
        )));
        let ct = tokio_util::sync::CancellationToken::new();
        let router = build_http_router(manager, options.compact_schemas, ct.clone());
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        let local = listener.local_addr()?;
        tracing::info!(
            "raptor-mcp HTTP server listening on http://{local}/mcp (health: http://{local}/health, compact={})",
            options.compact_schemas
        );
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = tokio::signal::ctrl_c().await;
                ct.cancel();
            })
            .await?;
    } else {
        tracing::info!(
            "raptor-mcp stdio server ready (compact={}, read_only={})",
            options.compact_schemas,
            options.read_only
        );
        let server = RaptorMcpServer::new(options);
        let service = server.serve(stdio()).await?;
        service.waiting().await?;
    }

    Ok(())
}
