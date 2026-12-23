use crate::heatmap_png;
use crate::patch::{self, ComponentPatchEdit, TraceWidthEdit};
use crate::server::{RaptorMcpServer, ServerOptions, build_http_router};
use crate::session::SessionManager;
use kicad_io::{parse_kicad_pcb_file, parse_kicad_sch_file};
use pcb_core::{CancellationToken, ColormapKind, FieldQuantity};
use rmcp::service::ServiceExt;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

fn demo_board_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("../../samples/buck_regulator_demo.kicad_pcb")
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("raptor_mcp_test_{tag}_{ts}"));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[tokio::test]
async fn test_rmcp_stdio_handshake_and_compact_schemas() {
    let demo = demo_board_path();
    assert!(demo.is_file(), "demo board missing at {}", demo.display());

    // Measure full vs compact tool definitions over real rmcp client/server duplex pipes.
    async fn list_and_call(compact: bool, demo_str: &str) -> (usize, usize, Value) {
        let server = RaptorMcpServer::new(ServerOptions {
            compact_schemas: compact,
            read_only: false,
            workspace_root: None,
            live_sync_addr: None,
        });
        let (server_io, client_io) = tokio::io::duplex(256 * 1024);
        let server_task = tokio::spawn(async move {
            let svc = server.serve(server_io).await.expect("serve duplex");
            let _ = svc.waiting().await;
        });

        let (read_half, mut write_half) = tokio::io::split(client_io);
        let mut lines = BufReader::new(read_half).lines();

        async fn send(w: &mut tokio::io::WriteHalf<tokio::io::DuplexStream>, msg: Value) {
            let line = format!("{}\n", serde_json::to_string(&msg).unwrap());
            w.write_all(line.as_bytes()).await.unwrap();
            w.flush().await.unwrap();
        }

        // 1. initialize
        send(
            &mut write_half,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": { "name": "test-client", "version": "0.1" }
                }
            }),
        )
        .await;
        let init_line = lines.next_line().await.unwrap().expect("init response");
        let init_val: Value = serde_json::from_str(&init_line).unwrap();
        assert_eq!(init_val["result"]["serverInfo"]["name"], "raptor-pcb-sim");

        // 2. notifications/initialized
        send(
            &mut write_half,
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )
        .await;

        // 3. tools/list
        send(
            &mut write_half,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        )
        .await;
        let tools_line = lines.next_line().await.unwrap().expect("tools/list response");
        let tools_val: Value = serde_json::from_str(&tools_line).unwrap();
        let tools_arr = tools_val["result"]["tools"].as_array().expect("tools array");
        let tool_count = tools_arr.len();
        let serialized_len = tools_line.len();

        // 4. tools/call load_project
        send(
            &mut write_half,
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "load_project",
                    "arguments": { "pcb_path": demo_str }
                }
            }),
        )
        .await;
        let call_line = lines.next_line().await.unwrap().expect("tools/call response");
        let call_val: Value = serde_json::from_str(&call_line).unwrap();
        let text = call_val["result"]["content"][0]["text"]
            .as_str()
            .expect("expected text block from load_project");
        let parsed: Value = serde_json::from_str(text).expect("valid JSON response");

        drop(write_half);
        drop(lines);
        let _ = server_task.await;
        (tool_count, serialized_len, parsed)
    }

    let demo_str = demo.display().to_string();
    let (n_full, len_full, load_val) = list_and_call(false, &demo_str).await;
    let (n_compact, len_compact, _) = list_and_call(true, &demo_str).await;

    assert_eq!(n_full, 23, "expected 23 MCP tools");
    assert_eq!(n_compact, 23, "compact mode must keep all 23 tools");
    assert!(
        len_compact < len_full,
        "compact schemas ({len_compact} B) should be smaller than full ({len_full} B)"
    );
    assert!(load_val["counts"]["footprints"].as_u64().unwrap() > 0);
    assert!(load_val["schematic_symbols_merged"].as_u64().unwrap() > 0);
}

#[test]
fn test_end_to_end_demo_board_workflow() {
    let demo = demo_board_path();
    let mut mgr = SessionManager::new(None, false, None);
    let (_, merged) = mgr
        .load_project("default", &demo.display().to_string(), true)
        .expect("load demo");
    assert!(merged > 0, "expected demo schematic merge");

    let compute = mgr.compute();
    let sess = mgr.get_mut("default").unwrap();
    let mna_cfg = sim_engine::MnaConfig::default();
    let mna = sim_engine::solve_transient_mna(&sess.project, &mna_cfg, &CancellationToken::new())
        .expect("MNA solve");
    assert!(mna.converged, "demo MNA should converge");
    assert!(!mna.circuit_ts.pins.is_empty(), "expected pin waveforms");
    sess.last_mna = Some(mna);
    let snap0 = sess.snapshot_from_results("mna", "rev0");
    sess.record_snapshot(snap0, Some("rev0"));

    let (grid, reused0) = sess.build_or_reuse_grid(&compute, Some(0.35)).expect("grid build");
    assert!(!reused0);
    let ir = sim_engine::solve_ir_drop(
        &compute,
        &grid,
        &sim_engine::IrDropConfig::default(),
        None,
        None,
        &CancellationToken::new(),
    )
    .expect("IR drop solve");
    assert!(ir.max_drop_mv.is_finite());

    let out_dir = temp_test_dir("heatmap");
    let png_path = out_dir.join("ir_drop.png");
    let rendered = heatmap_png::render_heatmap_png(
        &grid,
        None,
        Some(&ir),
        FieldQuantity::VoltageDropMv,
        0,
        ColormapKind::Inferno,
        pcb_core::HeatmapScaleMode::AutoPercentile,
        Some(&png_path),
        true,
    )
    .expect("render heatmap PNG");
    let bytes = std::fs::read(&png_path).expect("read PNG");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "invalid PNG magic header");
    assert!(rendered.png_base64.is_some());
    let _ = std::fs::remove_dir_all(&out_dir);

    sess.last_ir = Some(ir);
    let snap1 = sess.snapshot_from_results("ir_drop", "rev1");
    sess.record_snapshot(snap1, Some("rev1"));
    assert!(sess.baselines.contains_key("rev0"));
    assert!(sess.baselines.contains_key("rev1"));
    assert!(sess.prev_snapshot.is_some());

    // Verify cached grid reuse when only boundary conditions change.
    let (_, reused1) = sess.build_or_reuse_grid(&compute, Some(0.35)).expect("grid reuse");
    assert!(reused1, "expected geometry-fingerprinted SimGrid cache hit");
}

#[test]
fn test_safe_in_place_patch_and_backup_roundtrip() {
    let dir = temp_test_dir("patch");
    let src_pcb = demo_board_path();
    let src_sch = src_pcb.with_extension("kicad_sch");
    let dst_pcb = dir.join("buck_copy.kicad_pcb");
    let dst_sch = dir.join("buck_copy.kicad_sch");
    std::fs::copy(&src_pcb, &dst_pcb).expect("copy pcb");
    std::fs::copy(&src_sch, &dst_sch).expect("copy sch");

    // 1. Dry-run component patch must not modify disk or create backup.
    let dry = patch::patch_pcb_components(
        &dst_pcb,
        &[ComponentPatchEdit {
            reference: "R1".into(),
            value: Some("12k".into()),
            esr: None,
            dcr: None,
            rds_on: None,
            tdp_w: None,
            dnp: None,
        }],
        true,
        true,
        true,
    )
    .expect("dry-run component patch");
    assert!(dry.dry_run && dry.validated && dry.backup_path.is_none());
    let unchanged = parse_kicad_pcb_file(&dst_pcb, &CancellationToken::new()).unwrap();
    let r1_before = unchanged.footprint_by_ref("R1").unwrap().value.clone();
    assert_ne!(r1_before, "12k");

    // 2. Real in_place=true component patch with backup + Sim.ESR insertion + schematic sync.
    let edits = vec![
        ComponentPatchEdit {
            reference: "R1".into(),
            value: Some("12k".into()),
            esr: None,
            dcr: None,
            rds_on: None,
            tdp_w: Some("0.25W".into()),
            dnp: None,
        },
        ComponentPatchEdit {
            reference: "C1".into(),
            value: None,
            esr: Some("15mR".into()),
            dcr: None,
            rds_on: None,
            tdp_w: None,
            dnp: None,
        },
    ];
    let rep = patch::patch_pcb_components(&dst_pcb, &edits, false, true, true)
        .expect("in-place component patch");
    assert!(rep.validated && rep.in_place);
    let bak = PathBuf::from(rep.backup_path.expect("expected .bak path"));
    assert!(bak.is_file(), "backup file must exist");

    let sch_rep = patch::patch_sch_components(&dst_sch, &edits, false, true, true)
        .expect("schematic patch");
    assert!(sch_rep.is_some());
    let reparsed_sch = parse_kicad_sch_file(&dst_sch, &CancellationToken::new()).unwrap();
    let r1_sch = reparsed_sch.symbols.iter().find(|s| s.reference == "R1").unwrap();
    assert_eq!(r1_sch.value, "12k");

    let reparsed = parse_kicad_pcb_file(&dst_pcb, &CancellationToken::new()).unwrap();
    let r1_after = reparsed.footprint_by_ref("R1").unwrap();
    assert_eq!(r1_after.value, "12k");
    assert_eq!(r1_after.properties.get("Sim.PowerW").map(String::as_str), Some("0.25W"));
    let c1_after = reparsed.footprint_by_ref("C1").unwrap();
    assert_eq!(c1_after.properties.get("Sim.ESR").map(String::as_str), Some("15mR"));

    // 3. Patch trace segment #1 width in-place and confirm exact update.
    let seg_rep = patch::patch_pcb_trace_widths(
        &dst_pcb,
        &[TraceWidthEdit {
            segment_id: Some(1),
            net_name: None,
            width_mm: 1.75,
        }],
        false,
        true,
        true,
    )
    .expect("trace width patch");
    assert_eq!(seg_rep.edits_applied, 1);
    let reparsed2 = parse_kicad_pcb_file(&dst_pcb, &CancellationToken::new()).unwrap();
    let seg1 = reparsed2.segments.iter().find(|s| s.id == 1).unwrap();
    assert!((seg1.width_mm - 1.75).abs() < 1e-4, "expected width 1.75, got {}", seg1.width_mm);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn test_http_health_and_streamable_mcp() {
    let manager = Arc::new(Mutex::new(SessionManager::new(None, false, None)));
    let ct = tokio_util::sync::CancellationToken::new();
    let router = build_http_router(manager, true, ct.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    // Check GET /health
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut lines = BufReader::new(s).lines();
    let status_line = lines.next_line().await.unwrap().unwrap_or_default();
    assert!(status_line.contains("200 OK"), "unexpected health status: {status_line}");
    let mut full = String::new();
    while let Some(l) = lines.next_line().await.unwrap() {
        full.push_str(&l);
    }
    assert!(full.contains("\"service\":\"raptor-mcp\""), "health body: {full}");

    // Check POST /mcp initialize
    let init_body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": { "name": "test", "version": "0.1" }
        }
    })
    .to_string();
    let mut s2 = tokio::net::TcpStream::connect(addr).await.unwrap();
    s2.write_all(
        format!(
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{init_body}",
            init_body.len()
        )
        .as_bytes(),
    )
    .await
    .unwrap();
    let mut resp2 = String::new();
    tokio::io::AsyncReadExt::read_to_string(&mut s2, &mut resp2)
        .await
        .unwrap();
    assert!(resp2.contains("200 OK"), "unexpected /mcp response: {resp2}");
    assert!(resp2.contains("raptor-pcb-sim"), "missing server name in /mcp init: {resp2}");

    ct.cancel();
    server_task.abort();
}
