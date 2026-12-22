//! Lightweight loopback HTTP listener enabling `raptor-mcp` (or local scripts) to push
//! instant hot-reload, boundary-condition sync, focus, and re-sim notifications into an
//! already-open `raptor-app` window.

use crossbeam_channel::{Receiver, Sender, unbounded};
use pcb_core::BoundaryConditions;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

pub const DEFAULT_LIVE_SYNC_ADDR: &str = "127.0.0.1:47891";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveSyncCommand {
    /// `"reload"`, `"select"`, or `"view"`.
    pub action: String,
    #[serde(default)]
    pub pcb_path: Option<String>,
    #[serde(default)]
    pub auto_sim: bool,
    #[serde(default)]
    pub solver: Option<String>,
    #[serde(default)]
    pub active_field: Option<String>,
    #[serde(default)]
    pub focus_ref: Option<String>,
    #[serde(default)]
    pub boundary_conditions: Option<BoundaryConditions>,
}

/// Spawns a non-blocking background HTTP listener on `addr` (or `RAPTOR_LIVE_ADDR`).
/// Returns `(bound_addr, receiver)` if binding succeeded, or `None` if port is busy.
pub fn spawn_listener(
    addr_override: Option<&str>,
    ctx: egui::Context,
) -> Option<(SocketAddr, Receiver<LiveSyncCommand>)> {
    let addr = addr_override
        .map(str::to_string)
        .or_else(|| std::env::var("RAPTOR_LIVE_ADDR").ok())
        .unwrap_or_else(|| DEFAULT_LIVE_SYNC_ADDR.to_string());

    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            tracing::info!("Live sync listener unavailable on {addr} ({e}); file-mtime watch remains active");
            return None;
        }
    };
    let bound = listener.local_addr().ok()?;
    let (tx, rx) = unbounded::<LiveSyncCommand>();

    thread::Builder::new()
        .name("raptor-live-sync".into())
        .spawn(move || {
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => handle_connection(stream, &tx, &ctx),
                    Err(e) => {
                        tracing::debug!("live_sync accept error: {e}");
                        break;
                    }
                }
            }
        })
        .ok()?;

    tracing::info!("Live sync listener active on http://{bound} (/status, /reload)");
    Some((bound, rx))
}

fn handle_connection(
    mut stream: TcpStream,
    tx: &Sender<LiveSyncCommand>,
    ctx: &egui::Context,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));

    let mut buf = vec![0u8; 64 * 1024];
    let mut total = 0usize;
    let header_end = loop {
        match stream.read(&mut buf[total..]) {
            Ok(0) => break None,
            Ok(n) => {
                total += n;
                if let Some(pos) = find_header_end(&buf[..total]) {
                    break Some(pos);
                }
                if total == buf.len() {
                    break None;
                }
            }
            Err(_) => break None,
        }
    };

    let Some(hdr_end) = header_end else {
        let _ = write_http_response(&mut stream, "400 Bad Request", r#"{"ok":false,"error":"bad request"}"#);
        return;
    };

    let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]);
    let first_line = hdr_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    if method == "GET" && path == "/status" {
        let _ = write_http_response(&mut stream, "200 OK", r#"{"ok":true,"service":"raptor-app"}"#);
        return;
    }

    if method != "POST" || path != "/reload" {
        let _ = write_http_response(&mut stream, "404 Not Found", r#"{"ok":false,"error":"not found"}"#);
        return;
    }

    let content_len = hdr_str
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0)
        .min(2 * 1024 * 1024);

    let body_start = hdr_end + 4;
    let mut body = buf[body_start..total].to_vec();
    while body.len() < content_len {
        let mut chunk = vec![0u8; (content_len - body.len()).min(16 * 1024)];
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
        }
    }
    if body.len() > content_len && content_len > 0 {
        body.truncate(content_len);
    }

    match serde_json::from_slice::<LiveSyncCommand>(&body) {
        Ok(cmd) => {
            let _ = tx.send(cmd);
            ctx.request_repaint();
            let _ = write_http_response(&mut stream, "200 OK", r#"{"ok":true}"#);
        }
        Err(e) => {
            let msg = format!(r#"{{"ok":false,"error":{}}}"#, serde_json::json!(e.to_string()));
            let _ = write_http_response(&mut stream, "400 Bad Request", &msg);
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn write_http_response(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_sync_loopback_roundtrip() {
        let ctx = egui::Context::default();
        let (addr, rx) = spawn_listener(Some("127.0.0.1:0"), ctx).expect("bind loopback");

        let mut get = TcpStream::connect(addr).unwrap();
        get.write_all(format!("GET /status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes())
            .unwrap();
        let mut resp = String::new();
        get.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "unexpected status response: {resp}");

        let payload = r#"{"action":"reload","pcb_path":"demo.kicad_pcb","auto_sim":true,"focus_ref":"Q1"}"#;
        let mut post = TcpStream::connect(addr).unwrap();
        post.write_all(
            format!(
                "POST /reload HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
            .as_bytes(),
        )
        .unwrap();
        let mut post_resp = String::new();
        post.read_to_string(&mut post_resp).unwrap();
        assert!(post_resp.starts_with("HTTP/1.1 200 OK"), "unexpected post response: {post_resp}");

        let cmd = rx.recv_timeout(Duration::from_secs(1)).expect("expected LiveSyncCommand");
        assert_eq!(cmd.action, "reload");
        assert_eq!(cmd.pcb_path.as_deref(), Some("demo.kicad_pcb"));
        assert!(cmd.auto_sim);
        assert_eq!(cmd.focus_ref.as_deref(), Some("Q1"));
    }
}
