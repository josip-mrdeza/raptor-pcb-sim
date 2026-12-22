//! Non-blocking loopback HTTP client for pushing hot-reload / focus / re-sim notifications
//! to a running `raptor-app` desktop GUI window.

use pcb_core::BoundaryConditions;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

pub const DEFAULT_LIVE_SYNC_ADDR: &str = "127.0.0.1:47891";

/// JSON event delivered via `POST /reload` to `raptor-app`'s loopback listener.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveSyncEvent {
    /// `"reload"`, `"select"`, or `"view"`.
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcb_path: Option<String>,
    #[serde(default)]
    pub auto_sim: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_field: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_conditions: Option<BoundaryConditions>,
}

/// Sends a best-effort notification to `raptor-app` with a short `150 ms` timeout.
/// Returns `true` if the GUI acknowledged with HTTP 2xx, `false` otherwise (never blocks or errors).
pub fn notify_gui(addr: &str, event: &LiveSyncEvent) -> bool {
    let Ok(sock_addr) = addr.parse::<SocketAddr>() else {
        tracing::debug!("live_sync: invalid socket address '{addr}'");
        return false;
    };
    let Ok(body) = serde_json::to_vec(event) else {
        return false;
    };

    let Ok(mut stream) = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(150)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));

    let header = format!(
        "POST /reload HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    if stream.write_all(header.as_bytes()).is_err() || stream.write_all(&body).is_err() {
        return false;
    }
    let _ = stream.flush();

    let mut resp = [0u8; 64];
    let n = stream.read(&mut resp).unwrap_or(0);
    if n == 0 {
        return false;
    }
    let head = String::from_utf8_lossy(&resp[..n]);
    head.starts_with("HTTP/1.1 2") || head.starts_with("HTTP/1.0 2")
}

/// Probes whether `raptor-app`'s loopback listener is reachable.
pub fn probe_gui(addr: &str) -> bool {
    let Ok(sock_addr) = addr.parse::<SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(120)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(150)));
    let req = format!("GET /status HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut resp = [0u8; 64];
    let n = stream.read(&mut resp).unwrap_or(0);
    if n == 0 {
        return false;
    }
    let head = String::from_utf8_lossy(&resp[..n]);
    head.starts_with("HTTP/1.1 2") || head.starts_with("HTTP/1.0 2")
}
