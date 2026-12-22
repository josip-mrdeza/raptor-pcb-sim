//! Headless Model Context Protocol (MCP) server for iterative KiCad 10 and Raptor PCB
//! multiphysics prototyping, built on the official `rmcp` v3.17 SDK.

pub mod heatmap_png;
pub mod kicad_cli;
pub mod live_sync;
pub mod patch;
pub mod server;
pub mod session;

#[cfg(test)]
mod tests;

pub use server::{RaptorMcpServer, ServerOptions, build_http_router};
pub use session::{BoardSession, SessionManager, SimSnapshotSummary};
