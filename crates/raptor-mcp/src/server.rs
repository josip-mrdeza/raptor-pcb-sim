//! Official `rmcp` v3.17 MCP server exposing 23 KiCad 10 + Raptor PCB multiphysics prototyping tools.

use crate::heatmap_png;
use crate::kicad_cli;
use crate::live_sync::{self, DEFAULT_LIVE_SYNC_ADDR, LiveSyncEvent};
use crate::patch::{self, ComponentPatchEdit, TraceWidthEdit};
use crate::session::SessionManager;
use axum::Router;
use axum::response::Json as AxumJson;
use axum::routing::get;
use pcb_core::{
    CancellationToken, ColormapKind, CurrentLoad, ElementId, FieldQuantity, HeatmapScaleMode,
    LoadWaveform, NetClassHint, Probe, ProbeAggregation, ProbeScope, VoltageSource,
    downsample_lttb, export_pin_csv,
};
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::tool::ToolCallContext;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData as McpError, ServerHandler, tool, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sim_engine::{
    IrDropConfig, MnaConfig, ThermalConfig, describe_footprint_electrical_model, evaluate_probes,
    extract_circuit_from_project, solve_coupled_thermal_with_mna, solve_ir_drop,
    solve_transient_mna,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ServerOptions {
    pub compact_schemas: bool,
    pub read_only: bool,
    pub workspace_root: Option<PathBuf>,
    pub live_sync_addr: Option<String>,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            compact_schemas: false,
            read_only: false,
            workspace_root: None,
            live_sync_addr: Some(DEFAULT_LIVE_SYNC_ADDR.to_string()),
        }
    }
}

#[derive(Clone)]
pub struct RaptorMcpServer {
    pub manager: Arc<Mutex<SessionManager>>,
    pub compact_schemas: bool,
    pub tool_router: ToolRouter<Self>,
}

fn default_session_id() -> String {
    "default".to_string()
}
fn default_true() -> bool {
    true
}
fn default_limit_50() -> usize {
    50
}
fn default_max_points() -> usize {
    32
}

fn ok_json(val: Value) -> CallToolResponse {
    let text = serde_json::to_string(&val).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
    CallToolResult::success(vec![ContentBlock::text(text)]).into()
}

fn err_text(msg: impl Into<String>) -> CallToolResponse {
    CallToolResult::error(vec![ContentBlock::text(msg.into())]).into()
}

fn res_to_response(res: Result<Value, String>) -> CallToolResponse {
    match res {
        Ok(v) => ok_json(v),
        Err(e) => err_text(e),
    }
}

fn parse_field_quantity(raw: &str) -> Result<FieldQuantity, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "temp_c" | "temperature" | "temp" | "t" => Ok(FieldQuantity::TemperatureC),
        "voltage_v" | "voltage" | "v" => Ok(FieldQuantity::VoltageV),
        "drop_mv" | "voltage_drop" | "voltage_drop_mv" | "dv" => Ok(FieldQuantity::VoltageDropMv),
        "current_a" | "current" | "i" => Ok(FieldQuantity::CurrentA),
        "j_a_mm2" | "current_density" | "j" => Ok(FieldQuantity::CurrentDensityAMm2),
        "power_mw_mm3" | "power_density" | "power" | "p" => Ok(FieldQuantity::PowerDensityMwMm3),
        other => Err(format!(
            "Unknown field '{other}'. Valid: temp_c, voltage_v, drop_mv, current_a, j_a_mm2, power_mw_mm3"
        )),
    }
}

fn parse_colormap(raw: Option<&str>) -> ColormapKind {
    match raw.unwrap_or("inferno").trim().to_ascii_lowercase().as_str() {
        "plasma" => ColormapKind::Plasma,
        "viridis" => ColormapKind::Viridis,
        "coolwarm" | "cool_warm" => ColormapKind::CoolWarm,
        _ => ColormapKind::Inferno,
    }
}

fn parse_aggregation(raw: Option<&str>) -> ProbeAggregation {
    match raw.unwrap_or("max").trim().to_ascii_lowercase().as_str() {
        "mean" | "avg" => ProbeAggregation::Mean,
        "min" => ProbeAggregation::Min,
        "rms" => ProbeAggregation::Rms,
        "integral" | "flux" => ProbeAggregation::IntegralFlux,
        _ => ProbeAggregation::PeakMax,
    }
}

fn parse_waveform(raw: Option<&str>) -> LoadWaveform {
    let Some(s) = raw else {
        return LoadWaveform::Constant;
    };
    let lower = s.trim().to_ascii_lowercase();
    if lower == "constant" || lower == "dc" || lower.is_empty() {
        LoadWaveform::Constant
    } else if let Some(rest) = lower.strip_prefix("step:") {
        let t_on_s = rest.parse::<f32>().unwrap_or(1e-3);
        LoadWaveform::Step { t_on_s }
    } else if let Some(rest) = lower.strip_prefix("ramp:") {
        let t_rise_s = rest.parse::<f32>().unwrap_or(500e-6);
        LoadWaveform::Ramp { t_rise_s }
    } else if let Some(rest) = lower.strip_prefix("pulse:") {
        let mut parts = rest.split(',');
        let period_s = parts.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1e-3);
        let duty = parts.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(0.5);
        LoadWaveform::Pulse { period_s, duty }
    } else if let Some(rest) = lower.strip_prefix("sine:") {
        let mut parts = rest.split(',');
        let freq_hz = parts.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1000.0);
        let offset = parts.next().and_then(|x| x.parse::<f32>().ok()).unwrap_or(1.0);
        LoadWaveform::Sine { freq_hz, offset }
    } else {
        LoadWaveform::Constant
    }
}

fn round3(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

fn round4_f64(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn element_id_string(eid: ElementId) -> String {
    match eid {
        ElementId::Footprint(id) => format!("footprint:{id}"),
        ElementId::Pad(id) => format!("pad:{id}"),
        ElementId::Segment(id) => format!("segment:{id}"),
        ElementId::Arc(id) => format!("arc:{id}"),
        ElementId::Via(id) => format!("via:{id}"),
        ElementId::Zone(id) => format!("zone:{id}"),
        ElementId::BoardSubstrate => "substrate".to_string(),
        ElementId::Probe(id) => format!("probe:{id}"),
    }
}

// ============================================================================
// Tool Parameter Structs
// ============================================================================

#[derive(Debug, Deserialize, JsonSchema)]
pub struct LoadProjectParams {
    /// Path to a KiCad `.kicad_pcb` file.
    pub pcb_path: String,
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default = "default_true")]
    pub auto_schematic: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SessionOnlyParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct QueryComponentsParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub ref_filter: Option<String>,
    #[serde(default)]
    pub net_filter: Option<String>,
    #[serde(default)]
    pub prefix: Option<String>,
    #[serde(default)]
    pub include_dnp: bool,
    #[serde(default = "default_limit_50")]
    pub limit: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct QueryNetsAndTracesParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub net_name: Option<String>,
    #[serde(default)]
    pub min_current_a: Option<f32>,
    /// Sort traces by: `r_ohm`, `length`, `current`, `peak_current`, `width`.
    #[serde(default)]
    pub sort_by: Option<String>,
    #[serde(default = "default_limit_50")]
    pub limit: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetVoltageSourceParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub net_name: Option<String>,
    #[serde(default)]
    pub pad_id: Option<u32>,
    #[serde(default)]
    pub name: Option<String>,
    pub voltage_v: f32,
    #[serde(default)]
    pub series_r_ohm: Option<f32>,
    /// Waveform: `constant`, `step:<t_on_s>`, `ramp:<t_rise_s>`, `pulse:<period_s>,<duty>`, `sine:<freq_hz>,<offset>`.
    #[serde(default)]
    pub waveform: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub remove: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetCurrentLoadParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub net_name: Option<String>,
    #[serde(default)]
    pub pad_id: Option<u32>,
    #[serde(default)]
    pub return_pad_id: Option<u32>,
    #[serde(default)]
    pub name: Option<String>,
    pub current_a: f32,
    #[serde(default)]
    pub is_source: bool,
    #[serde(default)]
    pub waveform: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub remove: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct OverrideComponentParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub reference: String,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub esr_ohm: Option<f64>,
    #[serde(default)]
    pub dcr_ohm: Option<f64>,
    #[serde(default)]
    pub rds_on_ohm: Option<f64>,
    /// `AUTO`, `ON`, or `OFF`.
    #[serde(default)]
    pub mosfet_state: Option<String>,
    #[serde(default)]
    pub tdp_w: Option<f32>,
    #[serde(default)]
    pub dnp: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SetSimConfigParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub cell_size_mm: Option<f32>,
    #[serde(default)]
    pub duration_s: Option<f32>,
    #[serde(default)]
    pub ambient_c: Option<f32>,
    #[serde(default)]
    pub h_top: Option<f32>,
    #[serde(default)]
    pub h_bottom: Option<f32>,
    #[serde(default)]
    pub vram_pct: Option<u32>,
    #[serde(default)]
    pub mna_source_rise_us: Option<f32>,
    #[serde(default)]
    pub mna_start_from_dc_op: Option<bool>,
    #[serde(default)]
    pub mna_window_ms: Option<f32>,
    #[serde(default)]
    pub mna_max_steps: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RunMnaParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub pin_baseline_name: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RunIrDropParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub cell_size_mm: Option<f32>,
    #[serde(default)]
    pub pin_baseline_name: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RunCoupledParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub cell_size_mm: Option<f32>,
    #[serde(default)]
    pub duration_s: Option<f32>,
    #[serde(default)]
    pub pin_baseline_name: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetPinWaveformsParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub reference: String,
    #[serde(default)]
    pub pin_number: Option<String>,
    #[serde(default = "default_max_points")]
    pub max_points: usize,
    #[serde(default)]
    pub transient_only: bool,
    #[serde(default)]
    pub export_csv_path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetTraceWaveformsParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    /// `segment`, `arc`, or `via`.
    pub element_type: String,
    pub id: u32,
    #[serde(default = "default_max_points")]
    pub max_points: usize,
    #[serde(default)]
    pub transient_only: bool,
    #[serde(default)]
    pub export_csv_path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbeSpec {
    pub name: String,
    pub x_mm: f32,
    pub y_mm: f32,
    /// Copper layer index (0 = F.Cu) or `"all"` for 3D sphere.
    #[serde(default)]
    pub layer: Option<usize>,
    #[serde(default = "default_probe_radius")]
    pub radius_mm: f32,
    /// `temp_c`, `voltage_v`, `drop_mv`, `current_a`, `j_a_mm2`, `power_mw_mm3`.
    pub field: String,
    /// `max`, `mean`, `min`, `rms`, `integral`.
    #[serde(default)]
    pub aggregation: Option<String>,
}

fn default_probe_radius() -> f32 {
    1.5
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PlaceAndEvalProbesParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub probes: Vec<ProbeSpec>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CheckDesignRulesParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default = "default_max_temp_c")]
    pub max_temp_c: f32,
    #[serde(default = "default_max_drop_pct")]
    pub max_drop_pct: f32,
    #[serde(default = "default_max_j")]
    pub max_j_a_mm2: f32,
    #[serde(default = "default_max_cap_inrush")]
    pub max_cap_inrush_a: f32,
    #[serde(default = "default_ipc_dt")]
    pub ipc2152_dt_c: f32,
}

fn default_max_temp_c() -> f32 {
    85.0
}
fn default_max_drop_pct() -> f32 {
    5.0
}
fn default_max_j() -> f32 {
    25.0
}
fn default_max_cap_inrush() -> f32 {
    10.0
}
fn default_ipc_dt() -> f32 {
    20.0
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CompareSimulationsParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    /// Baseline snapshot name or `"prev"`.
    #[serde(default = "default_prev")]
    pub baseline_name: String,
    /// Optional target snapshot name (defaults to latest simulation).
    #[serde(default)]
    pub target_name: Option<String>,
}

fn default_prev() -> String {
    "prev".to_string()
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct KicadDrcParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub pcb_path: Option<String>,
    #[serde(default)]
    pub severity_filter: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct KicadErcParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub sch_path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct KicadExportFabParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub out_dir: String,
    #[serde(default = "default_fab_formats")]
    pub formats: Vec<String>,
}

fn default_fab_formats() -> Vec<String> {
    vec!["gerber".into(), "drill".into(), "bom".into()]
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ComponentEditInput {
    pub reference: String,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub esr: Option<String>,
    #[serde(default)]
    pub dcr: Option<String>,
    #[serde(default)]
    pub rds_on: Option<String>,
    #[serde(default)]
    pub tdp_w: Option<String>,
    #[serde(default)]
    pub dnp: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PatchComponentValuesParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub edits: Vec<ComponentEditInput>,
    #[serde(default)]
    pub dry_run: bool,
    /// Default `true`: overwrite in place with `.bak` backup after `kicad-io` validation.
    #[serde(default = "default_true")]
    pub in_place: bool,
    #[serde(default = "default_true")]
    pub sync_schematic: bool,
    #[serde(default = "default_true")]
    pub create_backup: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct TraceEditInput {
    #[serde(default)]
    pub segment_id: Option<u32>,
    #[serde(default)]
    pub net_name: Option<String>,
    pub width_mm: f32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PatchTraceWidthsParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    pub edits: Vec<TraceEditInput>,
    #[serde(default)]
    pub dry_run: bool,
    /// Default `true`: overwrite in place with `.bak` backup after `kicad-io` validation.
    #[serde(default = "default_true")]
    pub in_place: bool,
    #[serde(default = "default_true")]
    pub create_backup: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RenderHeatmapPngParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    /// `temp_c`, `voltage_v`, `drop_mv`, `current_a`, `j_a_mm2`, `power_mw_mm3`.
    pub field: String,
    /// Copper layer index (0 = F.Cu).
    #[serde(default)]
    pub layer: usize,
    #[serde(default)]
    pub colormap: Option<String>,
    /// Scale mode: `"auto"`/`"percentile"` (P99.5, default) or `"full"`.
    #[serde(default)]
    pub scale_mode: Option<String>,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default)]
    pub return_base64: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SyncLiveGuiParams {
    #[serde(default = "default_session_id")]
    pub session_id: String,
    #[serde(default)]
    pub auto_sim: bool,
    #[serde(default)]
    pub active_field: Option<String>,
    #[serde(default)]
    pub focus_ref: Option<String>,
}

// ============================================================================
// Tool Implementation
// ============================================================================

#[tool_router]
impl RaptorMcpServer {
    pub fn new(options: ServerOptions) -> Self {
        let manager = Arc::new(Mutex::new(SessionManager::new(
            options.workspace_root,
            options.read_only,
            options.live_sync_addr,
        )));
        Self::with_shared_manager(manager, options.compact_schemas)
    }

    pub fn with_shared_manager(manager: Arc<Mutex<SessionManager>>, compact_schemas: bool) -> Self {
        Self {
            manager,
            compact_schemas,
            tool_router: Self::tool_router(),
        }
    }

    fn notify_if_configured(&self, event: LiveSyncEvent) -> bool {
        let addr = self
            .manager
            .lock()
            .ok()
            .and_then(|m| m.live_sync_addr.clone());
        match addr {
            Some(a) => live_sync::notify_gui(&a, &event),
            None => false,
        }
    }

    // ---------- Group A: Project & Inspection ----------

    #[tool(description = "Load a KiCad .kicad_pcb file (auto-loading sibling/hierarchical .kicad_sch files and inferring power rails/sources) into a persistent simulation session.")]
    async fn load_project(&self, Parameters(p): Parameters<LoadProjectParams>) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<(Value, String), String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let (sess, merged) = g.load_project(&p.session_id, &p.pcb_path, p.auto_schematic)?;
            let proj = &sess.project;
            let (mn, mx) = proj.board_bounds_mm();
            let rails: Vec<Value> = proj
                .nets
                .iter()
                .filter(|n| n.hint != NetClassHint::Signal)
                .map(|n| json!({"id": n.id, "name": n.name, "kind": format!("{:?}", n.hint)}))
                .collect();
            let sources: Vec<Value> = proj
                .boundary_conditions
                .voltage_sources
                .iter()
                .map(|vs| {
                    json!({
                        "name": vs.name,
                        "net": proj.net_name(vs.net_id),
                        "voltage_v": vs.voltage_v,
                        "series_r_ohm": vs.series_resistance_ohm,
                        "enabled": vs.enabled,
                    })
                })
                .collect();
            let loads: Vec<Value> = proj
                .boundary_conditions
                .current_loads
                .iter()
                .map(|ld| {
                    json!({
                        "name": ld.name,
                        "net": proj.net_name(ld.net_id),
                        "current_a": ld.current_a,
                        "is_source": ld.is_source,
                        "enabled": ld.enabled,
                    })
                })
                .collect();
            let pcb_str = sess.pcb_path.display().to_string();
            let val = json!({
                "session_id": p.session_id,
                "name": proj.name,
                "pcb_path": pcb_str,
                "kicad_version": proj.kicad_version,
                "board_size_mm": [round3(mx[0] - mn[0]), round3(mx[1] - mn[1])],
                "thickness_mm": round3(proj.stackup.total_thickness_mm),
                "copper_layers": proj.stackup.copper_layers().iter().map(|l| json!({"name": l.name, "thickness_mm": l.thickness_mm})).collect::<Vec<_>>(),
                "counts": {
                    "nets": proj.nets.len().saturating_sub(1),
                    "footprints": proj.footprints.len(),
                    "pads": proj.pads.len(),
                    "segments": proj.segments.len(),
                    "arcs": proj.arcs.len(),
                    "vias": proj.vias.len(),
                    "zones": proj.zones.len(),
                },
                "schematics_loaded": sess.sch_files.iter().map(|s| s.display().to_string()).collect::<Vec<_>>(),
                "schematic_symbols_merged": merged,
                "power_rails": rails,
                "inferred_voltage_sources": sources,
                "inferred_current_loads": loads,
                "warnings": proj.warnings,
            });
            Ok((val, pcb_str))
        })
        .await
        .map_err(|e| format!("join error: {e}"));

        match res {
            Ok(Ok((mut val, pcb_str))) => {
                let synced = self.notify_if_configured(LiveSyncEvent {
                    action: "reload".into(),
                    pcb_path: Some(pcb_str),
                    auto_sim: false,
                    ..Default::default()
                });
                val["gui_hot_reloaded"] = json!(synced);
                ok_json(val)
            }
            Ok(Err(e)) => err_text(e),
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Get stackup thicknesses, power/GND rails, connectors, copper pours, active boundary conditions, and extracted MNA circuit summary.")]
    async fn get_board_summary(
        &self,
        Parameters(p): Parameters<SessionOnlyParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &sess.project;
            let circuit = extract_circuit_from_project(proj);
            let connectors: Vec<Value> = proj
                .footprints
                .iter()
                .filter(|f| f.is_connector())
                .map(|f| {
                    let pins: Vec<Value> = proj
                        .pads
                        .iter()
                        .filter(|pd| pd.footprint_id == f.id)
                        .map(|pd| {
                            json!({
                                "pin": pd.number,
                                "pad_id": pd.id,
                                "net": proj.net_name(pd.net_id),
                            })
                        })
                        .collect();
                    json!({"ref": f.reference, "value": f.value, "pos_mm": f.pos_mm, "pins": pins})
                })
                .collect();
            let zones: Vec<Value> = proj
                .zones
                .iter()
                .filter(|z| !z.is_keepout)
                .map(|z| {
                    json!({
                        "id": z.id,
                        "layer": z.layer_name,
                        "net": z.net_name,
                        "area_mm2": round3(z.area_mm2()),
                    })
                })
                .collect();
            Ok(json!({
                "session_id": sess.session_id,
                "name": proj.name,
                "pcb_path": sess.pcb_path.display().to_string(),
                "reload_count": sess.reload_count,
                "mna_circuit_summary": circuit.summary,
                "mna_warnings": circuit.warnings,
                "stackup_layers": proj.stackup.copper_layers().iter().map(|l| json!({
                    "name": l.name,
                    "thickness_mm": l.thickness_mm,
                    "z_bottom_mm": round3(l.z_bottom_mm),
                    "z_top_mm": round3(l.z_top_mm),
                })).collect::<Vec<_>>(),
                "connectors": connectors,
                "copper_pours": zones,
                "boundary_conditions": {
                    "voltage_sources": proj.boundary_conditions.voltage_sources,
                    "current_loads": proj.boundary_conditions.current_loads,
                    "thermal_env": proj.boundary_conditions.thermal_env,
                },
                "sim_defaults": sess.sim_defaults,
                "has_mna_result": sess.active_mna().is_some(),
                "has_ir_result": sess.active_ir().is_some(),
                "has_thermal_result": sess.last_thermal.is_some(),
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Query PCB components with optional ref/net/prefix filters, returning electrical model badges, values, positions, TDP, and logical pin-to-net mappings.")]
    async fn query_components(
        &self,
        Parameters(p): Parameters<QueryComponentsParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &sess.project;
            let ref_f = p.ref_filter.as_deref().map(str::to_ascii_lowercase);
            let net_f = p.net_filter.as_deref().map(str::to_ascii_lowercase);
            let pfx_f = p.prefix.as_deref().map(str::to_ascii_uppercase);
            let limit = p.limit.clamp(1, 300);

            let mut items = Vec::new();
            let mut total_matched = 0usize;
            for fp in &proj.footprints {
                if !p.include_dnp && fp.dnp {
                    continue;
                }
                if let Some(rf) = &ref_f
                    && !fp.reference.to_ascii_lowercase().contains(rf)
                {
                    continue;
                }
                if let Some(pf) = &pfx_f
                    && !fp.reference.to_ascii_uppercase().starts_with(pf)
                {
                    continue;
                }
                let lpins = fp.logical_pins(&proj.pads);
                if let Some(nf) = &net_f
                    && !lpins
                        .iter()
                        .any(|lp| proj.net_name(lp.net_id).to_ascii_lowercase().contains(nf))
                {
                    continue;
                }
                total_matched += 1;
                if items.len() >= limit {
                    continue;
                }
                let model = describe_footprint_electrical_model(proj, fp);
                let pins: Vec<Value> = lpins
                    .iter()
                    .take(24)
                    .map(|lp| {
                        json!({
                            "pin": lp.pin_number,
                            "net": proj.net_name(lp.net_id),
                            "pads": lp.pad_count,
                        })
                    })
                    .collect();
                items.push(json!({
                    "ref": fp.reference,
                    "value": fp.value,
                    "symbol": fp.symbol_lib_id,
                    "footprint": fp.library_id,
                    "layer": fp.layer_name,
                    "pos_mm": [round3(fp.pos_mm[0]), round3(fp.pos_mm[1])],
                    "tdp_w": round3(fp.power_dissipation_w),
                    "dnp": fp.dnp,
                    "mna_model": model,
                    "pins": pins,
                }));
            }
            Ok(json!({
                "total_matched": total_matched,
                "returned": items.len(),
                "components": items,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Query PCB nets, trace segments, and vias with estimated copper R/L and (after solving) settled/peak current, voltage, current density J, and Joule power loss.")]
    async fn query_nets_and_traces(
        &self,
        Parameters(p): Parameters<QueryNetsAndTracesParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &sess.project;
            let ir = sess.active_ir();
            let mna = sess.active_mna();
            let net_f = p.net_name.as_deref().map(str::to_ascii_lowercase);
            let limit = p.limit.clamp(1, 300);

            let layer_t_mm = |layer: &str| -> f32 {
                proj.stackup
                    .copper_layer_by_name(layer)
                    .map(|l| l.thickness_mm)
                    .unwrap_or(0.035)
                    .max(0.005)
            };

            let mut traces: Vec<(f32, Value)> = Vec::new();
            for seg in &proj.segments {
                let nname = proj.net_name(seg.net_id);
                if let Some(nf) = &net_f
                    && !nname.to_ascii_lowercase().contains(nf)
                {
                    continue;
                }
                let len_mm = seg.length_mm();
                let t_mm = layer_t_mm(&seg.layer_name);
                let area_mm2 = (seg.width_mm.max(0.05) * t_mm).max(1e-4);
                let r_mohm = (1.72e-5_f32 * (len_mm * 1e-3) / (area_mm2 * 1e-6)) * 1000.0;
                let eid = ElementId::Segment(seg.id);
                let m = ir.and_then(|r| r.element_metrics.get(&eid));
                let cur_a = m
                    .and_then(|x| x.current_a)
                    .or_else(|| mna.and_then(|mn| mn.branch_settled_current_a.get(&eid).copied()));
                let pk_a = m
                    .and_then(|x| x.peak_current_a)
                    .or_else(|| mna.and_then(|mn| mn.branch_peak_current_a.get(&eid).copied()));
                let j_val = m
                    .and_then(|x| x.current_density_a_mm2)
                    .or_else(|| cur_a.map(|i| i.abs() / area_mm2));
                let v_val = m
                    .and_then(|x| x.voltage_v)
                    .or_else(|| mna.and_then(|mn| mn.branch_settled_voltage_v.get(&eid).copied()));
                let p_mw = m
                    .and_then(|x| x.power_loss_mw)
                    .or_else(|| mna.and_then(|mn| mn.branch_rms_power_w.get(&eid).map(|w| w * 1000.0)));

                if let Some(min_i) = p.min_current_a {
                    let eff_i = pk_a.unwrap_or(0.0).abs().max(cur_a.unwrap_or(0.0).abs());
                    if eff_i < min_i {
                        continue;
                    }
                }

                let sort_key = match p.sort_by.as_deref().unwrap_or("peak_current") {
                    "r_ohm" | "r" => r_mohm,
                    "length" => len_mm,
                    "width" => -seg.width_mm,
                    "current" => cur_a.unwrap_or(0.0).abs(),
                    _ => pk_a.unwrap_or(cur_a.unwrap_or(0.0)).abs(),
                };

                traces.push((
                    sort_key,
                    json!({
                        "type": "segment",
                        "id": seg.id,
                        "net": nname,
                        "layer": seg.layer_name,
                        "width_mm": round3(seg.width_mm),
                        "length_mm": round3(len_mm),
                        "est_r_mohm": round3(r_mohm),
                        "current_a": cur_a.map(round3),
                        "peak_current_a": pk_a.map(round3),
                        "j_a_mm2": j_val.map(round3),
                        "voltage_v": v_val.map(round3),
                        "power_mw": p_mw.map(round3),
                    }),
                ));
            }
            traces.sort_by(|a, b| b.0.total_cmp(&a.0));
            let total_traces = traces.len();
            let top_traces: Vec<Value> = traces.into_iter().take(limit).map(|(_, v)| v).collect();

            let nets: Vec<Value> = proj
                .nets
                .iter()
                .filter(|n| n.id != 0)
                .filter(|n| {
                    net_f
                        .as_deref()
                        .is_none_or(|nf| n.name.to_ascii_lowercase().contains(nf))
                })
                .take(limit)
                .map(|n| {
                    json!({
                        "id": n.id,
                        "name": n.name,
                        "kind": format!("{:?}", n.hint),
                        "settled_v": mna.and_then(|mn| mn.net_voltages_v.get(&n.id).copied()).map(round3),
                    })
                })
                .collect();

            Ok(json!({
                "nets": nets,
                "total_matching_traces": total_traces,
                "traces": top_traces,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    // ---------- Group B: Boundary Conditions & Param Tuning ----------

    #[tool(description = "Add, update, toggle, or remove an in-memory voltage source without modifying KiCad files.")]
    async fn set_voltage_source(
        &self,
        Parameters(p): Parameters<SetVoltageSourceParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<(Value, String, pcb_core::BoundaryConditions), String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &mut sess.project;

            let (net_id, footprint_id, pad_id) = if let Some(pid) = p.pad_id {
                let pad = proj
                    .pads
                    .iter()
                    .find(|pd| pd.id == pid)
                    .ok_or_else(|| format!("Pad id {pid} not found"))?;
                (pad.net_id, Some(pad.footprint_id), Some(pad.id))
            } else if let Some(nname) = &p.net_name {
                let net = proj
                    .nets
                    .iter()
                    .find(|n| n.name.eq_ignore_ascii_case(nname))
                    .ok_or_else(|| format!("Net '{nname}' not found"))?;
                (net.id, None, None)
            } else {
                return Err("Specify either net_name or pad_id".into());
            };

            if p.remove {
                proj.boundary_conditions.voltage_sources.retain(|vs| {
                    if let Some(pid) = pad_id {
                        vs.pad_id != Some(pid)
                    } else {
                        vs.net_id != net_id
                    }
                });
            } else {
                let wf = parse_waveform(p.waveform.as_deref());
                let src_name = p
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("{} ({:.2}V)", proj.net_name(net_id), p.voltage_v));
                if let Some(existing) = proj.boundary_conditions.voltage_sources.iter_mut().find(|vs| {
                    if pad_id.is_some() {
                        vs.pad_id == pad_id
                    } else {
                        vs.net_id == net_id && vs.pad_id.is_none()
                    }
                }) {
                    existing.voltage_v = p.voltage_v;
                    if let Some(r) = p.series_r_ohm {
                        existing.series_resistance_ohm = r.max(0.0);
                    }
                    existing.waveform = wf;
                    existing.enabled = p.enabled;
                    existing.name = src_name;
                } else {
                    proj.boundary_conditions.voltage_sources.push(VoltageSource {
                        name: src_name,
                        net_id,
                        footprint_id,
                        pad_id,
                        voltage_v: p.voltage_v,
                        series_resistance_ohm: p.series_r_ohm.unwrap_or(0.05).max(0.0),
                        waveform: wf,
                        enabled: p.enabled,
                    });
                }
            }

            let bc = proj.boundary_conditions.clone();
            let pcb_str = sess.pcb_path.display().to_string();
            let val = json!({
                "voltage_sources": bc.voltage_sources,
                "count": bc.voltage_sources.len(),
            });
            sess.mark_project_dirty(false);
            Ok((val, pcb_str, bc))
        })
        .await
        .map_err(|e| format!("join error: {e}"));

        match res {
            Ok(Ok((mut val, pcb_str, bc))) => {
                let synced = self.notify_if_configured(LiveSyncEvent {
                    action: "view".into(),
                    pcb_path: Some(pcb_str),
                    boundary_conditions: Some(bc),
                    ..Default::default()
                });
                val["gui_synced"] = json!(synced);
                ok_json(val)
            }
            Ok(Err(e)) => err_text(e),
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Add, update, toggle, or remove an in-memory current load or source without modifying KiCad files.")]
    async fn set_current_load(
        &self,
        Parameters(p): Parameters<SetCurrentLoadParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<(Value, String, pcb_core::BoundaryConditions), String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &mut sess.project;

            let (net_id, footprint_id, pad_id) = if let Some(pid) = p.pad_id {
                let pad = proj
                    .pads
                    .iter()
                    .find(|pd| pd.id == pid)
                    .ok_or_else(|| format!("Pad id {pid} not found"))?;
                (pad.net_id, Some(pad.footprint_id), Some(pad.id))
            } else if let Some(nname) = &p.net_name {
                let net = proj
                    .nets
                    .iter()
                    .find(|n| n.name.eq_ignore_ascii_case(nname))
                    .ok_or_else(|| format!("Net '{nname}' not found"))?;
                (net.id, None, None)
            } else {
                return Err("Specify either net_name or pad_id".into());
            };

            if p.remove {
                proj.boundary_conditions.current_loads.retain(|ld| {
                    if let Some(pid) = pad_id {
                        ld.pad_id != Some(pid)
                    } else {
                        ld.net_id != net_id
                    }
                });
            } else {
                let wf = parse_waveform(p.waveform.as_deref());
                let name = p
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("{} ({:.2}A)", proj.net_name(net_id), p.current_a));
                if let Some(existing) = proj.boundary_conditions.current_loads.iter_mut().find(|ld| {
                    if pad_id.is_some() {
                        ld.pad_id == pad_id
                    } else {
                        ld.net_id == net_id && ld.pad_id.is_none()
                    }
                }) {
                    existing.current_a = p.current_a;
                    existing.return_pad_id = p.return_pad_id;
                    existing.is_source = p.is_source;
                    existing.waveform = wf;
                    existing.enabled = p.enabled;
                    existing.name = name;
                } else {
                    proj.boundary_conditions.current_loads.push(CurrentLoad {
                        name,
                        net_id,
                        footprint_id,
                        pad_id,
                        return_pad_id: p.return_pad_id,
                        is_source: p.is_source,
                        current_a: p.current_a,
                        waveform: wf,
                        enabled: p.enabled,
                    });
                }
            }

            let bc = proj.boundary_conditions.clone();
            let pcb_str = sess.pcb_path.display().to_string();
            let val = json!({
                "current_loads": bc.current_loads,
                "count": bc.current_loads.len(),
            });
            sess.mark_project_dirty(false);
            Ok((val, pcb_str, bc))
        })
        .await
        .map_err(|e| format!("join error: {e}"));

        match res {
            Ok(Ok((mut val, pcb_str, bc))) => {
                let synced = self.notify_if_configured(LiveSyncEvent {
                    action: "view".into(),
                    pcb_path: Some(pcb_str),
                    boundary_conditions: Some(bc),
                    ..Default::default()
                });
                val["gui_synced"] = json!(synced);
                ok_json(val)
            }
            Ok(Err(e)) => err_text(e),
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Temporarily override component electrical/thermal params (value, ESR, DCR, Rds_on, MOSFET state, TDP, DNP) in memory for fast what-if sweeps.")]
    async fn override_component_params(
        &self,
        Parameters(p): Parameters<OverrideComponentParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let fp = sess
                .project
                .footprint_by_ref_mut(&p.reference)
                .ok_or_else(|| format!("Component '{}' not found", p.reference))?;

            if let Some(v) = p.value {
                fp.value = v;
            }
            if let Some(esr) = p.esr_ohm {
                fp.properties.insert("Sim.ESR".into(), format!("{esr}R"));
            }
            if let Some(dcr) = p.dcr_ohm {
                fp.properties.insert("Sim.DCR".into(), format!("{dcr}R"));
            }
            if let Some(rds) = p.rds_on_ohm {
                fp.properties.insert("Sim.RdsOn".into(), format!("{rds}R"));
            }
            if let Some(state) = p.mosfet_state {
                let up = state.trim().to_ascii_uppercase();
                match up.as_str() {
                    "ON" | "OFF" | "AUTO" => {
                        fp.properties.insert("Sim.MosfetState".into(), up);
                    }
                    other => {
                        return Err(format!(
                            "Invalid mosfet_state '{other}'. Expected AUTO, ON, or OFF"
                        ));
                    }
                }
            }
            if let Some(tdp) = p.tdp_w {
                fp.power_dissipation_w = tdp.max(0.0);
            }
            if let Some(dnp) = p.dnp {
                fp.dnp = dnp;
            }

            let fp_snap = fp.clone();
            let model = describe_footprint_electrical_model(&sess.project, &fp_snap);
            sess.mark_project_dirty(false);
            Ok(json!({
                "ref": fp_snap.reference,
                "value": fp_snap.value,
                "tdp_w": fp_snap.power_dissipation_w,
                "dnp": fp_snap.dnp,
                "properties": fp_snap.properties,
                "mna_model": model,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Configure mesh resolution, thermal duration/ambient/convection, VRAM cap, and MNA transient solver settings for a session.")]
    async fn set_sim_config(
        &self,
        Parameters(p): Parameters<SetSimConfigParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            if let Some(c) = p.cell_size_mm {
                sess.sim_defaults.cell_size_mm = c.clamp(0.05, 5.0);
            }
            if let Some(d) = p.duration_s {
                sess.sim_defaults.thermal_duration_s = d.clamp(0.1, 3600.0);
            }
            if let Some(a) = p.ambient_c {
                sess.sim_defaults.thermal_ambient_c = a.clamp(-50.0, 150.0);
            }
            if let Some(h) = p.h_top {
                sess.sim_defaults.thermal_h_top = h.max(0.1);
            }
            if let Some(h) = p.h_bottom {
                sess.sim_defaults.thermal_h_bottom = h.max(0.1);
            }
            if let Some(v) = p.vram_pct {
                sess.vram_budget_pct = v.clamp(10, 95);
            }
            if let Some(r) = p.mna_source_rise_us {
                sess.sim_defaults.mna_source_rise_us = r.clamp(0.1, 50_000.0);
            }
            if let Some(dc) = p.mna_start_from_dc_op {
                sess.sim_defaults.mna_start_from_dc_op = dc;
            }
            if let Some(w) = p.mna_window_ms {
                sess.sim_defaults.mna_transient_window_ms = w.max(0.0);
            }
            if let Some(ms) = p.mna_max_steps {
                sess.sim_defaults.mna_max_steps = ms.clamp(10, 20_000);
            }

            let (mn, mx) = sess.project.board_bounds_mm();
            let cell = sess.sim_defaults.cell_size_mm;
            let nx = ((mx[0] - mn[0]).max(1.0) / cell).ceil() as usize;
            let ny = ((mx[1] - mn[1]).max(1.0) / cell).ceil() as usize;
            let nl = sess.project.copper_layer_count().max(1);
            Ok(json!({
                "sim_defaults": sess.sim_defaults,
                "vram_budget_pct": sess.vram_budget_pct,
                "estimated_grid": [nx, ny, nl],
                "estimated_cells": nx * ny * nl,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    // ---------- Group C: Physics Simulation Execution ----------

    #[tool(description = "Run the double-precision adaptive transient MNA RLC solver with distributed PCB copper RL impedance. Returns convergence, top peak-current pins & traces, and settled rail voltages.")]
    async fn run_mna_transient(&self, Parameters(p): Parameters<RunMnaParams>) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let t0 = Instant::now();
            let (project, mna_cfg) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let sess = g.get_fresh_mut(&p.session_id)?;
                let sd = &sess.sim_defaults;
                let cfg = MnaConfig {
                    start_from_dc_op: sd.mna_start_from_dc_op,
                    source_rise_s: (sd.mna_source_rise_us as f64 * 1e-6).max(1e-7),
                    transient_window_s: (sd.mna_transient_window_ms > 0.0)
                        .then_some(sd.mna_transient_window_ms as f64 * 1e-3),
                    total_duration_s: (sd.thermal_duration_s as f64).max(1e-3),
                    max_steps: sd.mna_max_steps as usize,
                    ..MnaConfig::default()
                };
                (sess.project.clone(), cfg)
            };

            let cancel = CancellationToken::new();
            let mna = solve_transient_mna(&project, &mna_cfg, &cancel)
                .map_err(|e| format!("MNA solve failed: {e}"))?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            let mut top_pins: Vec<(f64, Value)> = mna
                .circuit_ts
                .pins
                .values()
                .map(|pw| {
                    let peak_i = pw
                        .current_a
                        .iter()
                        .map(|&(_, y)| y.abs())
                        .fold(0.0_f64, f64::max);
                    let final_i = pw.current_a.last().map(|&(_, y)| y).unwrap_or(0.0);
                    let final_v = pw.voltage_v.last().map(|&(_, y)| y).unwrap_or(0.0);
                    (
                        peak_i,
                        json!({
                            "ref": pw.reference,
                            "pin": pw.pin_number,
                            "net": pw.net_name,
                            "peak_i_a": round4_f64(peak_i),
                            "final_i_a": round4_f64(final_i),
                            "final_v": round4_f64(final_v),
                        }),
                    )
                })
                .collect();
            top_pins.sort_by(|a, b| b.0.total_cmp(&a.0));
            top_pins.truncate(15);

            let mut top_traces: Vec<(f32, Value)> = mna
                .branch_peak_current_a
                .iter()
                .map(|(&eid, &pk)| {
                    let settled = mna.branch_settled_current_a.get(&eid).copied().unwrap_or(0.0);
                    let p_mw = mna
                        .branch_rms_power_w
                        .get(&eid)
                        .copied()
                        .unwrap_or(0.0)
                        * 1000.0;
                    (
                        pk.abs(),
                        json!({
                            "element_id": element_id_string(eid),
                            "peak_i_a": round3(pk),
                            "settled_i_a": round3(settled),
                            "rms_power_mw": round3(p_mw),
                        }),
                    )
                })
                .collect();
            top_traces.sort_by(|a, b| b.0.total_cmp(&a.0));
            top_traces.truncate(15);

            let mut rail_voltages = BTreeMap::new();
            for net in project
                .nets
                .iter()
                .filter(|n| n.hint != NetClassHint::Signal)
            {
                if let Some(&v) = mna.net_voltages_v.get(&net.id) {
                    rail_voltages.insert(net.name.clone(), round3(v));
                }
            }

            let val = json!({
                "converged": mna.converged,
                "steps_executed": mna.steps_executed,
                "elapsed_s": round4_f64(elapsed_s),
                "circuit_summary": mna.circuit_ts.circuit_summary,
                "transient_end_ms": round4_f64(mna.circuit_ts.electrical_transient_end_s * 1000.0),
                "warnings": mna.warnings,
                "settled_rail_voltages_v": rail_voltages,
                "top_peak_pins": top_pins.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
                "top_peak_traces": top_traces.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
                "baseline_pinned": p.pin_baseline_name,
            });

            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_mut(&p.session_id)?;
            sess.last_mna = Some(mna);
            let snap = sess.snapshot_from_results(
                "mna_transient",
                p.pin_baseline_name.as_deref().unwrap_or("mna"),
            );
            sess.record_snapshot(snap, p.pin_baseline_name.as_deref());
            Ok(val)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Run the 2.5D multi-layer DC IR drop & current density solver (GPU wgpu with Rayon CPU fallback), returning max drop, max J, Joule power, and top 15 hotpaths.")]
    async fn run_ir_drop(&self, Parameters(p): Parameters<RunIrDropParams>) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let t0 = Instant::now();
            let (compute, grid, ir_cfg) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let compute = g.compute();
                let sess = g.get_fresh_mut(&p.session_id)?;
                let (grid, reused) = sess.build_or_reuse_grid(&compute, p.cell_size_mm)?;
                let sd = &sess.sim_defaults;
                let cfg = IrDropConfig {
                    max_iterations: sd.max_ir_iterations,
                    convergence_tol: sd.ir_convergence_tol,
                    omega: sd.sor_omega,
                    load_factor: 1.0,
                    hotpath_count: 15,
                };
                let _ = reused;
                (compute, grid, cfg)
            };

            let cancel = CancellationToken::new();
            let ir = solve_ir_drop(&compute, &grid, &ir_cfg, None, None, &cancel)
                .map_err(|e| format!("IR drop solve failed: {e}"))?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            let hotpaths: Vec<Value> = ir
                .hotpaths
                .iter()
                .map(|hp| {
                    json!({
                        "rank": hp.rank,
                        "element_id": hp.element_id.map(element_id_string),
                        "layer": hp.layer_name,
                        "pos_mm": [round3(hp.position_mm[0]), round3(hp.position_mm[1]), round3(hp.position_mm[2])],
                        "j_a_mm2": round3(hp.current_density_a_mm2),
                        "drop_mv": round3(hp.voltage_drop_mv),
                        "joule_mw": round3(hp.joule_power_mw),
                    })
                })
                .collect();

            let val = json!({
                "used_gpu": ir.used_gpu,
                "backend": compute.short_badge(),
                "grid": [grid.nx, grid.ny, grid.num_layers],
                "cell_size_mm": round3(grid.cell_size_mm),
                "iterations": ir.iterations,
                "residual": ir.residual,
                "elapsed_s": round4_f64(elapsed_s),
                "max_drop_mv": round3(ir.max_drop_mv),
                "max_j_a_mm2": round3(ir.max_j_a_mm2),
                "total_joule_power_w": round3(ir.total_joule_power_w),
                "hotpaths": hotpaths,
                "grid_warnings": grid.warnings,
                "baseline_pinned": p.pin_baseline_name,
            });

            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_mut(&p.session_id)?;
            sess.last_ir = Some(ir);
            sess.last_grid = Some(grid);
            let snap = sess.snapshot_from_results(
                "ir_drop",
                p.pin_baseline_name.as_deref().unwrap_or("ir_drop"),
            );
            sess.record_snapshot(snap, p.pin_baseline_name.as_deref());
            Ok(val)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Run full coupled MNA RLC + 2.5D IR drop + 3D-layered transient thermal simulation on GPU/CPU. Returns temperature extremes, hottest 15 parts, IR drop, J, and timing.")]
    async fn run_coupled_electro_thermal(
        &self,
        Parameters(p): Parameters<RunCoupledParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let t0 = Instant::now();
            let (compute, project, grid, thermal_cfg, mna_cfg, grid_reused) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let compute = g.compute();
                let sess = g.get_fresh_mut(&p.session_id)?;
                let (grid, reused) = sess.build_or_reuse_grid(&compute, p.cell_size_mm)?;
                let sd = &sess.sim_defaults;
                let mut env = sess.project.boundary_conditions.thermal_env.clone();
                env.ambient_c = sd.thermal_ambient_c;
                env.h_top_w_m2k = sd.thermal_h_top;
                env.h_bottom_w_m2k = sd.thermal_h_bottom;
                env.duration_s = p.duration_s.unwrap_or(sd.thermal_duration_s).max(0.1);
                env.enable_electro_thermal_coupling = sd.enable_electro_thermal_coupling;
                env.coupling_interval_s = sd.coupling_interval_s;

                let tcfg = ThermalConfig {
                    env,
                    sample_interval_s: sd.sample_interval_s.max(0.1),
                    ir_config: IrDropConfig {
                        max_iterations: sd.max_ir_iterations,
                        convergence_tol: sd.ir_convergence_tol,
                        omega: sd.sor_omega,
                        load_factor: 1.0,
                        hotpath_count: 15,
                    },
                    thermal_only: false,
                    load_waveform: LoadWaveform::Constant,
                    gpu_substep_batch: 128,
                };
                let mcfg = MnaConfig {
                    start_from_dc_op: sd.mna_start_from_dc_op,
                    source_rise_s: (sd.mna_source_rise_us as f64 * 1e-6).max(1e-7),
                    transient_window_s: (sd.mna_transient_window_ms > 0.0)
                        .then_some(sd.mna_transient_window_ms as f64 * 1e-3),
                    total_duration_s: (sd.thermal_duration_s as f64).max(1e-3),
                    max_steps: sd.mna_max_steps as usize,
                    ..MnaConfig::default()
                };
                (compute, sess.project.clone(), grid, tcfg, mcfg, reused)
            };

            let cancel = CancellationToken::new();
            let thermal = solve_coupled_thermal_with_mna(
                &compute,
                &project,
                &grid,
                &thermal_cfg,
                &mna_cfg,
                &[],
                None,
                &cancel,
            )
            .map_err(|e| format!("Coupled electro-thermal solve failed: {e}"))?;
            let elapsed_s = t0.elapsed().as_secs_f64();

            let mut hottest: Vec<(f32, Value)> = project
                .footprints
                .iter()
                .filter_map(|fp| {
                    let eid = ElementId::Footprint(fp.id);
                    let m = thermal.last_ir.as_ref()?.element_metrics.get(&eid)?;
                    let tc = m.temp_c?;
                    Some((
                        tc,
                        json!({
                            "ref": fp.reference,
                            "value": fp.value,
                            "temp_c": round3(tc),
                            "power_mw": m.power_loss_mw.map(round3),
                        }),
                    ))
                })
                .collect();
            hottest.sort_by(|a, b| b.0.total_cmp(&a.0));
            hottest.truncate(15);

            let ir_summary = thermal.last_ir.as_ref().map(|ir| {
                json!({
                    "max_drop_mv": round3(ir.max_drop_mv),
                    "max_j_a_mm2": round3(ir.max_j_a_mm2),
                    "total_joule_power_w": round3(ir.total_joule_power_w),
                    "iterations": ir.iterations,
                    "residual": ir.residual,
                })
            });
            let mna_summary = thermal.mna.as_ref().map(|m| {
                json!({
                    "converged": m.converged,
                    "steps": m.steps_executed,
                    "circuit_summary": m.circuit_ts.circuit_summary,
                    "warnings": m.warnings,
                })
            });

            let val = json!({
                "used_gpu": thermal.used_gpu,
                "backend": compute.short_badge(),
                "grid": [grid.nx, grid.ny, grid.num_layers],
                "cell_size_mm": round3(grid.cell_size_mm),
                "grid_reused": grid_reused,
                "elapsed_s": round4_f64(elapsed_s),
                "temp_min_c": round3(thermal.min_temp_c),
                "temp_max_c": round3(thermal.max_temp_c),
                "thermal_steps": thermal.steps_executed,
                "ir_summary": ir_summary,
                "mna_summary": mna_summary,
                "hottest_components": hottest.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
                "grid_warnings": grid.warnings,
                "baseline_pinned": p.pin_baseline_name,
            });

            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_mut(&p.session_id)?;
            sess.last_mna = thermal.mna.clone();
            sess.last_ir = thermal.last_ir.clone();
            sess.last_thermal = Some(thermal);
            sess.last_grid = Some(grid);
            let snap = sess.snapshot_from_results(
                "coupled_electro_thermal",
                p.pin_baseline_name.as_deref().unwrap_or("coupled"),
            );
            sess.record_snapshot(snap, p.pin_baseline_name.as_deref());
            Ok(val)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    // ---------- Group D: Waveforms, Probes & Physics Audit ----------

    #[tool(description = "Get deduplicated logical pin waveform statistics (min/max/final V, peak/RMS/final I, avg P), compact LTTB-downsampled curve points, and optional CSV export for a component.")]
    async fn get_pin_waveforms(
        &self,
        Parameters(p): Parameters<GetPinWaveformsParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let csv_path_validated = match &p.export_csv_path {
                Some(raw) => Some(g.validate_path(raw)?),
                None => None,
            };
            let sess = g.get_fresh_mut(&p.session_id)?;
            let fp = sess
                .project
                .footprint_by_ref(&p.reference)
                .ok_or_else(|| format!("Component '{}' not found", p.reference))?;
            let mna = sess
                .active_mna()
                .ok_or("No MNA result available; run run_mna_transient or run_coupled_electro_thermal first.")?;
            let mut pins = mna.circuit_ts.pins_for_footprint(fp.id);
            if let Some(pin_no) = &p.pin_number {
                pins.retain(|pw| pw.pin_number.eq_ignore_ascii_case(pin_no));
            }
            if pins.is_empty() {
                return Err(format!("No recorded pin waveforms for '{}'", p.reference));
            }

            if let Some(csv_path) = csv_path_validated {
                let csv = export_pin_csv(&pins);
                if let Some(parent) = csv_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&csv_path, csv)
                    .map_err(|e| format!("failed to write CSV '{}': {e}", csv_path.display()))?;
            }

            let t_end = mna.circuit_ts.electrical_transient_end_s;
            let max_pts = p.max_points.clamp(0, 200);
            let out_pins: Vec<Value> = pins
                .iter()
                .map(|pw| {
                    let filter = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
                        if p.transient_only && t_end > 0.0 {
                            pts.iter().copied().filter(|&(t, _)| t <= t_end * 1.05).collect()
                        } else {
                            pts.to_vec()
                        }
                    };
                    let v_pts = filter(&pw.voltage_v);
                    let i_pts = filter(&pw.current_a);
                    let p_pts = filter(&pw.power_w);

                    let min_v = v_pts.iter().map(|&(_, y)| y).fold(f64::INFINITY, f64::min);
                    let max_v = v_pts.iter().map(|&(_, y)| y).fold(f64::NEG_INFINITY, f64::max);
                    let final_v = v_pts.last().map(|&(_, y)| y).unwrap_or(0.0);
                    let peak_i = i_pts.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
                    let rms_i = if i_pts.is_empty() {
                        0.0
                    } else {
                        (i_pts.iter().map(|&(_, y)| y * y).sum::<f64>() / i_pts.len() as f64).sqrt()
                    };
                    let final_i = i_pts.last().map(|&(_, y)| y).unwrap_or(0.0);
                    let avg_p = if p_pts.is_empty() {
                        0.0
                    } else {
                        p_pts.iter().map(|&(_, y)| y).sum::<f64>() / p_pts.len() as f64
                    };

                    let mut obj = json!({
                        "pin": pw.pin_number,
                        "net": pw.net_name,
                        "pad_count": pw.pad_count,
                        "min_v": round4_f64(if min_v.is_finite() { min_v } else { 0.0 }),
                        "max_v": round4_f64(if max_v.is_finite() { max_v } else { 0.0 }),
                        "final_v": round4_f64(final_v),
                        "peak_i_a": round4_f64(peak_i),
                        "rms_i_a": round4_f64(rms_i),
                        "final_i_a": round4_f64(final_i),
                        "avg_p_w": round4_f64(avg_p),
                    });
                    if max_pts >= 3 {
                        obj["v_curve"] = json!(downsample_lttb(&v_pts, max_pts));
                        obj["i_curve"] = json!(downsample_lttb(&i_pts, max_pts));
                    }
                    obj
                })
                .collect();

            Ok(json!({
                "reference": p.reference,
                "csv_exported": p.export_csv_path,
                "pins": out_pins,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Get transient KCL current/voltage/power waveform stats and compact curve points for a specific PCB trace segment, arc, or via.")]
    async fn get_trace_waveforms(
        &self,
        Parameters(p): Parameters<GetTraceWaveformsParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let csv_path_validated = match &p.export_csv_path {
                Some(raw) => Some(g.validate_path(raw)?),
                None => None,
            };
            let sess = g.get_fresh_mut(&p.session_id)?;
            let eid = match p.element_type.trim().to_ascii_lowercase().as_str() {
                "segment" | "trace" => ElementId::Segment(p.id),
                "arc" => ElementId::Arc(p.id),
                "via" => ElementId::Via(p.id),
                other => return Err(format!("Invalid element_type '{other}' (use segment, arc, or via)")),
            };
            let mna = sess
                .active_mna()
                .ok_or("No MNA result available; run run_mna_transient or run_coupled_electro_thermal first.")?;
            let ew = mna
                .circuit_ts
                .elements
                .get(&eid)
                .ok_or_else(|| format!("No transient waveform recorded for {}", element_id_string(eid)))?;

            let t_end = mna.circuit_ts.electrical_transient_end_s;
            let filter = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
                if p.transient_only && t_end > 0.0 {
                    pts.iter().copied().filter(|&(t, _)| t <= t_end * 1.05).collect()
                } else {
                    pts.to_vec()
                }
            };
            let v_pts = filter(&ew.voltage_v);
            let i_pts = filter(&ew.current_a);
            let p_pts = filter(&ew.power_w);

            if let Some(csv_path) = csv_path_validated {
                let mut csv = String::from("time_s,voltage_v,current_a,power_w\n");
                for (i, &(t, c)) in i_pts.iter().enumerate() {
                    let v = v_pts.get(i).map(|x| x.1).unwrap_or(0.0);
                    let pw = p_pts.get(i).map(|x| x.1).unwrap_or(0.0);
                    csv.push_str(&format!("{t:.9e},{v:.6e},{c:.6e},{pw:.6e}\n"));
                }
                if let Some(parent) = csv_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&csv_path, csv)
                    .map_err(|e| format!("failed to write CSV '{}': {e}", csv_path.display()))?;
            }

            let peak_i = i_pts.iter().map(|&(_, y)| y.abs()).fold(0.0_f64, f64::max);
            let settled_i = i_pts.last().map(|&(_, y)| y).unwrap_or(0.0);
            let mid_v = v_pts.last().map(|&(_, y)| y).unwrap_or(0.0);
            let rms_p_mw = if p_pts.is_empty() {
                0.0
            } else {
                (p_pts.iter().map(|&(_, y)| y * y).sum::<f64>() / p_pts.len() as f64).sqrt() * 1000.0
            };
            let max_pts = p.max_points.clamp(0, 200);
            let mut val = json!({
                "element_id": element_id_string(eid),
                "peak_i_a": round4_f64(peak_i),
                "settled_i_a": round4_f64(settled_i),
                "mid_v": round4_f64(mid_v),
                "rms_p_mw": round4_f64(rms_p_mw),
                "csv_exported": p.export_csv_path,
            });
            if max_pts >= 3 {
                val["i_curve"] = json!(downsample_lttb(&i_pts, max_pts));
                val["v_curve"] = json!(downsample_lttb(&v_pts, max_pts));
            }
            Ok(val)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Evaluate one or more spatial measurement probes (disk or 3D sphere) against the current cached simulation grid fields.")]
    async fn place_and_eval_probes(
        &self,
        Parameters(p): Parameters<PlaceAndEvalProbesParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let grid = sess
                .last_grid
                .as_ref()
                .ok_or("No solved SimGrid available; run run_ir_drop or run_coupled_electro_thermal first.")?;
            let ir = sess.active_ir();
            let th = sess.last_thermal.as_ref();

            let mut results = Vec::new();
            for (idx, spec) in p.probes.iter().enumerate() {
                let qty = parse_field_quantity(&spec.field)?;
                let slice: &[f32] = match qty {
                    FieldQuantity::TemperatureC => th
                        .map(|t| t.final_temp_c.as_slice())
                        .ok_or("Thermal field not solved yet")?,
                    FieldQuantity::VoltageV => ir
                        .map(|r| r.voltage_v.as_slice())
                        .ok_or("IR field not solved yet")?,
                    FieldQuantity::VoltageDropMv => ir
                        .map(|r| r.voltage_drop_mv.as_slice())
                        .ok_or("IR field not solved yet")?,
                    FieldQuantity::CurrentA => ir
                        .map(|r| r.current_a.as_slice())
                        .ok_or("IR field not solved yet")?,
                    FieldQuantity::CurrentDensityAMm2 => ir
                        .map(|r| r.current_density_a_mm2.as_slice())
                        .ok_or("IR field not solved yet")?,
                    FieldQuantity::PowerDensityMwMm3 => ir
                        .map(|r| r.power_density_mw_mm3.as_slice())
                        .ok_or("IR field not solved yet")?,
                };
                let layer_idx = spec.layer.unwrap_or(0).min(grid.num_layers.saturating_sub(1));
                let scope = match spec.layer {
                    Some(l) => ProbeScope::LayerDisk {
                        copper_layer_idx: l.min(grid.num_layers.saturating_sub(1)),
                    },
                    None => ProbeScope::Sphere3D,
                };
                let probe = Probe {
                    id: idx as u32 + 1,
                    name: spec.name.clone(),
                    enabled: true,
                    position_mm: [spec.x_mm, spec.y_mm, grid.layer_z_mm[layer_idx]],
                    radius_mm: spec.radius_mm.max(0.0),
                    scope,
                    aggregation: parse_aggregation(spec.aggregation.as_deref()),
                    color: pcb_core::HexColor::from_rgb(0xFF, 0xA0, 0x00),
                };
                let copper_only = qty != FieldQuantity::TemperatureC;
                let vals = evaluate_probes(grid, slice, std::slice::from_ref(&probe), copper_only);
                let evaluated = vals.first().map(|&(_, v)| round4_f64(v));
                results.push(json!({
                    "name": spec.name,
                    "field": qty.label(),
                    "unit": qty.unit(),
                    "pos_mm": [spec.x_mm, spec.y_mm],
                    "radius_mm": spec.radius_mm,
                    "aggregation": probe.aggregation.label(),
                    "value": evaluated,
                }));
            }
            Ok(json!({ "probes": results }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Audit the solved PCB against physics design rules: max temperature, rail IR drop %, trace current density J with IPC-2152 recommended min trace width, capacitor peak inrush current, and floating power nets.")]
    async fn check_design_rules_physics(
        &self,
        Parameters(p): Parameters<CheckDesignRulesParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_fresh_mut(&p.session_id)?;
            let proj = &sess.project;
            let ir = sess.active_ir();
            let th = sess.last_thermal.as_ref();
            let mna = sess.active_mna();
            if ir.is_none() && th.is_none() && mna.is_none() {
                return Err("No simulation results yet. Run run_mna_transient, run_ir_drop, or run_coupled_electro_thermal first.".into());
            }

            let mut findings: Vec<Value> = Vec::new();
            let mut fail_count = 0usize;
            let mut warn_count = 0usize;

            // 1. Thermal limits
            if let Some(thermal) = th {
                if thermal.max_temp_c > p.max_temp_c {
                    fail_count += 1;
                    findings.push(json!({
                        "rule": "max_temperature",
                        "severity": "fail",
                        "measured": round3(thermal.max_temp_c),
                        "limit": p.max_temp_c,
                        "unit": "°C",
                        "message": format!("Board peak temperature {:.1} °C exceeds limit {:.1} °C", thermal.max_temp_c, p.max_temp_c),
                    }));
                }
                if let Some(ir_r) = &thermal.last_ir {
                    for fp in &proj.footprints {
                        if let Some(tc) = ir_r
                            .element_metrics
                            .get(&ElementId::Footprint(fp.id))
                            .and_then(|m| m.temp_c)
                            && tc > p.max_temp_c
                        {
                            fail_count += 1;
                            findings.push(json!({
                                "rule": "component_temperature",
                                "severity": "fail",
                                "ref": fp.reference,
                                "measured": round3(tc),
                                "limit": p.max_temp_c,
                                "unit": "°C",
                                "message": format!("{} ({}) reached {:.1} °C > {:.1} °C", fp.reference, fp.value, tc, p.max_temp_c),
                            }));
                        }
                    }
                }
            }

            // 2. Rail IR drop %
            if let Some(ir_r) = ir {
                let ref_v = proj
                    .boundary_conditions
                    .voltage_sources
                    .iter()
                    .filter(|v| v.enabled && v.voltage_v.abs() > 0.1)
                    .map(|v| v.voltage_v.abs())
                    .fold(0.0_f32, f32::max);
                if ref_v > 0.1 {
                    let drop_pct = (ir_r.max_drop_mv * 1e-3 / ref_v) * 100.0;
                    if drop_pct > p.max_drop_pct {
                        fail_count += 1;
                        findings.push(json!({
                            "rule": "rail_ir_drop_pct",
                            "severity": "fail",
                            "measured": round3(drop_pct),
                            "limit": p.max_drop_pct,
                            "drop_mv": round3(ir_r.max_drop_mv),
                            "unit": "%",
                            "message": format!("Max IR drop {:.1} mV ({:.2}% of {:.2} V) exceeds {:.1}%", ir_r.max_drop_mv, drop_pct, ref_v, p.max_drop_pct),
                        }));
                    }
                }
            }

            // 3. Trace current density & IPC-2152 min width sizing
            let dt_c = p.ipc2152_dt_c.max(1.0) as f64;
            for seg in &proj.segments {
                let eid = ElementId::Segment(seg.id);
                let t_mm = proj
                    .stackup
                    .copper_layer_by_name(&seg.layer_name)
                    .map(|l| l.thickness_mm)
                    .unwrap_or(0.035)
                    .max(0.01);
                let cur_a = ir
                    .and_then(|r| r.element_metrics.get(&eid).and_then(|m| m.current_a))
                    .or_else(|| mna.and_then(|mn| mn.branch_settled_current_a.get(&eid).copied()))
                    .unwrap_or(0.0)
                    .abs();
                let area_mm2 = (seg.width_mm.max(0.01) * t_mm).max(1e-4);
                let j_val = ir
                    .and_then(|r| r.element_metrics.get(&eid).and_then(|m| m.current_density_a_mm2))
                    .unwrap_or(cur_a / area_mm2);

                if j_val > p.max_j_a_mm2 && cur_a >= 0.05 {
                    let is_ext = seg.layer_name == "F.Cu" || seg.layer_name == "B.Cu";
                    let k = if is_ext { 0.048_f64 } else { 0.024_f64 };
                    // IPC-2221 / IPC-2152 conservative area [mil^2] = (I / (k * dT^0.44))^(1/0.725)
                    let area_mil2 = ((cur_a as f64) / (k * dt_c.powf(0.44))).powf(1.0 / 0.725);
                    let t_mil = t_mm as f64 / 0.0254;
                    let req_w_mm = ((area_mil2 / t_mil.max(0.3)) * 0.0254) as f32;
                    let rec_w_mm = req_w_mm.max(cur_a / (p.max_j_a_mm2 * t_mm));
                    fail_count += 1;
                    findings.push(json!({
                        "rule": "trace_current_density",
                        "severity": "fail",
                        "segment_id": seg.id,
                        "net": proj.net_name(seg.net_id),
                        "layer": seg.layer_name,
                        "current_a": round3(cur_a),
                        "width_mm": round3(seg.width_mm),
                        "measured_j_a_mm2": round3(j_val),
                        "limit_j_a_mm2": p.max_j_a_mm2,
                        "recommended_min_width_mm": round3(rec_w_mm),
                        "message": format!("Segment #{} ({}) at {:.1} A/mm² ({:.2} A on {:.2} mm trace); widen to >= {:.2} mm for ΔT≤{:.0}°C", seg.id, proj.net_name(seg.net_id), j_val, cur_a, seg.width_mm, rec_w_mm, dt_c),
                    }));
                }
            }

            // 4. Capacitor peak inrush spikes
            if let Some(mna_r) = mna {
                for fp in &proj.footprints {
                    if !fp.reference.to_ascii_uppercase().starts_with('C') {
                        continue;
                    }
                    let pk = mna_r
                        .circuit_ts
                        .pins_for_footprint(fp.id)
                        .into_iter()
                        .flat_map(|pw| pw.current_a.iter().map(|&(_, y)| y.abs()))
                        .fold(0.0_f64, f64::max) as f32;
                    if pk > p.max_cap_inrush_a {
                        warn_count += 1;
                        findings.push(json!({
                            "rule": "capacitor_inrush",
                            "severity": "warn",
                            "ref": fp.reference,
                            "value": fp.value,
                            "measured_peak_a": round3(pk),
                            "limit_a": p.max_cap_inrush_a,
                            "message": format!("Capacitor {} ({}) peak inrush {:.2} A exceeds {:.1} A", fp.reference, fp.value, pk, p.max_cap_inrush_a),
                        }));
                    }
                }
            }

            // 5. Floating/unanchored power nets
            if let Some(mna_r) = mna {
                for w in &mna_r.warnings {
                    let wl = w.to_ascii_lowercase();
                    if wl.contains("floating") || wl.contains("anchor") || wl.contains("singular") {
                        warn_count += 1;
                        findings.push(json!({
                            "rule": "floating_or_unanchored_net",
                            "severity": "warn",
                            "message": w,
                        }));
                    }
                }
            }

            let status = if fail_count > 0 {
                "fail"
            } else if warn_count > 0 {
                "warn"
            } else {
                "pass"
            };
            findings.truncate(50);
            Ok(json!({
                "status": status,
                "fail_count": fail_count,
                "warn_count": warn_count,
                "findings": findings,
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Compare two simulation snapshots (baseline name or 'prev' vs latest or target_name) to quantify ΔT, ΔIR drop, ΔJ, ΔJoule loss, and per-component/per-trace deltas.")]
    async fn compare_simulations(
        &self,
        Parameters(p): Parameters<CompareSimulationsParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let sess = g.get_mut(&p.session_id)?;
            let base = if p.baseline_name.eq_ignore_ascii_case("prev") {
                sess.prev_snapshot
                    .as_ref()
                    .ok_or("No previous snapshot available yet. Run at least two simulations or pin a baseline.")?
            } else {
                sess.baselines
                    .get(&p.baseline_name)
                    .ok_or_else(|| format!("Baseline '{}' not found", p.baseline_name))?
            };
            let target = match &p.target_name {
                Some(name) => sess
                    .baselines
                    .get(name)
                    .ok_or_else(|| format!("Target snapshot '{name}' not found"))?,
                None => sess
                    .last_snapshot
                    .as_ref()
                    .ok_or("No latest simulation snapshot available")?,
            };

            let delta_opt = |a: Option<f32>, b: Option<f32>| -> Option<f32> {
                match (a, b) {
                    (Some(x), Some(y)) => Some(round3(y - x)),
                    _ => None,
                }
            };

            let mut comp_deltas: Vec<(f32, Value)> = Vec::new();
            for (r, tc) in &target.components {
                if let Some(bc) = base.components.get(r) {
                    let dt = delta_opt(bc.temp_c, tc.temp_c);
                    let dp = delta_opt(bc.power_w, tc.power_w);
                    let mag = dt.unwrap_or(0.0).abs() + dp.unwrap_or(0.0).abs() * 10.0;
                    if mag > 0.01 {
                        comp_deltas.push((
                            mag,
                            json!({"ref": r, "delta_temp_c": dt, "delta_power_w": dp}),
                        ));
                    }
                }
            }
            comp_deltas.sort_by(|a, b| b.0.total_cmp(&a.0));
            comp_deltas.truncate(15);

            let mut elem_deltas: Vec<(f32, Value)> = Vec::new();
            for (eid, te) in &target.elements {
                if let Some(be) = base.elements.get(eid) {
                    let di = delta_opt(be.settled_i_a, te.settled_i_a);
                    let dpk = delta_opt(be.peak_i_a, te.peak_i_a);
                    let dj = delta_opt(be.j_a_mm2, te.j_a_mm2);
                    let mag = dj.unwrap_or(0.0).abs() + dpk.unwrap_or(0.0).abs() * 5.0;
                    if mag > 0.05 {
                        elem_deltas.push((
                            mag,
                            json!({"element_id": eid, "net": te.net_name, "delta_i_a": di, "delta_peak_i_a": dpk, "delta_j_a_mm2": dj}),
                        ));
                    }
                }
            }
            elem_deltas.sort_by(|a, b| b.0.total_cmp(&a.0));
            elem_deltas.truncate(15);

            Ok(json!({
                "baseline": base.label,
                "target": target.label,
                "deltas": {
                    "max_temp_c": delta_opt(base.max_temp_c, target.max_temp_c),
                    "max_drop_mv": delta_opt(base.max_drop_mv, target.max_drop_mv),
                    "max_j_a_mm2": delta_opt(base.max_j_a_mm2, target.max_j_a_mm2),
                    "total_joule_power_w": delta_opt(base.total_joule_power_w, target.total_joule_power_w),
                },
                "top_component_deltas": comp_deltas.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
                "top_trace_deltas": elem_deltas.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
            }))
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    // ---------- Group E: KiCad CLI, Safe Patching, Heatmap PNG & Live GUI ----------

    #[tool(description = "Run KiCad PCB DRC via kicad-cli and return a compact summary of violations grouped by severity and type.")]
    async fn kicad_run_drc(&self, Parameters(p): Parameters<KicadDrcParams>) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let path = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                match &p.pcb_path {
                    Some(raw) => g.validate_path(raw)?,
                    None => g.get_fresh_mut(&p.session_id)?.pcb_path.clone(),
                }
            };
            kicad_cli::run_drc(&path, p.severity_filter.as_deref())
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Run KiCad schematic ERC via kicad-cli and return a compact summary of violations.")]
    async fn kicad_run_erc(&self, Parameters(p): Parameters<KicadErcParams>) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let path = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                match &p.sch_path {
                    Some(raw) => g.validate_path(raw)?,
                    None => {
                        let sess = g.get_fresh_mut(&p.session_id)?;
                        sess.sch_files
                            .first()
                            .cloned()
                            .ok_or("No schematic loaded in session; pass sch_path explicitly")?
                    }
                }
            };
            kicad_cli::run_erc(&path)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Export manufacturing/fab artifacts (gerber, drill, bom, step, pdf) via kicad-cli into out_dir.")]
    async fn kicad_export_fab(
        &self,
        Parameters(p): Parameters<KicadExportFabParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
            let (pcb_path, sch_path, out_dir) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let out_dir = g.validate_path(&p.out_dir)?;
                let sess = g.get_fresh_mut(&p.session_id)?;
                (
                    sess.pcb_path.clone(),
                    sess.sch_files.first().cloned(),
                    out_dir,
                )
            };
            kicad_cli::export_fab(&pcb_path, sch_path.as_deref(), &out_dir, &p.formats)
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));
        res_to_response(res)
    }

    #[tool(description = "Safely patch component Value, Sim.ESR, Sim.DCR, Sim.RdsOn, Sim.PowerW, or DNP in the KiCad PCB (and optionally schematic). Defaults to in_place=true with timestamped .bak backup and full kicad-io re-parse validation before write.")]
    async fn patch_component_values(
        &self,
        Parameters(p): Parameters<PatchComponentValuesParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<(Value, Option<String>), String> {
            let (pcb_path, sch_files, read_only) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let ro = g.read_only;
                let sess = g.get_fresh_mut(&p.session_id)?;
                (sess.pcb_path.clone(), sess.sch_files.clone(), ro)
            };
            if read_only && !p.dry_run {
                return Err("Server is running in --read-only mode; pass dry_run=true to preview edits.".into());
            }
            let edits: Vec<ComponentPatchEdit> = p
                .edits
                .into_iter()
                .map(|e| ComponentPatchEdit {
                    reference: e.reference,
                    value: e.value,
                    esr: e.esr,
                    dcr: e.dcr,
                    rds_on: e.rds_on,
                    tdp_w: e.tdp_w,
                    dnp: e.dnp,
                })
                .collect();

            let pcb_report = patch::patch_pcb_components(
                &pcb_path,
                &edits,
                p.dry_run,
                p.in_place,
                p.create_backup,
            )?;

            let mut sch_reports = Vec::new();
            if p.sync_schematic {
                for sp in &sch_files {
                    if let Some(sr) = patch::patch_sch_components(
                        sp,
                        &edits,
                        p.dry_run,
                        p.in_place,
                        p.create_backup,
                    )? {
                        sch_reports.push(sr);
                    }
                }
            }

            let notify_path = if !p.dry_run && p.in_place {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                if let Ok(sess) = g.get_mut(&p.session_id) {
                    let _ = sess.reload_from_disk();
                }
                Some(pcb_path.display().to_string())
            } else {
                None
            };

            Ok((
                json!({
                    "pcb": pcb_report,
                    "schematics": sch_reports,
                    "next_step": "Run kicad_run_drc and re-simulate to verify and compare_simulations.",
                }),
                notify_path,
            ))
        })
        .await
        .map_err(|e| format!("join error: {e}"));

        match res {
            Ok(Ok((mut val, notify_path))) => {
                let synced = notify_path
                    .map(|path| {
                        self.notify_if_configured(LiveSyncEvent {
                            action: "reload".into(),
                            pcb_path: Some(path),
                            auto_sim: false,
                            ..Default::default()
                        })
                    })
                    .unwrap_or(false);
                val["gui_hot_reloaded"] = json!(synced);
                ok_json(val)
            }
            Ok(Err(e)) => err_text(e),
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Safely patch copper trace segment widths by segment_id or net_name. Defaults to in_place=true with timestamped .bak backup and full kicad-io re-parse validation before write.")]
    async fn patch_trace_widths(
        &self,
        Parameters(p): Parameters<PatchTraceWidthsParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<(Value, Option<String>), String> {
            let (pcb_path, read_only) = {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                let ro = g.read_only;
                let sess = g.get_fresh_mut(&p.session_id)?;
                (sess.pcb_path.clone(), ro)
            };
            if read_only && !p.dry_run {
                return Err("Server is running in --read-only mode; pass dry_run=true to preview edits.".into());
            }
            let edits: Vec<TraceWidthEdit> = p
                .edits
                .into_iter()
                .map(|e| TraceWidthEdit {
                    segment_id: e.segment_id,
                    net_name: e.net_name,
                    width_mm: e.width_mm,
                })
                .collect();

            let report = patch::patch_pcb_trace_widths(
                &pcb_path,
                &edits,
                p.dry_run,
                p.in_place,
                p.create_backup,
            )?;

            let notify_path = if !p.dry_run && p.in_place {
                let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
                if let Ok(sess) = g.get_mut(&p.session_id) {
                    let _ = sess.reload_from_disk();
                }
                Some(pcb_path.display().to_string())
            } else {
                None
            };

            Ok((
                json!({
                    "pcb": report,
                    "next_step": "Run kicad_run_drc and run_coupled_electro_thermal + compare_simulations.",
                }),
                notify_path,
            ))
        })
        .await
        .map_err(|e| format!("join error: {e}"));

        match res {
            Ok(Ok((mut val, notify_path))) => {
                let synced = notify_path
                    .map(|path| {
                        self.notify_if_configured(LiveSyncEvent {
                            action: "reload".into(),
                            pcb_path: Some(path),
                            auto_sim: false,
                            ..Default::default()
                        })
                    })
                    .unwrap_or(false);
                val["gui_hot_reloaded"] = json!(synced);
                ok_json(val)
            }
            Ok(Err(e)) => err_text(e),
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Render a colormapped 2D PNG heatmap (with colorbar scale) for any solved field and copper layer. Optionally returns an MCP image content block for vision models.")]
    async fn render_heatmap_png(
        &self,
        Parameters(p): Parameters<RenderHeatmapPngParams>,
    ) -> CallToolResponse {
        let mgr = Arc::clone(&self.manager);
        let res = tokio::task::spawn_blocking(move || -> Result<heatmap_png::RenderedHeatmap, String> {
            let mut g = mgr.lock().map_err(|_| "session lock poisoned".to_string())?;
            let out_path = match &p.out_path {
                Some(raw) => Some(g.validate_path(raw)?),
                None => None,
            };
            let sess = g.get_fresh_mut(&p.session_id)?;
            let grid = sess
                .last_grid
                .as_ref()
                .ok_or("No solved SimGrid available; run run_ir_drop or run_coupled_electro_thermal first.")?;
            let field = parse_field_quantity(&p.field)?;
            let cmap = parse_colormap(p.colormap.as_deref());
            let scale_mode = match p.scale_mode.as_deref().unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
                "full" | "full_range" | "minmax" => HeatmapScaleMode::FullRange,
                _ => HeatmapScaleMode::AutoPercentile,
            };
            heatmap_png::render_heatmap_png(
                grid,
                sess.last_thermal.as_ref(),
                sess.active_ir(),
                field,
                p.layer,
                cmap,
                scale_mode,
                out_path.as_deref(),
                p.return_base64,
            )
        })
        .await
        .unwrap_or_else(|e| Err(format!("join error: {e}")));

        match res {
            Ok(hm) => {
                let meta = json!({
                    "out_path": hm.out_path.display().to_string(),
                    "width": hm.width,
                    "height": hm.height,
                    "layer": hm.layer_name,
                    "field": hm.field,
                    "unit": hm.unit,
                    "min": round3(hm.min_val),
                    "scale_max": round3(hm.scale_max_val),
                    "max": round3(hm.max_val),
                });
                let mut blocks = vec![ContentBlock::text(serde_json::to_string(&meta).unwrap_or_default())];
                if let Some(b64) = hm.png_base64 {
                    blocks.push(ContentBlock::image(b64, "image/png"));
                }
                CallToolResult::success(blocks).into()
            }
            Err(e) => err_text(e),
        }
    }

    #[tool(description = "Push a live hot-reload / focus / auto-sim notification to a running raptor-app desktop GUI window.")]
    async fn sync_live_gui(&self, Parameters(p): Parameters<SyncLiveGuiParams>) -> CallToolResponse {
        let (pcb_path, bc, addr) = {
            let mut g = match self.manager.lock() {
                Ok(m) => m,
                Err(_) => return err_text("session lock poisoned"),
            };
            let addr = g.live_sync_addr.clone();
            let sess_info = g.get_fresh_mut(&p.session_id).ok().map(|s| {
                (
                    s.pcb_path.display().to_string(),
                    s.project.boundary_conditions.clone(),
                )
            });
            match sess_info {
                Some((path, bc)) => (Some(path), Some(bc), addr),
                None => (None, None, addr),
            }
        };
        let Some(addr) = addr else {
            return ok_json(json!({"gui_reachable": false, "reason": "live sync disabled via --no-live-sync"}));
        };
        let reachable = live_sync::probe_gui(&addr);
        let synced = if reachable {
            live_sync::notify_gui(
                &addr,
                &LiveSyncEvent {
                    action: "reload".into(),
                    pcb_path,
                    auto_sim: p.auto_sim,
                    active_field: p.active_field,
                    focus_ref: p.focus_ref,
                    boundary_conditions: bc,
                    ..Default::default()
                },
            )
        } else {
            false
        };
        ok_json(json!({
            "live_sync_addr": addr,
            "gui_reachable": reachable,
            "gui_synced": synced,
        }))
    }
}

/// Strips verbose JSON Schema metadata (`title`, `description`, `$schema`) to save context tokens
/// for smaller local LLMs (8B–32B) when `--compact-schemas` is enabled.
fn compact_schema_value(v: &mut Value) {
    match v {
        Value::Object(map) => {
            map.remove("title");
            map.remove("$schema");
            map.remove("description");
            for child in map.values_mut() {
                compact_schema_value(child);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                compact_schema_value(item);
            }
        }
        _ => {}
    }
}

fn compact_tool_def(mut tool: Tool) -> Tool {
    if let Some(desc) = tool.description.take() {
        let short = desc.split('.').next().unwrap_or(&desc).trim();
        let trimmed = if short.len() > 120 {
            format!("{}…", &short[..117])
        } else {
            short.to_string()
        };
        tool.description = Some(Cow::Owned(trimmed));
    }
    let mut schema_val = Value::Object((*tool.input_schema).clone());
    compact_schema_value(&mut schema_val);
    if let Value::Object(map) = schema_val {
        tool.input_schema = Arc::new(map);
    }
    tool
}

impl ServerHandler for RaptorMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                Implementation::new("raptor-pcb-sim", env!("CARGO_PKG_VERSION"))
                    .with_title("Raptor PCB Simulator MCP"),
            )
            .with_instructions(
                "KiCad 10 + Raptor PCB multiphysics MCP server. Typical loop: load_project -> run_coupled_electro_thermal(pin_baseline_name='rev0') -> check_design_rules_physics -> patch_trace_widths/patch_component_values (in_place=true with .bak) -> kicad_run_drc -> re-simulate -> compare_simulations.",
            )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let mut tools = self.tool_router.list_all();
        if self.compact_schemas {
            tools = tools.into_iter().map(compact_tool_def).collect();
        }
        Ok(ListToolsResult::with_all_items(tools))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let tcc = ToolCallContext::new(self, request, context);
        self.tool_router.call(tcc).await
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tool_router.get(name).cloned()
    }
}

/// Builds an `axum::Router` serving Streamable HTTP MCP at `/mcp` and `GET /health`.
pub fn build_http_router(
    manager: Arc<Mutex<SessionManager>>,
    compact_schemas: bool,
    ct: tokio_util::sync::CancellationToken,
) -> Router {
    let factory_mgr = Arc::clone(&manager);
    let service = StreamableHttpService::new(
        move || Ok(RaptorMcpServer::with_shared_manager(Arc::clone(&factory_mgr), compact_schemas)),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default()
            .with_json_response(true)
            .with_cancellation_token(ct),
    );
    let health_compact = compact_schemas;
    let health_mgr = Arc::clone(&manager);
    Router::new()
        .route(
            "/health",
            get(move || {
                let mgr = Arc::clone(&health_mgr);
                async move {
                    let (sessions, live_addr, read_only) = mgr
                        .lock()
                        .map(|m| (m.sessions.len(), m.live_sync_addr.clone(), m.read_only))
                        .unwrap_or((0, None, false));
                    let gui_reachable = live_addr
                        .as_deref()
                        .is_some_and(live_sync::probe_gui);
                    let mut body = Map::new();
                    body.insert("status".into(), json!("ok"));
                    body.insert("service".into(), json!("raptor-mcp"));
                    body.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
                    body.insert("compact_schemas".into(), json!(health_compact));
                    body.insert("read_only".into(), json!(read_only));
                    body.insert("loaded_sessions".into(), json!(sessions));
                    body.insert("gui_reachable".into(), json!(gui_reachable));
                    AxumJson(Value::Object(body))
                }
            }),
        )
        .nest_service("/mcp", service)
}
