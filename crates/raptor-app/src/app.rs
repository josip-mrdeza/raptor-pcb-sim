use crate::camera::{CameraPreset, OrbitCamera};
use crate::jobs::{JobEvent, JobManager};
use crate::live_sync::{LiveSyncCommand, spawn_listener};
use crate::panels::{
    left_hierarchy, preferences_modal, right_inspector, status_bar, top_bar,
};
use crate::theme::{apply_theme, hex_to_color32};
use crate::viewport_3d::{HeatmapOverlay, PcbViewportCallback, SourceMarker, ViewportGpuState};
use crossbeam_channel::Receiver;
use egui::{Align2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};
use pcb_core::{
    AppPreferences, BoundaryConditions, CircuitTimeSeries, ColormapKind, ElementId, ElementMetrics,
    FieldQuantity, HeatmapScaleMode, PcbProject, PowerLabelCategory, Probe, ProbeAggregation,
    ProbeScope, TimeSeriesBuffer, classify_power_label, compute_heatmap_scale_range,
    load_preferences, resolve_presets_path, sample_colormap, save_preferences_atomic,
};
use pcb_mesh3d::{AssembledScene, AssemblyOptions};
use rayon::prelude::*;
use sim_engine::{ComputeContext, HotpathReport, SimFrameSnapshot, SimGrid, SolverId, VramBudget};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

type HeatmapCacheKey = (u64, FieldQuantity, usize, ColormapKind, HeatmapScaleMode);
type HeatmapCacheVal = (Arc<HeatmapOverlay>, (f32, f32, f32));

#[derive(Clone)]
pub struct CachedSimOutcome {
    pub grid: Option<Arc<SimGrid>>,
    pub snapshot: SimFrameSnapshot,
    pub time_series: TimeSeriesBuffer,
    pub circuit_ts: Arc<CircuitTimeSeries>,
    pub summary: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    TimeGraphs,
    Inspector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphTabMode {
    Probes,
    SelectedElement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinGraphMetric {
    CurrentA,
    VoltageV,
    PowerW,
    VoltageAndCurrent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefsTab {
    ThemeColors,
    Presets,
    ComputeSolver,
}

pub struct RaptorApp {
    pub prefs: AppPreferences,
    pub presets_path: PathBuf,
    pub is_portable_prefs: bool,
    pub show_prefs: bool,
    pub prefs_tab: PrefsTab,
    pub new_preset_name: String,

    pub compute: Arc<ComputeContext>,
    pub jobs: JobManager,
    pub active_solver: SolverId,

    pub project: Option<PcbProject>,
    pub scene: Arc<AssembledScene>,
    pub scene_version: u64,
    pub sim_grid: Option<Arc<SimGrid>>,
    pub cached_sim_grid: Option<(u64, Arc<SimGrid>)>,
    pub sim_result_cache: HashMap<u64, CachedSimOutcome>,
    active_sim_geo_key: Option<u64>,
    active_sim_cache_key: Option<u64>,
    pub last_snapshot: Option<SimFrameSnapshot>,
    pub snapshot_version: u64,
    pub heatmap_version_counter: u64,
    pub heatmap_cache: HashMap<HeatmapCacheKey, HeatmapCacheVal>,
    pub heatmap: Option<Arc<HeatmapOverlay>>,
    pub heatmap_range: Option<(f32, f32, f32)>,
    pub heatmap_layer_idx: usize,
    pub active_field: FieldQuantity,
    pub show_heatmap_overlay: bool,
    pub show_trace_currents: bool,

    pub camera: OrbitCamera,
    pub hidden_layers: HashSet<String>,
    pub hidden_zones: HashSet<u32>,
    pub highlighted_power_labels: HashSet<PowerLabelCategory>,
    pub highlighted_net_ids: HashMap<u32, [f32; 4]>,
    pub show_source_markers: bool,
    pub selected: Option<ElementId>,
    pub hovered_world_mm: Option<[f32; 3]>,
    pub probe_place_mode: bool,
    pub probes: Vec<Probe>,
    pub next_probe_id: u32,
    pub time_series: TimeSeriesBuffer,
    pub circuit_ts: Arc<CircuitTimeSeries>,
    pub element_metrics: HashMap<ElementId, ElementMetrics>,
    pub hotpaths: Vec<HotpathReport>,

    pub right_tab: RightTab,
    pub graph_tab_mode: GraphTabMode,
    pub pin_graph_metric: PinGraphMetric,
    pub pin_graph_zoom_transient: bool,
    pub hierarchy_filter: String,
    pub status_msg: String,
    pub fps_smooth: f32,
    pub hot_reload_enabled: bool,
    live_sync_rx: Option<Receiver<LiveSyncCommand>>,
    pub live_sync_addr: Option<String>,
    watched_files: HashMap<PathBuf, SystemTime>,
    last_watch_poll: Instant,
    pending_hot_reload_preserve_camera: bool,
    pending_hot_reload_auto_sim: bool,
    pending_hot_reload_bc: Option<BoundaryConditions>,
    pending_hot_reload_focus_ref: Option<String>,
    last_frame_time: Instant,
    did_initial_load: bool,
}

impl RaptorApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let (presets_path, is_portable_prefs) = resolve_presets_path(None);
        let prefs = load_preferences(&presets_path).unwrap_or_default();
        apply_theme(&cc.egui_ctx, &prefs.ui_colors);

        // Register custom wgpu offscreen PBR viewport state.
        if let Some(wgpu_rs) = &cc.wgpu_render_state {
            let state = ViewportGpuState::new(&wgpu_rs.device, wgpu_rs.target_format);
            wgpu_rs
                .renderer
                .write()
                .callback_resources
                .insert(state);
        }

        let compute = Arc::new(ComputeContext::init(prefs.compute_backend));
        let (live_sync_addr, live_sync_rx) = match spawn_listener(None, cc.egui_ctx.clone()) {
            Some((addr, rx)) => (Some(addr.to_string()), Some(rx)),
            None => (None, None),
        };
        let status_msg = format!(
            "Ready — {} | Presets: {}",
            compute.short_badge(),
            presets_path.display()
        );

        Self {
            prefs,
            presets_path,
            is_portable_prefs,
            show_prefs: false,
            prefs_tab: PrefsTab::ThemeColors,
            new_preset_name: "My Preset".to_string(),
            compute,
            jobs: JobManager::new(),
            active_solver: SolverId::ElectroThermalCoupled,
            project: None,
            scene: Arc::new(AssembledScene::default()),
            scene_version: 0,
            sim_grid: None,
            cached_sim_grid: None,
            sim_result_cache: HashMap::new(),
            active_sim_geo_key: None,
            active_sim_cache_key: None,
            last_snapshot: None,
            snapshot_version: 0,
            heatmap_version_counter: 0,
            heatmap_cache: HashMap::new(),
            heatmap: None,
            heatmap_range: None,
            heatmap_layer_idx: 0,
            active_field: FieldQuantity::TemperatureC,
            show_heatmap_overlay: true,
            show_trace_currents: true,
            camera: OrbitCamera::default(),
            hidden_layers: HashSet::new(),
            hidden_zones: HashSet::new(),
            highlighted_power_labels: HashSet::new(),
            highlighted_net_ids: HashMap::new(),
            show_source_markers: true,
            selected: None,
            hovered_world_mm: None,
            probe_place_mode: false,
            probes: Vec::new(),
            next_probe_id: 1,
            time_series: TimeSeriesBuffer::new(),
            circuit_ts: Arc::new(CircuitTimeSeries::default()),
            element_metrics: HashMap::new(),
            hotpaths: Vec::new(),
            right_tab: RightTab::TimeGraphs,
            graph_tab_mode: GraphTabMode::Probes,
            pin_graph_metric: PinGraphMetric::CurrentA,
            pin_graph_zoom_transient: true,
            hierarchy_filter: String::new(),
            status_msg,
            fps_smooth: 60.0,
            hot_reload_enabled: true,
            live_sync_rx,
            live_sync_addr,
            watched_files: HashMap::new(),
            last_watch_poll: Instant::now(),
            pending_hot_reload_preserve_camera: false,
            pending_hot_reload_auto_sim: false,
            pending_hot_reload_bc: None,
            pending_hot_reload_focus_ref: None,
            last_frame_time: Instant::now(),
            did_initial_load: false,
        }
    }

    pub fn reinit_compute(&mut self) {
        self.compute = Arc::new(ComputeContext::init(self.prefs.compute_backend));
        self.status_msg = format!("Switched compute backend → {}", self.compute.short_badge());
    }

    pub fn save_prefs(&mut self) {
        match save_preferences_atomic(&self.presets_path, &self.prefs) {
            Ok(()) => self.status_msg = format!("Saved preferences to {}", self.presets_path.display()),
            Err(e) => self.status_msg = format!("Save failed: {e}"),
        }
    }

    pub fn reload_prefs(&mut self, ctx: &egui::Context) {
        match load_preferences(&self.presets_path) {
            Ok(p) => {
                self.prefs = p;
                apply_theme(ctx, &self.prefs.ui_colors);
                self.refresh_heatmap_texture();
                self.status_msg = format!("Reloaded preferences from {}", self.presets_path.display());
            }
            Err(e) => self.status_msg = format!("Reload failed: {e}"),
        }
    }

    pub fn open_pcb_path(&mut self, pcb_path: PathBuf, ctx: &egui::Context) {
        self.prefs.record_recent_pcb(&pcb_path);
        let _ = save_preferences_atomic(&self.presets_path, &self.prefs);
        // Pass `None` so `spawn_load_project` auto-discovers matching & hierarchical `.kicad_sch` files.
        self.load_pcb_paths(pcb_path, None, ctx);
    }

    pub fn dialog_open_pcb(&mut self, ctx: &egui::Context) {
        if let Some(pcb_path) = rfd::FileDialog::new()
            .add_filter("KiCad PCB", &["kicad_pcb"])
            .pick_file()
        {
            self.open_pcb_path(pcb_path, ctx);
        }
    }

    pub fn dialog_attach_sch(&mut self, ctx: &egui::Context) {
        if self.project.is_none() {
            self.status_msg = "Open a .kicad_pcb file first before attaching a schematic.".into();
            return;
        }
        if let Some(sch_path) = rfd::FileDialog::new()
            .add_filter("KiCad Schematic", &["kicad_sch"])
            .pick_file()
        {
            match kicad_io::parse_kicad_sch_file(&sch_path, &pcb_core::CancellationToken::new()) {
                Ok(doc) => {
                    if let Some(proj) = &mut self.project {
                        let count = kicad_io::merge_schematic_into_pcb(&doc, proj);
                        proj.source_sch_path = Some(sch_path.clone());
                        self.status_msg = format!("Merged {count} schematic symbols from {}", sch_path.display());
                        self.rebuild_scene(ctx);
                    }
                }
                Err(e) => self.status_msg = format!("Schematic parse failed: {e}"),
            }
        }
    }

    pub fn load_demo_board(&mut self, ctx: &egui::Context) {
        if let Some((pcb, sch)) = locate_demo_board_paths() {
            self.load_pcb_paths(pcb, sch, ctx);
        } else {
            self.status_msg = "Demo board samples/buck_regulator_demo.kicad_pcb not found.".into();
        }
    }

    fn load_pcb_paths(&mut self, pcb_path: PathBuf, sch_path: Option<PathBuf>, ctx: &egui::Context) {
        let opts = AssemblyOptions {
            search_paths: self.prefs.kicad_3d_search_paths.clone(),
            step_converter_cmd: self.prefs.step_converter_cmd.clone(),
        };
        self.jobs
            .spawn_load_project(pcb_path, sch_path, self.prefs.ui_colors.clone(), opts, ctx.clone());
    }

    pub fn rebuild_scene(&mut self, ctx: &egui::Context) {
        if let Some(proj) = self.project.clone() {
            let opts = AssemblyOptions {
                search_paths: self.prefs.kicad_3d_search_paths.clone(),
                step_converter_cmd: self.prefs.step_converter_cmd.clone(),
            };
            self.jobs
                .spawn_rebuild_scene(proj, self.prefs.ui_colors.clone(), opts, ctx.clone());
        }
    }

    pub fn start_simulation(&mut self, ctx: &egui::Context) {
        let Some(proj) = self.project.clone() else {
            return;
        };
        let budget =
            VramBudget::from_capabilities(&self.compute.capabilities, self.prefs.vram_budget_pct);
        let geo_key = SimGrid::geometry_fingerprint(
            &proj,
            self.prefs.sim_defaults.cell_size_mm,
            budget.budget_bytes,
        );
        let sim_key = compute_sim_input_fingerprint(
            geo_key,
            &proj,
            self.active_solver,
            &self.prefs,
            &self.probes,
        );

        // Exact-input simulation cache hit: restore immediately without re-running the solver.
        if let Some(cached) = self.sim_result_cache.get(&sim_key).cloned() {
            self.sim_grid = cached.grid.clone();
            self.time_series = cached.time_series;
            self.circuit_ts = Arc::clone(&cached.circuit_ts);
            self.element_metrics = cached.snapshot.element_metrics.clone();
            self.hotpaths = cached.snapshot.hotpaths.clone();
            self.last_snapshot = Some(cached.snapshot);
            self.snapshot_version = self.snapshot_version.wrapping_add(1);
            self.heatmap_cache.clear();
            self.refresh_heatmap_texture();
            self.status_msg = format!("{} (cached)", cached.summary);
            return;
        }

        let cached_grid = self
            .cached_sim_grid
            .as_ref()
            .filter(|(k, _)| *k == geo_key)
            .map(|(_, g)| Arc::clone(g));

        self.active_sim_geo_key = Some(geo_key);
        self.active_sim_cache_key = Some(sim_key);
        self.time_series.clear();
        self.hotpaths.clear();
        self.status_msg = format!("Running {}…", self.active_solver.meta().name);
        self.jobs.spawn_simulation(
            proj,
            self.active_solver,
            self.compute.clone(),
            self.prefs.clone(),
            self.probes.clone(),
            cached_grid,
            ctx.clone(),
        );
    }

    pub fn apply_camera_preset(&mut self, preset: CameraPreset) {
        let (center, span) = if let Some(proj) = &self.project {
            let (mn, mx) = proj.board_bounds_mm();
            let span = (mx[0] - mn[0]).max(mx[1] - mn[1]).max(20.0);
            (proj.board_center_mm(), span)
        } else {
            ([30.0, -20.0, 0.8], 60.0)
        };
        self.camera.set_preset(preset, center, span);
    }

    pub fn add_probe_at(&mut self, pos_mm: [f32; 3]) {
        let id = self.next_probe_id;
        self.next_probe_id += 1;
        let color = self.prefs.ui_colors.probe_color((id as usize).saturating_sub(1));
        self.probes.push(Probe {
            id,
            name: format!("Probe {id}"),
            enabled: true,
            position_mm: pos_mm,
            radius_mm: self.prefs.sim_defaults.default_probe_radius_mm,
            scope: ProbeScope::LayerDisk {
                copper_layer_idx: self.heatmap_layer_idx,
            },
            aggregation: ProbeAggregation::PeakMax,
            color,
        });
        self.selected = Some(ElementId::Probe(id));
    }

    fn seed_default_probes(&mut self) {
        self.probes.clear();
        self.next_probe_id = 1;
        let Some(proj) = &self.project else { return };
        let z_top = proj.stackup.total_thickness_mm;

        if let Some(q1) = proj.footprint_by_ref("Q1") {
            let c0 = self.prefs.ui_colors.probe_color(0);
            self.probes.push(Probe {
                id: 1,
                name: "Q1 MOSFET".into(),
                enabled: true,
                position_mm: [q1.pos_mm[0], q1.pos_mm[1], z_top],
                radius_mm: 3.5,
                scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
                aggregation: ProbeAggregation::PeakMax,
                color: c0,
            });
            self.next_probe_id = 2;
        }
        // Narrow +5V bottleneck trace near (40, -20)
        if proj.segments.iter().any(|s| s.net_id == 4 && (s.width_mm - 0.35).abs() < 0.02) {
            let c1 = self.prefs.ui_colors.probe_color(1);
            self.probes.push(Probe {
                id: 2,
                name: "5V Bottleneck".into(),
                enabled: true,
                position_mm: [40.0, -20.0, z_top],
                radius_mm: 2.0,
                scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
                aggregation: ProbeAggregation::PeakMax,
                color: c1,
            });
            self.next_probe_id = 3;
        }
    }

    pub fn refresh_heatmap_texture(&mut self) {
        if !self.show_heatmap_overlay {
            self.heatmap = None;
            self.heatmap_range = None;
            return;
        }
        let (Some(grid), Some(snap)) = (&self.sim_grid, &self.last_snapshot) else {
            self.heatmap = None;
            self.heatmap_range = None;
            return;
        };

        let layer = self
            .heatmap_layer_idx
            .min(grid.num_layers.saturating_sub(1));
        let colormap = self.prefs.visual_settings.colormap;
        let scale_mode = self.prefs.visual_settings.heatmap_scale_mode;
        let cache_key = (
            self.snapshot_version,
            self.active_field,
            layer,
            colormap,
            scale_mode,
        );
        if let Some((cached_hm, cached_range)) = self.heatmap_cache.get(&cache_key) {
            self.heatmap = Some(Arc::clone(cached_hm));
            self.heatmap_range = Some(*cached_range);
            return;
        }

        let plane = grid.nx * grid.ny;
        let offset = layer * plane;
        if plane == 0 || snap.temperature_c.len() < offset + plane {
            self.heatmap = None;
            self.heatmap_range = None;
            return;
        }

        let values: &[f32] = match self.active_field {
            FieldQuantity::TemperatureC => &snap.temperature_c,
            FieldQuantity::VoltageV => &snap.voltage_v,
            FieldQuantity::VoltageDropMv => &snap.voltage_drop_mv,
            FieldQuantity::CurrentA => &snap.current_a,
            FieldQuantity::CurrentDensityAMm2 => &snap.current_density_a_mm2,
            FieldQuantity::PowerDensityMwMm3 => &snap.power_density_mw_mm3,
        };
        let slice = &values[offset..offset + plane];
        let mask_slice = &grid.copper_mask[offset..offset + plane];
        let copper_only = self.active_field != FieldQuantity::TemperatureC;

        let (mn, mx, true_peak) =
            compute_heatmap_scale_range(slice, mask_slice, copper_only, scale_mode);
        let inv_span = 1.0 / (mx - mn).max(1e-6);

        let nx = grid.nx;
        let ny = grid.ny;
        let mut rgba = vec![0u8; plane * 4];
        rgba.par_chunks_mut(nx * 4).enumerate().for_each(|(y, row)| {
            let row_base = y * nx;
            for x in 0..nx {
                let i = row_base + x;
                let dst = x * 4;
                if copper_only && mask_slice[i] == 0 {
                    row[dst + 3] = 0;
                    continue;
                }
                let t = ((slice[i] - mn) * inv_span).clamp(0.0, 1.0);
                let mut col = sample_colormap(colormap, t);
                if !copper_only {
                    // Ambient-faded thermal alpha keeps cool board regions readable under the overlay.
                    let alpha_f = 0.18 + 0.72 * t.powf(0.65);
                    col[3] = (alpha_f * 255.0).round() as u8;
                }
                row[dst..dst + 4].copy_from_slice(&col);
            }
        });

        // 1-pass parallel RGB dilation into adjacent transparent pixels prevents dark fringes on linear filtering.
        if copper_only {
            let src = rgba.clone();
            rgba.par_chunks_mut(nx * 4).enumerate().for_each(|(y, row)| {
                let y_i = y as isize;
                for x in 0..nx {
                    let dst = x * 4;
                    let src_i = (y * nx + x) * 4;
                    if src[src_i + 3] > 0 {
                        continue;
                    }
                    let mut sum = [0u32; 3];
                    let mut cnt = 0u32;
                    for dy in -1isize..=1 {
                        let ny_i = y_i + dy;
                        if ny_i < 0 || ny_i >= ny as isize {
                            continue;
                        }
                        let nrow = ny_i as usize * nx;
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx_i = x as isize + dx;
                            if nx_i >= 0 && nx_i < nx as isize {
                                let ni = (nrow + nx_i as usize) * 4;
                                if src[ni + 3] > 0 {
                                    sum[0] += src[ni] as u32;
                                    sum[1] += src[ni + 1] as u32;
                                    sum[2] += src[ni + 2] as u32;
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    if let Some(r) = sum[0].checked_div(cnt) {
                        row[dst] = r as u8;
                        row[dst + 1] = (sum[1] / cnt) as u8;
                        row[dst + 2] = (sum[2] / cnt) as u8;
                    }
                }
            });
        }

        let min_xy = grid.origin_mm;
        let max_xy = [
            grid.origin_mm[0] + nx as f32 * grid.cell_size_mm,
            grid.origin_mm[1] + ny as f32 * grid.cell_size_mm,
        ];
        let board_t = self.scene.board_thickness_mm.max(0.4);
        let z_mm = if layer == 0 {
            board_t + 0.056
        } else if grid.num_layers > 1 && layer + 1 == grid.num_layers {
            -0.056
        } else {
            grid.layer_z_mm[layer] + 0.024
        };
        self.heatmap_version_counter = self.heatmap_version_counter.wrapping_add(1).max(1);
        let overlay = Arc::new(HeatmapOverlay {
            version: self.heatmap_version_counter,
            width: nx as u32,
            height: ny as u32,
            rgba,
            min_xy,
            max_xy,
            z_mm,
            alpha: if copper_only { 0.88 } else { 1.0 },
        });
        if self.heatmap_cache.len() >= 24 {
            self.heatmap_cache.clear();
        }
        self.heatmap_cache
            .insert(cache_key, (Arc::clone(&overlay), (mn, mx, true_peak)));
        self.heatmap = Some(overlay);
        self.heatmap_range = Some((mn, mx, true_peak));
    }

    fn process_events(&mut self, ctx: &egui::Context) {
        let events = self.jobs.poll_events();
        let mut need_heatmap_refresh = false;
        let mut trigger_auto_sim = false;
        for ev in events {
            match ev {
                JobEvent::Progress(p) => {
                    self.status_msg = format!("{} — {}", p.stage, p.detail);
                }
                JobEvent::ProjectLoaded {
                    project,
                    scene,
                    grid_hint,
                } => {
                    let preserve_cam = std::mem::take(&mut self.pending_hot_reload_preserve_camera);
                    let auto_sim = std::mem::take(&mut self.pending_hot_reload_auto_sim);
                    let pending_bc = self.pending_hot_reload_bc.take();
                    let focus_ref = self.pending_hot_reload_focus_ref.take();

                    let mut proj = *project;
                    if let Some(bc) = pending_bc {
                        proj.boundary_conditions = bc;
                    }
                    self.record_watched_files(&proj);
                    self.status_msg = if preserve_cam {
                        format!("Hot-reloaded '{}' ({grid_hint})", proj.name)
                    } else {
                        format!("Loaded '{}' ({grid_hint})", proj.name)
                    };
                    let focus_eid = focus_ref
                        .as_deref()
                        .and_then(|r| proj.footprint_by_ref(r))
                        .map(|fp| ElementId::Footprint(fp.id));
                    self.project = Some(proj);
                    self.scene = scene;
                    self.scene_version += 1;
                    self.sim_grid = None;
                    self.cached_sim_grid = None;
                    self.sim_result_cache.clear();
                    self.active_sim_geo_key = None;
                    self.active_sim_cache_key = None;
                    self.last_snapshot = None;
                    self.snapshot_version = self.snapshot_version.wrapping_add(1);
                    self.heatmap_cache.clear();
                    self.heatmap = None;
                    self.heatmap_range = None;
                    self.hotpaths.clear();
                    self.hidden_zones.clear();
                    self.highlighted_power_labels.clear();
                    self.highlighted_net_ids.clear();
                    self.element_metrics.clear();
                    self.time_series.clear();
                    self.circuit_ts = Arc::new(CircuitTimeSeries::default());
                    if !preserve_cam {
                        self.seed_default_probes();
                        self.apply_camera_preset(CameraPreset::Iso);
                    }
                    if let Some(eid) = focus_eid {
                        self.selected = Some(eid);
                    }
                    if auto_sim {
                        trigger_auto_sim = true;
                    }
                }
                JobEvent::SceneRebuilt { scene } => {
                    if let Some(proj) = self.project.as_mut() {
                        scene.sync_footprint_sources(proj);
                    }
                    self.scene = scene;
                    self.scene_version += 1;
                    self.status_msg = "Rebuilt 3D PCB assembly.".into();
                }
                JobEvent::SimGridReady { grid } => {
                    if let Some(geo_key) = self.active_sim_geo_key {
                        self.cached_sim_grid = Some((geo_key, Arc::clone(&grid)));
                    }
                    self.sim_grid = Some(grid);
                }
                JobEvent::SimFrame(snap) => {
                    for (pid, qty, val) in &snap.probe_samples {
                        self.time_series.push(*pid, *qty, snap.sim_time_s, *val);
                    }
                    if !snap.circuit_ts.is_empty() {
                        self.circuit_ts = Arc::clone(&snap.circuit_ts);
                        self.project_mna_waveforms_to_probes();
                    }
                    if snap.heatmap_dirty || !snap.element_metrics.is_empty() {
                        self.element_metrics = snap.element_metrics.clone();
                    }
                    if snap.heatmap_dirty || !snap.hotpaths.is_empty() {
                        self.hotpaths = snap.hotpaths.clone();
                    }
                    self.status_msg = format!(
                        "{} — t = {:.2} s | Tmax = {:.1} °C | ΔVmax = {:.1} mV",
                        snap.progress.stage, snap.sim_time_s, snap.temp_max_c, snap.max_drop_mv
                    );
                    if snap.heatmap_dirty || self.last_snapshot.is_none() {
                        self.snapshot_version = self.snapshot_version.wrapping_add(1);
                        self.heatmap_cache.clear();
                        need_heatmap_refresh = true;
                    }
                    self.last_snapshot = Some(*snap);
                }
                JobEvent::CircuitTimeSeriesReady(cts) => {
                    self.circuit_ts = cts;
                    self.project_mna_waveforms_to_probes();
                }
                JobEvent::SimFinished { summary } => {
                    if let (Some(sim_key), Some(snap)) = (
                        self.active_sim_cache_key.take(),
                        self.last_snapshot.as_ref(),
                    ) {
                        if self.sim_result_cache.len() >= 8 {
                            self.sim_result_cache.clear();
                        }
                        self.sim_result_cache.insert(
                            sim_key,
                            CachedSimOutcome {
                                grid: self.sim_grid.clone(),
                                snapshot: snap.clone(),
                                time_series: self.time_series.clone(),
                                circuit_ts: Arc::clone(&self.circuit_ts),
                                summary: summary.clone(),
                            },
                        );
                    }
                    self.status_msg = summary;
                }
                JobEvent::Cancelled { label } => {
                    self.status_msg = format!("Cancelled: {label}");
                }
                JobEvent::Failed { label, error } => {
                    self.status_msg = format!("Failed ({label}): {error}");
                }
            }
        }
        if need_heatmap_refresh {
            self.refresh_heatmap_texture();
        }
        if trigger_auto_sim && self.project.is_some() {
            self.start_simulation(ctx);
        }
    }

    fn record_watched_files(&mut self, proj: &PcbProject) {
        self.watched_files.clear();
        let mut track = |p: &PathBuf| {
            if let Ok(mt) = std::fs::metadata(p).and_then(|m| m.modified()) {
                self.watched_files.insert(p.clone(), mt);
            }
        };
        if let Some(pcb) = &proj.source_pcb_path {
            track(pcb);
            if let Some(dir) = pcb.parent()
                && let Ok(entries) = std::fs::read_dir(dir)
            {
                for ent in entries.flatten() {
                    let ep = ent.path();
                    if ep
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("kicad_sch"))
                    {
                        track(&ep);
                    }
                }
            }
        }
        if let Some(sch) = &proj.source_sch_path {
            track(sch);
        }
    }

    fn process_live_sync_and_watch(&mut self, ctx: &egui::Context) {
        // 1. Drain commands pushed by `raptor-mcp` over loopback HTTP.
        let mut cmds = Vec::new();
        if let Some(rx) = &self.live_sync_rx {
            while let Ok(cmd) = rx.try_recv() {
                cmds.push(cmd);
            }
        }
        for cmd in cmds {
            if let Some(field_str) = cmd.active_field.as_deref() {
                let qty = match field_str.trim().to_ascii_lowercase().as_str() {
                    "temp_c" | "temperature" | "temp" => Some(FieldQuantity::TemperatureC),
                    "voltage_v" | "voltage" => Some(FieldQuantity::VoltageV),
                    "drop_mv" | "voltage_drop_mv" => Some(FieldQuantity::VoltageDropMv),
                    "current_a" | "current" => Some(FieldQuantity::CurrentA),
                    "j_a_mm2" | "current_density" => Some(FieldQuantity::CurrentDensityAMm2),
                    "power_mw_mm3" | "power_density" => Some(FieldQuantity::PowerDensityMwMm3),
                    _ => None,
                };
                if let Some(q) = qty {
                    self.active_field = q;
                    self.refresh_heatmap_texture();
                }
            }
            let same_board = match (&cmd.pcb_path, self.project.as_ref().and_then(|p| p.source_pcb_path.as_ref())) {
                (Some(req), Some(cur)) => {
                    PathBuf::from(req)
                        .canonicalize()
                        .ok()
                        .zip(cur.canonicalize().ok())
                        .is_some_and(|(a, b)| a == b)
                }
                (None, Some(_)) => true,
                _ => false,
            };
            if cmd.action == "view" {
                if let (Some(bc), Some(proj)) = (cmd.boundary_conditions, self.project.as_mut())
                    && same_board
                {
                    proj.boundary_conditions = bc;
                    self.status_msg = "Synced boundary conditions from raptor-mcp.".into();
                }
                if let (Some(r), Some(proj)) = (cmd.focus_ref.as_deref(), self.project.as_ref())
                    && let Some(fp) = proj.footprint_by_ref(r)
                {
                    self.selected = Some(ElementId::Footprint(fp.id));
                }
                if cmd.auto_sim && self.project.is_some() && !self.jobs.is_busy() {
                    self.start_simulation(ctx);
                }
                continue;
            }
            if !self.hot_reload_enabled && cmd.action == "reload" {
                continue;
            }
            if let Some(raw_pcb) = cmd.pcb_path {
                let target = PathBuf::from(&raw_pcb);
                if target.is_file() {
                    self.pending_hot_reload_preserve_camera = same_board;
                    self.pending_hot_reload_auto_sim = cmd.auto_sim;
                    self.pending_hot_reload_bc = cmd.boundary_conditions;
                    self.pending_hot_reload_focus_ref = cmd.focus_ref;
                    self.status_msg = format!("Live reload requested: {}", target.display());
                    self.load_pcb_paths(target, None, ctx);
                }
            } else if same_board
                && let Some(cur) = self
                    .project
                    .as_ref()
                    .and_then(|p| p.source_pcb_path.clone())
            {
                self.pending_hot_reload_preserve_camera = true;
                self.pending_hot_reload_auto_sim = cmd.auto_sim;
                self.pending_hot_reload_bc = cmd.boundary_conditions;
                self.pending_hot_reload_focus_ref = cmd.focus_ref;
                self.load_pcb_paths(cur, None, ctx);
            }
        }

        // 2. Fallback file-mtime watcher (polls every 500 ms so external KiCad edits also auto-reload).
        if self.hot_reload_enabled && !self.jobs.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(500));
            if self.last_watch_poll.elapsed() >= Duration::from_millis(500) {
                self.last_watch_poll = Instant::now();
                let changed_file = self.watched_files.iter().find_map(|(path, old_mt)| {
                    let new_mt = std::fs::metadata(path).and_then(|m| m.modified()).ok()?;
                    (new_mt != *old_mt).then(|| path.clone())
                });
                if let Some(changed) = changed_file
                    && let Some(pcb) = self
                        .project
                        .as_ref()
                        .and_then(|p| p.source_pcb_path.clone())
                    && pcb.is_file()
                {
                    let fname = changed
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file");
                    self.status_msg = format!("Detected disk change in {fname} — hot-reloading…");
                    self.pending_hot_reload_preserve_camera = true;
                    self.pending_hot_reload_auto_sim = false;
                    self.load_pcb_paths(pcb, None, ctx);
                }
            }
        }
    }

    /// Projects high-resolution transient MNA RLC pin waveforms onto enabled spatial probes
    /// so the main **Time Graphs → Probes** tab displays smooth `Current [A]` and `Voltage [V]`
    /// curves instead of coarse thermal-interval samples.
    fn project_mna_waveforms_to_probes(&mut self) {
        let Some(proj) = &self.project else {
            return;
        };
        if self.circuit_ts.pins.is_empty() {
            return;
        }
        for probe in &self.probes {
            if !probe.enabled {
                continue;
            }
            let max_dist = (probe.radius_mm + 4.0).max(6.0);
            let mut best_pin: Option<(f32, &pcb_core::PinWaveform)> = None;
            let mut best_net: Option<(f32, &pcb_core::PinWaveform)> = None;

            for pad in &proj.pads {
                let d = (pad.pos_mm[0] - probe.position_mm[0])
                    .hypot(pad.pos_mm[1] - probe.position_mm[1]);
                if d > max_dist {
                    continue;
                }
                if let Some(pw) = self.circuit_ts.pin(pad.footprint_id, &pad.number) {
                    if best_pin.is_none_or(|(bd, _)| d < bd) {
                        best_pin = Some((d, pw));
                    }
                } else if pad.net_id != 0
                    && let Some(pw) = self
                        .circuit_ts
                        .pins
                        .values()
                        .find(|p| p.net_id == pad.net_id)
                    && best_net.is_none_or(|(bd, _)| d < bd)
                {
                    best_net = Some((d, pw));
                }
            }

            if let Some((_, pw)) = best_pin.or(best_net) {
                if !pw.voltage_v.is_empty() {
                    self.time_series
                        .series
                        .insert((probe.id, FieldQuantity::VoltageV), pw.voltage_v.clone());
                }
                if !pw.current_a.is_empty() {
                    self.time_series
                        .series
                        .insert((probe.id, FieldQuantity::CurrentA), pw.current_a.clone());
                }
            }
        }
    }

    /// Resolves all active power-label category highlights + individual net highlights
    /// into a `net_id -> RGBA` map for zero-rebuild 3D viewport rendering.
    pub fn resolved_highlighted_nets(&self) -> HashMap<u32, [f32; 4]> {
        let mut map = HashMap::new();
        if let Some(proj) = &self.project
            && !self.highlighted_power_labels.is_empty()
        {
            for net in &proj.nets {
                if net.name.is_empty() {
                    continue;
                }
                let active_v = proj
                    .boundary_conditions
                    .voltage_sources
                    .iter()
                    .find(|vs| vs.net_id == net.id && vs.enabled)
                    .map(|vs| vs.voltage_v);
                if let Some(cat) = classify_power_label(&net.name, net.hint, active_v)
                    && self.highlighted_power_labels.contains(&cat)
                {
                    map.insert(net.id, cat.color_rgba());
                }
            }
        }
        for (&nid, &col) in &self.highlighted_net_ids {
            map.insert(nid, col);
        }
        map
    }

    fn build_source_markers(&self) -> Vec<SourceMarker> {
        let Some(proj) = &self.project else {
            return Vec::new();
        };
        let z_top = proj.stackup.total_thickness_mm;
        let pad_z = |layers: &[String]| -> f32 {
            if layers.iter().any(|l| l == "F.Cu" || l == "*.Cu") {
                z_top
            } else {
                0.0
            }
        };
        let mut out = Vec::new();
        for vs in &proj.boundary_conditions.voltage_sources {
            if !vs.enabled {
                continue;
            }
            if let Some(pid) = vs.pad_id
                && let Some(pad) = proj.pads.iter().find(|p| p.id == pid)
            {
                let color = if vs.voltage_v.abs() < 1e-4 {
                    [0.35, 0.80, 0.96, 1.0] // GND cyan-blue
                } else {
                    [0.98, 0.78, 0.28, 1.0] // Voltage rail gold
                };
                out.push(SourceMarker {
                    pos_mm: [pad.pos_mm[0], pad.pos_mm[1], pad_z(&pad.layers)],
                    is_voltage: true,
                    is_source: true,
                    enabled: vs.enabled,
                    color,
                });
            }
        }
        for ld in &proj.boundary_conditions.current_loads {
            if !ld.enabled {
                continue;
            }
            if let Some(pid) = ld.pad_id
                && let Some(pad) = proj.pads.iter().find(|p| p.id == pid)
            {
                let color = if ld.is_source {
                    [0.45, 0.95, 0.62, 1.0] // Current source emerald
                } else {
                    [0.98, 0.48, 0.24, 1.0] // Current sink/load orange
                };
                out.push(SourceMarker {
                    pos_mm: [pad.pos_mm[0], pad.pos_mm[1], pad_z(&pad.layers)],
                    is_voltage: false,
                    is_source: ld.is_source,
                    enabled: ld.enabled,
                    color,
                });
            }
        }
        out
    }

    pub fn attach_voltage_source(
        &mut self,
        net_id: u32,
        footprint_id: Option<u32>,
        pad_id: Option<u32>,
        voltage_v: f32,
        name: String,
    ) {
        let Some(proj) = self.project.as_mut() else {
            return;
        };
        proj.boundary_conditions
            .voltage_sources
            .push(pcb_core::VoltageSource {
                name,
                net_id,
                footprint_id,
                pad_id,
                voltage_v,
                series_resistance_ohm: 0.0,
                waveform: pcb_core::LoadWaveform::Constant,
                enabled: true,
            });
        self.status_msg = format!("Attached voltage source ({voltage_v:.2} V).");
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_current_load(
        &mut self,
        net_id: u32,
        footprint_id: Option<u32>,
        pad_id: Option<u32>,
        return_pad_id: Option<u32>,
        is_source: bool,
        current_a: f32,
        name: String,
    ) {
        let Some(proj) = self.project.as_mut() else {
            return;
        };
        proj.boundary_conditions
            .current_loads
            .push(pcb_core::CurrentLoad {
                name,
                net_id,
                footprint_id,
                pad_id,
                return_pad_id,
                is_source,
                current_a,
                waveform: pcb_core::LoadWaveform::Constant,
                enabled: true,
            });
        let kind = if is_source { "source" } else { "load" };
        self.status_msg = format!("Attached current {kind} ({current_a:.2} A).");
    }

    fn is_element_pickable(&self, id: ElementId) -> bool {
        match id {
            ElementId::Zone(zid) => {
                if self.hidden_zones.contains(&zid) {
                    return false;
                }
                self.project
                    .as_ref()
                    .and_then(|p| p.zones.iter().find(|z| z.id == zid))
                    .is_none_or(|z| !self.hidden_layers.contains(&z.layer_name))
            }
            ElementId::Footprint(fid) => {
                if !self.prefs.visual_settings.show_components {
                    return false;
                }
                self.project
                    .as_ref()
                    .and_then(|p| p.footprints.iter().find(|f| f.id == fid))
                    .is_none_or(|f| !self.hidden_layers.contains(&f.layer_name))
            }
            ElementId::Segment(sid) => self
                .project
                .as_ref()
                .and_then(|p| p.segments.iter().find(|s| s.id == sid))
                .is_none_or(|s| !self.hidden_layers.contains(&s.layer_name)),
            ElementId::Arc(aid) => self
                .project
                .as_ref()
                .and_then(|p| p.arcs.iter().find(|a| a.id == aid))
                .is_none_or(|a| !self.hidden_layers.contains(&a.layer_name)),
            ElementId::Pad(pid) => {
                let Some(proj) = &self.project else {
                    return true;
                };
                let Some(pad) = proj.pads.iter().find(|p| p.id == pid) else {
                    return true;
                };
                if pad.layers.iter().any(|l| l == "*.Cu") || pad.kind == pcb_core::PadKind::ThruHole
                {
                    proj.stackup
                        .copper_layers()
                        .iter()
                        .any(|l| !self.hidden_layers.contains(&l.name))
                } else {
                    pad.layers
                        .iter()
                        .filter(|l| l.ends_with(".Cu"))
                        .any(|l| !self.hidden_layers.contains(l))
                }
            }
            ElementId::Via(_) => !self.hidden_layers.contains("Vias"),
            ElementId::BoardSubstrate => !self.hidden_layers.contains("Substrate"),
            ElementId::Probe(_) => self.prefs.visual_settings.show_probes,
        }
    }

    fn draw_viewport(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let vp_px = [
            (rect.width() * ppp).max(64.0) as u32,
            (rect.height() * ppp).max(64.0) as u32,
        ];
        let aspect = rect.width() / rect.height().max(1.0);

        // Camera orbit / pan / zoom interactions
        if resp.dragged_by(egui::PointerButton::Secondary)
            || (resp.dragged_by(egui::PointerButton::Primary)
                && ui.input(|i| i.modifiers.alt))
        {
            let d = resp.drag_delta();
            self.camera.orbit([d.x, d.y]);
        }
        if resp.dragged_by(egui::PointerButton::Middle) {
            let d = resp.drag_delta();
            self.camera.pan([d.x, d.y], rect.height());
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.camera.zoom(scroll);
            }
        }

        // Hover raycast world coordinates
        if let Some(pointer) = resp.hover_pos() {
            let u = (pointer.x - rect.left()) / rect.width().max(1.0);
            let v = (pointer.y - rect.top()) / rect.height().max(1.0);
            let (orig, dir) = self.camera.screen_ray(u, v, aspect);
            if dir.z.abs() > 1e-4 {
                let z_plane = self
                    .project
                    .as_ref()
                    .map(|p| p.stackup.total_thickness_mm)
                    .unwrap_or(1.6);
                let t = (z_plane - orig.z) / dir.z;
                if t > 0.0 {
                    let p = orig + dir * t;
                    self.hovered_world_mm = Some(p.to_array());
                }
            }
        }

        // Left-click: place probe OR BVH element pick
        if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(pointer) = resp.interact_pointer_pos()
        {
            let u = (pointer.x - rect.left()) / rect.width().max(1.0);
            let v = (pointer.y - rect.top()) / rect.height().max(1.0);
            let (orig, dir) = self.camera.screen_ray(u, v, aspect);
            if self.probe_place_mode {
                if let Some(wp) = self.hovered_world_mm {
                    self.add_probe_at(wp);
                    self.probe_place_mode = false;
                }
            } else {
                let hits = self.scene.picker.pick_ray(orig, dir);
                if let Some(first) = hits.into_iter().find(|h| self.is_element_pickable(h.element_id)) {
                    self.selected = Some(first.element_id);
                    self.right_tab = RightTab::Inspector;
                } else {
                    self.selected = None;
                }
            }
        }

        let source_markers: Vec<SourceMarker> = if self.show_source_markers {
            self.build_source_markers()
        } else {
            Vec::new()
        };
        let ghost_mode = self.prefs.visual_settings.auto_ghost_on_heatmap && self.heatmap.is_some();
        let highlighted_nets = self.resolved_highlighted_nets();
        let cb = egui_wgpu::Callback::new_paint_callback(
            rect,
            PcbViewportCallback {
                scene: self.scene.clone(),
                scene_version: self.scene_version,
                viewport_px: vp_px,
                camera: self.camera.clone(),
                colors: self.prefs.ui_colors.clone(),
                hidden_layers: self.hidden_layers.clone(),
                hidden_zones: self.hidden_zones.clone(),
                show_components: self.prefs.visual_settings.show_components,
                show_probes: self.prefs.visual_settings.show_probes,
                show_source_markers: self.show_source_markers,
                ghost_mode,
                ghost_opacity: self.prefs.visual_settings.ghost_board_opacity,
                selected: self.selected,
                highlighted_nets,
                probes: self.probes.clone(),
                source_markers,
                heatmap: self.heatmap.clone(),
            },
        );
        ui.painter().add(cb);

        // Floating per-trace current measurement callouts projected over traces in 3D
        if self.show_trace_currents && !self.element_metrics.is_empty() {
            self.draw_trace_current_overlays(ui, rect, aspect);
        }

        // Compact floating colorbar legend when a simulation heatmap is active
        let legend_box_rect = if let Some((mn, mx, true_peak)) = self.heatmap_range {
            let show_peak = self.prefs.visual_settings.heatmap_scale_mode
                == HeatmapScaleMode::AutoPercentile
                && true_peak > mx * 1.005;
            let bar_w = 18.0;
            let bar_h = 150.0;
            let pad = 14.0;
            let box_w = if show_peak { bar_w + 106.0 } else { bar_w + 86.0 };
            let box_h = if show_peak { bar_h + 54.0 } else { bar_h + 38.0 };
            let box_rect = Rect::from_min_size(
                pos2(rect.right() - box_w - pad, rect.bottom() - box_h - pad),
                vec2(box_w, box_h),
            );
            ui.painter().rect_filled(
                box_rect,
                CornerRadius::same(8),
                Color32::from_rgba_unmultiplied(18, 17, 24, 215),
            );
            ui.painter().rect_stroke(
                box_rect,
                CornerRadius::same(8),
                Stroke::new(1.0, hex_to_color32(self.prefs.ui_colors.border_subtle)),
                egui::StrokeKind::Inside,
            );
            let grad_x = box_rect.left() + 10.0;
            let grad_top = box_rect.top() + 24.0;
            let slices = 32usize;
            let sh = bar_h / slices as f32;
            for s in 0..slices {
                let t = 1.0 - (s as f32 + 0.5) / slices as f32;
                let c = sample_colormap(self.prefs.visual_settings.colormap, t);
                let sr = Rect::from_min_size(pos2(grad_x, grad_top + s as f32 * sh), vec2(bar_w, sh + 0.6));
                ui.painter()
                    .rect_filled(sr, 0.0, Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 255));
            }
            let text_col = hex_to_color32(self.prefs.ui_colors.text_primary);
            ui.painter().text(
                pos2(box_rect.left() + 10.0, box_rect.top() + 8.0),
                Align2::LEFT_TOP,
                format!("{} [{}]", self.active_field.label(), self.active_field.unit()),
                FontId::proportional(11.0),
                text_col,
            );
            let top_label = if show_peak {
                format!("≥{mx:.2}")
            } else {
                format!("{mx:.2}")
            };
            ui.painter().text(
                pos2(grad_x + bar_w + 6.0, grad_top),
                Align2::LEFT_TOP,
                top_label,
                FontId::monospace(10.5),
                text_col,
            );
            ui.painter().text(
                pos2(grad_x + bar_w + 6.0, grad_top + bar_h * 0.5),
                Align2::LEFT_CENTER,
                format!("{:.2}", 0.5 * (mn + mx)),
                FontId::monospace(10.5),
                text_col,
            );
            ui.painter().text(
                pos2(grad_x + bar_w + 6.0, grad_top + bar_h),
                Align2::LEFT_BOTTOM,
                format!("{mn:.2}"),
                FontId::monospace(10.5),
                text_col,
            );
            if show_peak {
                let warn_col = hex_to_color32(self.prefs.ui_colors.status_warning);
                ui.painter().text(
                    pos2(box_rect.left() + 10.0, box_rect.bottom() - 6.0),
                    Align2::LEFT_BOTTOM,
                    format!("Peak: {true_peak:.2}"),
                    FontId::monospace(10.0),
                    warn_col,
                );
            }
            Some(box_rect)
        } else {
            None
        };

        // Floating HUDs: Overlay selector dropdown (bottom-right next to legend) + Power-rail highlight bar (top-left)
        self.draw_viewport_overlay_hud(ui.ctx(), rect, legend_box_rect);
        self.draw_viewport_power_rail_hud(ui.ctx(), rect);

        // Subtle viewport interaction hint
        if self.project.is_none() {
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Loading KiCad 10 Demo Board…",
                FontId::proportional(16.0),
                hex_to_color32(self.prefs.ui_colors.accent_secondary),
            );
        } else if self.probe_place_mode {
            ui.painter().text(
                pos2(rect.center().x, rect.top() + 56.0),
                Align2::CENTER_TOP,
                RichText::new("Click on the PCB to place a probe (Esc to cancel)").text().to_string(),
                FontId::proportional(13.0),
                hex_to_color32(self.prefs.ui_colors.accent_primary),
            );
        }
    }

    fn draw_trace_current_overlays(&self, ui: &egui::Ui, rect: Rect, aspect: f32) {
        let Some(proj) = &self.project else {
            return;
        };
        let total_t = proj.stackup.total_thickness_mm.max(0.4);
        let z_for_layer = |lname: &str| -> f32 {
            if lname == "F.Cu" {
                total_t + 0.14
            } else if lname == "B.Cu" {
                -0.14
            } else {
                proj.stackup.z_mid_for_copper(lname) + 0.06
            }
        };

        struct TraceCallout {
            eid: ElementId,
            pos_3d: glam::Vec3,
            current_a: f32,
            is_peak: bool,
            is_selected: bool,
        }

        let pick_callout_current = |m: &ElementMetrics, is_selected: bool| -> Option<(f32, bool)> {
            let settled = m.current_a.unwrap_or(0.0).abs();
            if settled >= 0.01 {
                return Some((settled, false));
            }
            if let Some(pk) = m.peak_current_a
                && pk >= 0.05
            {
                return Some((pk, true));
            }
            if is_selected && m.current_a.is_some() {
                return Some((settled, false));
            }
            None
        };

        let mut cands: Vec<TraceCallout> = Vec::new();
        for seg in &proj.segments {
            if self.hidden_layers.contains(&seg.layer_name) {
                continue;
            }
            let eid = ElementId::Segment(seg.id);
            let is_selected = self.selected == Some(eid);
            let Some(m) = self.element_metrics.get(&eid) else {
                continue;
            };
            let Some((cur_a, is_peak)) = pick_callout_current(m, is_selected) else {
                continue;
            };
            if !is_selected && seg.length_mm() < 0.35 {
                continue;
            }
            let mid = [
                0.5 * (seg.start_mm[0] + seg.end_mm[0]),
                0.5 * (seg.start_mm[1] + seg.end_mm[1]),
                z_for_layer(&seg.layer_name),
            ];
            cands.push(TraceCallout {
                eid,
                pos_3d: glam::Vec3::from_array(mid),
                current_a: cur_a,
                is_peak,
                is_selected,
            });
        }
        for arc in &proj.arcs {
            if self.hidden_layers.contains(&arc.layer_name) {
                continue;
            }
            let eid = ElementId::Arc(arc.id);
            let is_selected = self.selected == Some(eid);
            let Some(m) = self.element_metrics.get(&eid) else {
                continue;
            };
            let Some((cur_a, is_peak)) = pick_callout_current(m, is_selected) else {
                continue;
            };
            let mid = [arc.mid_mm[0], arc.mid_mm[1], z_for_layer(&arc.layer_name)];
            cands.push(TraceCallout {
                eid,
                pos_3d: glam::Vec3::from_array(mid),
                current_a: cur_a,
                is_peak,
                is_selected,
            });
        }

        cands.sort_by(|a, b| {
            b.is_selected.cmp(&a.is_selected).then_with(|| {
                b.current_a
                    .partial_cmp(&a.current_a)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });

        let painter = ui.painter().with_clip_rect(rect);
        let accent = hex_to_color32(self.prefs.ui_colors.accent_primary);
        let safe_rect = rect.shrink2(vec2(16.0, 52.0));
        let mut placed: Vec<Rect> = Vec::new();
        let max_labels = 24usize;

        for c in cands {
            if placed.len() >= max_labels && !c.is_selected {
                break;
            }
            let Some([u, v, _ndc_z]) = self.camera.world_to_viewport(c.pos_3d, aspect) else {
                continue;
            };
            let screen_pt = pos2(rect.left() + u * rect.width(), rect.top() + v * rect.height());
            if !safe_rect.contains(screen_pt) {
                continue;
            }

            let label = if c.is_peak {
                format!("pk {}", format_current_a(c.current_a))
            } else {
                format_current_a(c.current_a)
            };
            let font = FontId::monospace(10.5);
            let galley = painter.layout_no_wrap(label, font, Color32::WHITE);
            let pill_size = galley.size() + vec2(10.0, 4.0);
            let pill_pos = pos2(
                screen_pt.x - pill_size.x * 0.5,
                screen_pt.y - pill_size.y - 6.0,
            );
            let pill_rect = Rect::from_min_size(pill_pos, pill_size);
            let padded = pill_rect.expand(4.0);

            if !c.is_selected && placed.iter().any(|r| r.intersects(padded)) {
                continue;
            }

            let badge_col = if c.is_selected {
                accent
            } else if c.current_a >= 5.0 {
                Color32::from_rgb(0xFB, 0x71, 0x85) // coral hot
            } else if c.current_a >= 2.0 {
                Color32::from_rgb(0xFB, 0xBF, 0x24) // amber
            } else if c.current_a >= 0.5 {
                Color32::from_rgb(0x34, 0xD3, 0x99) // emerald
            } else {
                Color32::from_rgb(0x38, 0xBD, 0xF8) // cyan
            };

            painter.circle_filled(screen_pt, 2.5, badge_col);
            painter.line_segment(
                [screen_pt, pos2(screen_pt.x, pill_rect.bottom())],
                Stroke::new(1.0, badge_col.linear_multiply(0.8)),
            );
            painter.rect_filled(
                pill_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(15, 14, 22, 220),
            );
            painter.rect_stroke(
                pill_rect,
                CornerRadius::same(4),
                Stroke::new(if c.is_selected { 1.5 } else { 1.0 }, badge_col),
                egui::StrokeKind::Inside,
            );
            painter.galley(
                pos2(pill_rect.left() + 5.0, pill_rect.top() + 2.0),
                galley,
                badge_col,
            );
            let _ = c.eid;
            placed.push(padded);
        }
    }

    fn draw_viewport_overlay_hud(
        &mut self,
        ctx: &egui::Context,
        rect: Rect,
        legend_rect: Option<Rect>,
    ) {
        let anchor = if let Some(lr) = legend_rect {
            pos2(lr.left() - 10.0, lr.bottom())
        } else {
            pos2(rect.right() - 14.0, rect.bottom() - 14.0)
        };
        let border = hex_to_color32(self.prefs.ui_colors.border_subtle);
        let accent = hex_to_color32(self.prefs.ui_colors.accent_primary);

        egui::Area::new(egui::Id::unique("raptor_viewport_overlay_hud"))
            .order(egui::Order::Foreground)
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(anchor)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(18, 17, 24, 225))
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;

                            let selected_label = if !self.show_heatmap_overlay {
                                "Overlay: Off".to_string()
                            } else {
                                format!(
                                    "{} [{}]",
                                    self.active_field.short_label(),
                                    self.active_field.unit()
                                )
                            };

                            let mut changed = false;
                            egui::ComboBox::from_id_salt("viewport_overlay_selector")
                                .selected_text(selected_label)
                                .width(138.0)
                                .show_ui(ui, |ui| {
                                    for &q in FieldQuantity::ALL {
                                        let is_cur =
                                            self.show_heatmap_overlay && self.active_field == q;
                                        let txt = format!("{} [{}]", q.label(), q.unit());
                                        if ui.selectable_label(is_cur, txt).clicked() {
                                            self.active_field = q;
                                            self.show_heatmap_overlay = true;
                                            changed = true;
                                        }
                                    }
                                    ui.separator();
                                    if ui
                                        .selectable_label(
                                            !self.show_heatmap_overlay,
                                            "Off (No Overlay)",
                                        )
                                        .clicked()
                                    {
                                        self.show_heatmap_overlay = false;
                                        changed = true;
                                    }
                                });
                            if changed {
                                self.refresh_heatmap_texture();
                            }

                            // Quick copper layer switcher when board has multiple copper layers
                            let layer_names: Vec<String> = self
                                .project
                                .as_ref()
                                .map(|p| {
                                    p.stackup
                                        .copper_layers()
                                        .iter()
                                        .map(|l| l.name.clone())
                                        .collect()
                                })
                                .unwrap_or_default();
                            if layer_names.len() > 1 {
                                let cur_idx =
                                    self.heatmap_layer_idx.min(layer_names.len() - 1);
                                let mut layer_changed = false;
                                egui::ComboBox::from_id_salt("viewport_layer_selector")
                                    .selected_text(&layer_names[cur_idx])
                                    .width(64.0)
                                    .show_ui(ui, |ui| {
                                        for (i, lname) in layer_names.iter().enumerate() {
                                            if ui
                                                .selectable_value(
                                                    &mut self.heatmap_layer_idx,
                                                    i,
                                                    lname,
                                                )
                                                .changed()
                                            {
                                                layer_changed = true;
                                            }
                                        }
                                    });
                                if layer_changed {
                                    self.refresh_heatmap_texture();
                                }
                            }

                            // Trace current [A] callouts toggle
                            let btn_text = if self.show_trace_currents {
                                RichText::new("I Traces").small().strong().color(accent)
                            } else {
                                RichText::new("I Traces").small()
                            };
                            if ui
                                .toggle_value(&mut self.show_trace_currents, btn_text)
                                .on_hover_text(
                                    "Show live current [A] measurements directly over traces in 3D",
                                )
                                .changed()
                            {
                                // no-op; state toggled in place
                            }

                            // Heatmap scale mode toggle (P99.5 percentile vs Full Range)
                            let is_pct = self.prefs.visual_settings.heatmap_scale_mode
                                == HeatmapScaleMode::AutoPercentile;
                            let scale_lbl = if is_pct {
                                RichText::new("P99.5").small().strong().color(accent)
                            } else {
                                RichText::new("Full").small()
                            };
                            if ui
                                .button(scale_lbl)
                                .on_hover_text(
                                    "Toggle heatmap scaling between P99.5 auto-contrast (prevents single-pixel spike washout) and Full [min, max] range",
                                )
                                .clicked()
                            {
                                self.prefs.visual_settings.heatmap_scale_mode = if is_pct {
                                    HeatmapScaleMode::FullRange
                                } else {
                                    HeatmapScaleMode::AutoPercentile
                                };
                                self.refresh_heatmap_texture();
                            }
                        });
                    });
            });
    }

    fn draw_viewport_power_rail_hud(&mut self, ctx: &egui::Context, rect: Rect) {
        let Some(proj) = &self.project else {
            return;
        };

        // Group detected power rails into the 5 quick-highlight label buckets
        let mut bucket_nets: HashMap<PowerLabelCategory, Vec<String>> = HashMap::new();
        for net in &proj.nets {
            if net.name.is_empty() {
                continue;
            }
            let active_v = proj
                .boundary_conditions
                .voltage_sources
                .iter()
                .find(|vs| vs.net_id == net.id && vs.enabled)
                .map(|vs| vs.voltage_v);
            if let Some(cat) = classify_power_label(&net.name, net.hint, active_v) {
                bucket_nets.entry(cat).or_default().push(net.name.clone());
            }
        }

        let border = hex_to_color32(self.prefs.ui_colors.border_subtle);
        let muted = hex_to_color32(self.prefs.ui_colors.text_muted);

        egui::Area::new(egui::Id::unique("raptor_viewport_rail_hud"))
            .order(egui::Order::Foreground)
            .fixed_pos(pos2(rect.left() + 12.0, rect.top() + 12.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(18, 17, 24, 220))
                    .stroke(Stroke::new(1.0, border))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            ui.label(RichText::new("Highlight:").small().color(muted));

                            for &cat in PowerLabelCategory::ALL {
                                let nets = bucket_nets.get(&cat);
                                let count = nets.map(|v| v.len()).unwrap_or(0);
                                let active = self.highlighted_power_labels.contains(&cat);
                                let [r, g, b] = cat.color_rgb_u8();
                                let col = Color32::from_rgb(r, g, b);

                                let fill = if active {
                                    Color32::from_rgba_unmultiplied(r, g, b, 58)
                                } else {
                                    Color32::from_rgba_unmultiplied(30, 29, 40, 200)
                                };
                                let stroke_col = if active {
                                    col
                                } else if count > 0 {
                                    col.linear_multiply(0.45)
                                } else {
                                    border
                                };
                                let label_txt = if count > 0 {
                                    format!("● {} ({})", cat.label(), count)
                                } else {
                                    format!("● {}", cat.label())
                                };
                                let txt_col = if active {
                                    col
                                } else if count > 0 {
                                    hex_to_color32(self.prefs.ui_colors.text_primary)
                                } else {
                                    muted
                                };

                                let btn = egui::Button::new(
                                    RichText::new(label_txt).small().strong().color(txt_col),
                                )
                                .fill(fill)
                                .stroke(Stroke::new(if active { 1.5 } else { 1.0 }, stroke_col))
                                .corner_radius(CornerRadius::same(5));

                                let resp = ui.add_enabled(count > 0, btn);
                                if resp.clicked() {
                                    if active {
                                        self.highlighted_power_labels.remove(&cat);
                                    } else {
                                        self.highlighted_power_labels.insert(cat);
                                    }
                                }
                                let hover_tip = if let Some(names) = nets {
                                    format!(
                                        "Highlight {} rails in 3D:\n{}",
                                        cat.label(),
                                        names.join(", ")
                                    )
                                } else {
                                    format!("No {} rails detected on this board", cat.label())
                                };
                                resp.on_hover_text(hover_tip);
                            }

                            if (!self.highlighted_power_labels.is_empty()
                                || !self.highlighted_net_ids.is_empty())
                                && ui
                                    .small_button("×")
                                    .on_hover_text("Clear all power-rail highlights")
                                    .clicked()
                            {
                                self.highlighted_power_labels.clear();
                                self.highlighted_net_ids.clear();
                            }
                        });
                    });
            });
    }
}

fn compute_sim_input_fingerprint(
    geo_key: u64,
    project: &PcbProject,
    solver: SolverId,
    prefs: &AppPreferences,
    probes: &[Probe],
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    geo_key.hash(&mut h);
    (solver as u8).hash(&mut h);
    prefs.sim_defaults.cell_size_mm.to_bits().hash(&mut h);
    prefs.sim_defaults.max_ir_iterations.hash(&mut h);
    prefs.sim_defaults.ir_convergence_tol.to_bits().hash(&mut h);
    prefs.sim_defaults.sor_omega.to_bits().hash(&mut h);
    prefs.sim_defaults.thermal_duration_s.to_bits().hash(&mut h);
    prefs.sim_defaults.thermal_ambient_c.to_bits().hash(&mut h);
    prefs.sim_defaults.thermal_h_top.to_bits().hash(&mut h);
    prefs.sim_defaults.thermal_h_bottom.to_bits().hash(&mut h);
    prefs
        .sim_defaults
        .enable_electro_thermal_coupling
        .hash(&mut h);
    prefs.sim_defaults.coupling_interval_s.to_bits().hash(&mut h);
    prefs.sim_defaults.sample_interval_s.to_bits().hash(&mut h);
    prefs.sim_defaults.mna_start_from_dc_op.hash(&mut h);
    prefs.sim_defaults.mna_source_rise_us.to_bits().hash(&mut h);
    prefs.sim_defaults.mna_transient_window_ms.to_bits().hash(&mut h);
    prefs.sim_defaults.mna_max_steps.hash(&mut h);

    for vs in &project.boundary_conditions.voltage_sources {
        vs.enabled.hash(&mut h);
        vs.net_id.hash(&mut h);
        vs.pad_id.hash(&mut h);
        vs.voltage_v.to_bits().hash(&mut h);
        vs.series_resistance_ohm.to_bits().hash(&mut h);
        vs.waveform.label().hash(&mut h);
    }
    for ld in &project.boundary_conditions.current_loads {
        ld.enabled.hash(&mut h);
        ld.net_id.hash(&mut h);
        ld.pad_id.hash(&mut h);
        ld.return_pad_id.hash(&mut h);
        ld.is_source.hash(&mut h);
        ld.current_a.to_bits().hash(&mut h);
        ld.waveform.label().hash(&mut h);
    }
    for fp in &project.footprints {
        fp.id.hash(&mut h);
        fp.dnp.hash(&mut h);
        fp.power_dissipation_w.to_bits().hash(&mut h);
        fp.value.hash(&mut h);
        fp.symbol_lib_id.hash(&mut h);
        for (pk, pv) in &fp.properties {
            pk.hash(&mut h);
            pv.hash(&mut h);
        }
    }
    for p in probes {
        p.id.hash(&mut h);
        p.enabled.hash(&mut h);
        p.position_mm[0].to_bits().hash(&mut h);
        p.position_mm[1].to_bits().hash(&mut h);
        p.position_mm[2].to_bits().hash(&mut h);
        p.radius_mm.to_bits().hash(&mut h);
        p.scope.label().hash(&mut h);
        p.aggregation.label().hash(&mut h);
    }
    h.finish()
}

fn format_current_a(amps: f32) -> String {
    let a = amps.abs();
    if a >= 10.0 {
        format!("{a:.1} A")
    } else if a >= 1.0 {
        format!("{a:.2} A")
    } else if a >= 0.01 {
        format!("{:.0} mA", a * 1000.0)
    } else {
        format!("{:.1} mA", a * 1000.0)
    }
}

impl eframe::App for RaptorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last_frame_time).as_secs_f32().max(1e-4);
        self.last_frame_time = now;
        self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt).clamp(1.0, 240.0) * 0.1;

        if !self.did_initial_load {
            self.did_initial_load = true;
            self.load_demo_board(ui.ctx());
        }

        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.probe_place_mode {
                self.probe_place_mode = false;
            } else if self.jobs.is_busy() {
                self.jobs.cancel_active();
            } else {
                self.selected = None;
            }
        }

        self.process_events(ui.ctx());
        self.process_live_sync_and_watch(ui.ctx());

        let ctx = ui.ctx().clone();
        egui::Panel::top("raptor_top_bar").show(ui, |ui| top_bar::draw_top_bar(self, ui));
        egui::Panel::bottom("raptor_status_bar").show(ui, |ui| status_bar::draw_status_bar(self, ui));
        egui::Panel::left("raptor_left_hierarchy")
            .resizable(true)
            .default_size(255.0)
            .show(ui, |ui| left_hierarchy::draw_left_hierarchy(self, ui));
        egui::Panel::right("raptor_right_panel")
            .resizable(true)
            .default_size(340.0)
            .show(ui, |ui| right_inspector::draw_right_inspector(self, ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.draw_viewport(ui));

        preferences_modal::draw_preferences_modal(self, &ctx);
    }
}

pub fn locate_demo_board_paths() -> Option<(PathBuf, Option<PathBuf>)> {
    let candidates = [
        PathBuf::from("samples/buck_regulator_demo.kicad_pcb"),
        PathBuf::from("../../samples/buck_regulator_demo.kicad_pcb"),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("../../samples/buck_regulator_demo.kicad_pcb")))
            .unwrap_or_default(),
    ];
    for pcb in candidates {
        if pcb.is_file() {
            let sch = pcb.with_extension("kicad_sch");
            return Some((pcb, sch.is_file().then_some(sch)));
        }
    }
    None
}
