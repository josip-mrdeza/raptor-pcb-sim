use crate::camera::{CameraPreset, OrbitCamera};
use crate::jobs::{JobEvent, JobManager};
use crate::panels::{
    left_hierarchy, preferences_modal, right_inspector, status_bar, top_bar,
};
use crate::theme::{apply_theme, hex_to_color32};
use crate::viewport_3d::{HeatmapOverlay, PcbViewportCallback, SourceMarker, ViewportGpuState};
use egui::{Align2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke, pos2, vec2};
use pcb_core::{
    AppPreferences, ElementId, ElementMetrics, FieldQuantity, PcbProject, Probe, ProbeAggregation,
    ProbeScope, TimeSeriesBuffer, load_preferences, resolve_presets_path, sample_colormap,
    save_preferences_atomic,
};
use pcb_mesh3d::{AssembledScene, AssemblyOptions};
use sim_engine::{ComputeContext, HotpathReport, SimFrameSnapshot, SimGrid, SolverId};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    TimeGraphs,
    Inspector,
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
    pub last_snapshot: Option<SimFrameSnapshot>,
    pub heatmap: Option<Arc<HeatmapOverlay>>,
    pub heatmap_range: Option<(f32, f32)>,
    pub heatmap_layer_idx: usize,
    pub active_field: FieldQuantity,

    pub camera: OrbitCamera,
    pub hidden_layers: HashSet<String>,
    pub hidden_zones: HashSet<u32>,
    pub show_source_markers: bool,
    pub selected: Option<ElementId>,
    pub hovered_world_mm: Option<[f32; 3]>,
    pub probe_place_mode: bool,
    pub probes: Vec<Probe>,
    pub next_probe_id: u32,
    pub time_series: TimeSeriesBuffer,
    pub element_metrics: HashMap<ElementId, ElementMetrics>,
    pub hotpaths: Vec<HotpathReport>,

    pub right_tab: RightTab,
    pub hierarchy_filter: String,
    pub status_msg: String,
    pub fps_smooth: f32,
    last_frame_time: std::time::Instant,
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
            last_snapshot: None,
            heatmap: None,
            heatmap_range: None,
            heatmap_layer_idx: 0,
            active_field: FieldQuantity::TemperatureC,
            camera: OrbitCamera::default(),
            hidden_layers: HashSet::new(),
            hidden_zones: HashSet::new(),
            show_source_markers: true,
            selected: None,
            hovered_world_mm: None,
            probe_place_mode: false,
            probes: Vec::new(),
            next_probe_id: 1,
            time_series: TimeSeriesBuffer::new(),
            element_metrics: HashMap::new(),
            hotpaths: Vec::new(),
            right_tab: RightTab::TimeGraphs,
            hierarchy_filter: String::new(),
            status_msg,
            fps_smooth: 60.0,
            last_frame_time: std::time::Instant::now(),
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

    pub fn dialog_open_pcb(&mut self, ctx: &egui::Context) {
        if let Some(pcb_path) = rfd::FileDialog::new()
            .add_filter("KiCad PCB", &["kicad_pcb"])
            .pick_file()
        {
            let companion = pcb_path.with_extension("kicad_sch");
            let sch = if companion.is_file() {
                Some(companion)
            } else {
                None
            };
            self.load_pcb_paths(pcb_path, sch, ctx);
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
        self.time_series.clear();
        self.hotpaths.clear();
        self.status_msg = format!("Running {}…", self.active_solver.meta().name);
        self.jobs.spawn_simulation(
            proj,
            self.active_solver,
            self.compute.clone(),
            self.prefs.clone(),
            self.probes.clone(),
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
        let (Some(grid), Some(snap)) = (&self.sim_grid, &self.last_snapshot) else {
            self.heatmap = None;
            self.heatmap_range = None;
            return;
        };

        let layer = self
            .heatmap_layer_idx
            .min(grid.num_layers.saturating_sub(1));
        let plane = grid.nx * grid.ny;
        let offset = layer * plane;

        let values: &[f32] = match self.active_field {
            FieldQuantity::TemperatureC => &snap.temperature_c,
            FieldQuantity::VoltageV => &snap.voltage_v,
            FieldQuantity::VoltageDropMv => &snap.voltage_drop_mv,
            FieldQuantity::CurrentDensityAMm2 => &snap.current_density_a_mm2,
            FieldQuantity::PowerDensityMwMm3 => &snap.power_density_mw_mm3,
        };
        let slice = &values[offset..offset + plane];
        let copper_only = self.active_field != FieldQuantity::TemperatureC;

        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if copper_only && grid.copper_mask[offset + i] == 0 {
                continue;
            }
            if v.is_finite() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
        if !mn.is_finite() || mx <= mn {
            mn = 0.0;
            mx = 1.0;
        }
        let inv_span = 1.0 / (mx - mn).max(1e-6);

        let mut rgba = vec![0u8; plane * 4];
        for y in 0..grid.ny {
            for x in 0..grid.nx {
                let i = y * grid.nx + x;
                let dst = i * 4;
                if copper_only && grid.copper_mask[offset + i] == 0 {
                    rgba[dst + 3] = 0;
                    continue;
                }
                let t = ((slice[i] - mn) * inv_span).clamp(0.0, 1.0);
                let col = sample_colormap(self.prefs.visual_settings.colormap, t);
                rgba[dst..dst + 4].copy_from_slice(&col);
            }
        }

        // 1-pass RGB dilation into adjacent transparent pixels prevents dark fringes on linear filtering.
        if copper_only {
            let src = rgba.clone();
            for y in 0..grid.ny {
                for x in 0..grid.nx {
                    let i = y * grid.nx + x;
                    let dst = i * 4;
                    if src[dst + 3] > 0 {
                        continue;
                    }
                    let mut sum = [0u32; 3];
                    let mut cnt = 0u32;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx_i = x as isize + dx;
                            let ny_i = y as isize + dy;
                            if nx_i >= 0
                                && ny_i >= 0
                                && nx_i < grid.nx as isize
                                && ny_i < grid.ny as isize
                            {
                                let ni = (ny_i as usize * grid.nx + nx_i as usize) * 4;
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
                        rgba[dst] = r as u8;
                        rgba[dst + 1] = (sum[1] / cnt) as u8;
                        rgba[dst + 2] = (sum[2] / cnt) as u8;
                    }
                }
            }
        }

        let min_xy = grid.origin_mm;
        let max_xy = [
            grid.origin_mm[0] + grid.nx as f32 * grid.cell_size_mm,
            grid.origin_mm[1] + grid.ny as f32 * grid.cell_size_mm,
        ];
        let board_t = self.scene.board_thickness_mm.max(0.4);
        let z_mm = if layer == 0 {
            board_t + 0.056
        } else if grid.num_layers > 1 && layer + 1 == grid.num_layers {
            -0.056
        } else {
            grid.layer_z_mm[layer] + 0.024
        };
        self.heatmap = Some(Arc::new(HeatmapOverlay {
            width: grid.nx as u32,
            height: grid.ny as u32,
            rgba,
            min_xy,
            max_xy,
            z_mm,
            alpha: 0.88,
        }));
        self.heatmap_range = Some((mn, mx));
    }

    fn process_events(&mut self) {
        let events = self.jobs.poll_events();
        let mut need_heatmap_refresh = false;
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
                    self.status_msg = format!("Loaded '{}' ({grid_hint})", project.name);
                    self.project = Some(*project);
                    self.scene = scene;
                    self.scene_version += 1;
                    self.sim_grid = None;
                    self.last_snapshot = None;
                    self.heatmap = None;
                    self.heatmap_range = None;
                    self.hotpaths.clear();
                    self.hidden_zones.clear();
                    self.element_metrics.clear();
                    self.time_series.clear();
                    self.seed_default_probes();
                    self.apply_camera_preset(CameraPreset::Iso);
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
                    self.sim_grid = Some(grid);
                }
                JobEvent::SimFrame(snap) => {
                    for (pid, qty, val) in &snap.probe_samples {
                        self.time_series.push(*pid, *qty, snap.sim_time_s, *val);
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
                        need_heatmap_refresh = true;
                    }
                    self.last_snapshot = Some(*snap);
                }
                JobEvent::SimFinished { summary } => {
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
                probes: self.probes.clone(),
                source_markers,
                heatmap: self.heatmap.clone(),
            },
        );
        ui.painter().add(cb);

        // Compact floating colorbar legend when a simulation heatmap is active
        if let Some((mn, mx)) = self.heatmap_range {
            let bar_w = 18.0;
            let bar_h = 150.0;
            let pad = 14.0;
            let box_rect = Rect::from_min_size(
                pos2(rect.right() - bar_w - 86.0 - pad, rect.bottom() - bar_h - 38.0 - pad),
                vec2(bar_w + 86.0, bar_h + 38.0),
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
            ui.painter().text(
                pos2(grad_x + bar_w + 6.0, grad_top),
                Align2::LEFT_TOP,
                format!("{mx:.2}"),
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
        }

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
                pos2(rect.center().x, rect.top() + 24.0),
                Align2::CENTER_TOP,
                RichText::new("Click on the PCB to place a probe (Esc to cancel)").text().to_string(),
                FontId::proportional(13.0),
                hex_to_color32(self.prefs.ui_colors.accent_primary),
            );
        }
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

        self.process_events();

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
