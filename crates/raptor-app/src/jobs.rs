use crossbeam_channel::{Receiver, Sender, unbounded};
use kicad_io::{
    discover_and_load_schematics_for_pcb, merge_schematic_into_pcb, parse_kicad_sch_file,
    parse_kicad_pcb_file,
};
use pcb_core::{
    AppPreferences, CancellationToken, ElementMetrics, JobProgress, MaterialLibrary, PcbProject,
    Probe, UiColorSchema,
};
use pcb_mesh3d::{AssembledScene, AssemblyOptions, assemble_scene};
use sim_engine::{
    ComputeContext, MnaConfig, SimFrameSnapshot, SimGrid, SolverId, ThermalConfig, VramBudget,
    solve_coupled_thermal, solve_coupled_thermal_with_mna, solve_transient_mna,
};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

#[derive(Debug)]
pub enum JobEvent {
    Progress(JobProgress),
    ProjectLoaded {
        project: Box<PcbProject>,
        scene: Arc<AssembledScene>,
        grid_hint: String,
    },
    SceneRebuilt {
        scene: Arc<AssembledScene>,
    },
    SimGridReady {
        grid: Arc<SimGrid>,
    },
    SimFrame(Box<SimFrameSnapshot>),
    CircuitTimeSeriesReady(Arc<pcb_core::CircuitTimeSeries>),
    SimFinished {
        summary: String,
    },
    Cancelled {
        label: String,
    },
    Failed {
        label: String,
        error: String,
    },
}

/// Manages one active cancellable background job at a time with lock-free channel streaming.
pub struct JobManager {
    tx: Sender<JobEvent>,
    rx: Receiver<JobEvent>,
    active_cancel: Option<CancellationToken>,
    pub active_label: Option<String>,
    pub progress: Option<JobProgress>,
    started_at: Option<std::time::Instant>,
}

impl JobManager {
    pub fn new() -> Self {
        let (tx, rx) = unbounded();
        Self {
            tx,
            rx,
            active_cancel: None,
            active_label: None,
            progress: None,
            started_at: None,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active_cancel.is_some()
    }

    pub fn cancel_active(&mut self) {
        if let Some(tok) = &self.active_cancel {
            tok.cancel();
        }
    }

    pub fn clear_active(&mut self) {
        self.active_cancel = None;
        self.active_label = None;
        self.progress = None;
        self.started_at = None;
    }

    pub fn poll_events(&mut self) -> Vec<JobEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            match &ev {
                JobEvent::Progress(p) => {
                    let mut prog = p.clone();
                    if prog.eta_seconds.is_none()
                        && prog.fraction >= 0.12
                        && prog.fraction < 0.999
                        && let Some(t0) = self.started_at
                    {
                        let elapsed = t0.elapsed().as_secs_f32();
                        if elapsed >= 0.3 {
                            prog.eta_seconds =
                                Some((elapsed * (1.0 - prog.fraction) / prog.fraction).max(0.0));
                        }
                    }
                    self.progress = Some(prog);
                }
                JobEvent::SimFrame(snap) => {
                    self.progress = Some(snap.progress.clone());
                }
                JobEvent::ProjectLoaded { .. }
                | JobEvent::SceneRebuilt { .. }
                | JobEvent::SimFinished { .. }
                | JobEvent::Cancelled { .. }
                | JobEvent::Failed { .. } => {
                    self.clear_active();
                }
                _ => {}
            }
            out.push(ev);
        }
        out
    }

    fn begin(&mut self, label: impl Into<String>) -> CancellationToken {
        self.cancel_active();
        let lbl = label.into();
        let token = CancellationToken::new();
        self.active_label = Some(lbl.clone());
        self.progress = Some(JobProgress::new(lbl, 0.02, "Starting…"));
        self.active_cancel = Some(token.clone());
        self.started_at = Some(std::time::Instant::now());
        token
    }

    pub fn spawn_load_project(
        &mut self,
        pcb_path: PathBuf,
        sch_path: Option<PathBuf>,
        colors: UiColorSchema,
        opts: AssemblyOptions,
        ctx: egui::Context,
    ) {
        let label = "Loading KiCad Board";
        let cancel = self.begin(label);
        let tx = self.tx.clone();
        thread::spawn(move || {
            let _ = tx.send(JobEvent::Progress(JobProgress::new(
                label,
                0.2,
                format!("Parsing {}", pcb_path.display()),
            )));
            ctx.request_repaint();

            let mut project = match parse_kicad_pcb_file(&pcb_path, &cancel) {
                Ok(p) => p,
                Err(kicad_io::KicadIoError::Cancelled) => {
                    let _ = tx.send(JobEvent::Cancelled {
                        label: label.into(),
                    });
                    ctx.request_repaint();
                    return;
                }
                Err(e) => {
                    let _ = tx.send(JobEvent::Failed {
                        label: label.into(),
                        error: e.to_string(),
                    });
                    ctx.request_repaint();
                    return;
                }
            };

            if let Some(sp) = sch_path
                && sp.is_file()
            {
                let _ = tx.send(JobEvent::Progress(JobProgress::new(
                    label,
                    0.45,
                    format!("Merging schematic {}", sp.display()),
                )));
                ctx.request_repaint();
                if let Ok(sch) = parse_kicad_sch_file(&sp, &cancel) {
                    let n = merge_schematic_into_pcb(&sch, &mut project);
                    project.source_sch_path = Some(sp);
                    project.warnings.push(format!("Merged {n} schematic symbols into PCB."));
                }
            } else if let Ok(Some((sch_doc, files))) =
                discover_and_load_schematics_for_pcb(&pcb_path, &cancel)
            {
                let _ = tx.send(JobEvent::Progress(JobProgress::new(
                    label,
                    0.45,
                    format!("Auto-loaded {} schematic sheet(s)…", files.len()),
                )));
                ctx.request_repaint();
                let n = merge_schematic_into_pcb(&sch_doc, &mut project);
                if let Some(first) = files.first() {
                    project.source_sch_path = Some(first.clone());
                }
                project.warnings.push(format!(
                    "Auto-loaded {} schematic sheet(s) ({n} symbols merged).",
                    files.len()
                ));
            }

            let _ = tx.send(JobEvent::Progress(JobProgress::new(
                label,
                0.7,
                format!("Assembling {} 3D components…", project.footprints.len()),
            )));
            ctx.request_repaint();

            let scene = match assemble_scene(&project, &colors, &opts, &cancel) {
                Ok(s) => {
                    s.sync_footprint_sources(&mut project);
                    Arc::new(s)
                }
                Err(_) => {
                    let _ = tx.send(JobEvent::Cancelled {
                        label: label.into(),
                    });
                    ctx.request_repaint();
                    return;
                }
            };

            let grid_hint = format!(
                "{} layers, {} nets, {} components, {} traces, {} vias",
                project.copper_layer_count(),
                project.nets.len(),
                project.footprints.len(),
                project.segments.len(),
                project.vias.len()
            );
            let _ = tx.send(JobEvent::ProjectLoaded {
                project: Box::new(project),
                scene,
                grid_hint,
            });
            ctx.request_repaint();
        });
    }

    pub fn spawn_rebuild_scene(
        &mut self,
        project: PcbProject,
        colors: UiColorSchema,
        opts: AssemblyOptions,
        ctx: egui::Context,
    ) {
        let label = "Rebuilding 3D Assembly";
        let cancel = self.begin(label);
        let tx = self.tx.clone();
        thread::spawn(move || {
            match assemble_scene(&project, &colors, &opts, &cancel) {
                Ok(scene) => {
                    let _ = tx.send(JobEvent::SceneRebuilt {
                        scene: Arc::new(scene),
                    });
                }
                Err(_) => {
                    let _ = tx.send(JobEvent::Cancelled {
                        label: label.into(),
                    });
                }
            }
            ctx.request_repaint();
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_simulation(
        &mut self,
        project: PcbProject,
        solver: SolverId,
        compute: Arc<ComputeContext>,
        prefs: AppPreferences,
        probes: Vec<Probe>,
        cached_grid: Option<Arc<SimGrid>>,
        ctx: egui::Context,
    ) {
        let label = solver.meta().name.to_string();
        let cancel = self.begin(label.clone());
        let tx = self.tx.clone();

        thread::spawn(move || {
            let mna_cfg = MnaConfig {
                start_from_dc_op: prefs.sim_defaults.mna_start_from_dc_op,
                source_rise_s: (prefs.sim_defaults.mna_source_rise_us.max(0.0) as f64) * 1e-6,
                transient_window_s: (prefs.sim_defaults.mna_transient_window_ms > 1e-4)
                    .then_some(prefs.sim_defaults.mna_transient_window_ms as f64 * 1e-3),
                total_duration_s: prefs.sim_defaults.thermal_duration_s.max(0.05) as f64,
                max_steps: prefs.sim_defaults.mna_max_steps.clamp(100, 5000) as usize,
                ..Default::default()
            };

            // Fast standalone Transient RLC Circuit (MNA) mode — skips 3D copper/thermal rasterization.
            if solver == SolverId::TransientCircuitMna {
                let _ = tx.send(JobEvent::Progress(JobProgress::new(
                    &label,
                    0.25,
                    "Solving transient MNA RLC circuit…",
                )));
                ctx.request_repaint();
                match solve_transient_mna(&project, &mna_cfg, &cancel) {
                    Ok(mna) => {
                        let mut metrics = std::collections::HashMap::new();
                        for (&fid, &p_w) in &mna.component_power_w {
                            let eid = pcb_core::ElementId::Footprint(fid);
                            let entry = metrics.entry(eid).or_insert_with(ElementMetrics::default);
                            entry.power_loss_mw = Some(p_w * 1000.0);
                            if let Some(ew) = mna.circuit_ts.elements.get(&eid) {
                                if let Some(&(_, v)) = ew.voltage_v.last() {
                                    entry.voltage_v = Some(v as f32);
                                }
                                if let Some(&(_, i)) = ew.current_a.last() {
                                    entry.current_a = Some(i as f32);
                                }
                                let pk = ew
                                    .current_a
                                    .iter()
                                    .map(|&(_, i)| i.abs() as f32)
                                    .fold(0.0f32, f32::max);
                                if pk > 0.0 {
                                    entry.peak_current_a = Some(pk);
                                }
                            }
                        }
                        for (&eid, &pk) in &mna.branch_peak_current_a {
                            let entry = metrics.entry(eid).or_insert_with(ElementMetrics::default);
                            entry.peak_current_a = Some(pk);
                            if let Some(&si) = mna.branch_settled_current_a.get(&eid) {
                                entry.current_a = Some(si);
                            }
                            if let Some(&sv) = mna.branch_settled_voltage_v.get(&eid) {
                                entry.voltage_v = Some(sv);
                            }
                            if let Some(&pw) = mna.branch_rms_power_w.get(&eid) {
                                entry.power_loss_mw = Some(pw * 1000.0);
                            }
                        }
                        let mut probe_samples = Vec::new();
                        for pr in &probes {
                            if !pr.enabled {
                                continue;
                            }
                            // Match probe to nearest pad net voltage for quick plotting.
                            if let Some(nearest) = project.pads.iter().min_by(|a, b| {
                                let da = (a.pos_mm[0] - pr.position_mm[0]).hypot(a.pos_mm[1] - pr.position_mm[1]);
                                let db = (b.pos_mm[0] - pr.position_mm[0]).hypot(b.pos_mm[1] - pr.position_mm[1]);
                                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                            }) && let Some(&v) = mna.net_voltages_v.get(&nearest.net_id)
                            {
                                probe_samples.push((pr.id, pcb_core::FieldQuantity::VoltageV, v as f64));
                            }
                        }
                        let snap = SimFrameSnapshot {
                            sim_time_s: mna.circuit_ts.electrical_transient_end_s,
                            temperature_c: Arc::new(Vec::new()),
                            voltage_v: Arc::new(Vec::new()),
                            voltage_drop_mv: Arc::new(Vec::new()),
                            current_a: Arc::new(Vec::new()),
                            current_density_a_mm2: Arc::new(Vec::new()),
                            power_density_mw_mm3: Arc::new(Vec::new()),
                            temp_min_c: prefs.sim_defaults.thermal_ambient_c,
                            temp_max_c: prefs.sim_defaults.thermal_ambient_c,
                            max_drop_mv: 0.0,
                            max_j_a_mm2: 0.0,
                            probe_samples,
                            element_metrics: metrics,
                            hotpaths: Vec::new(),
                            circuit_ts: Arc::new(mna.circuit_ts.clone()),
                            progress: JobProgress::new(&label, 1.0, "Complete"),
                            used_gpu: false,
                            heatmap_dirty: false,
                            done: true,
                        };
                        let summary = format!(
                            "MNA RLC done: {} | {} steps{}",
                            mna.circuit_ts.circuit_summary,
                            mna.steps_executed,
                            if mna.converged { "" } else { " (partial)" }
                        );
                        let _ = tx.send(JobEvent::SimFrame(Box::new(snap)));
                        let _ = tx.send(JobEvent::SimFinished { summary });
                    }
                    Err(sim_engine::SimError::Cancelled) => {
                        let _ = tx.send(JobEvent::Cancelled { label });
                    }
                    Err(e) => {
                        let _ = tx.send(JobEvent::Failed {
                            label,
                            error: e.to_string(),
                        });
                    }
                }
                ctx.request_repaint();
                return;
            }

            let budget = VramBudget::from_capabilities(&compute.capabilities, prefs.vram_budget_pct);
            let grid = if let Some(prev) = cached_grid {
                let _ = tx.send(JobEvent::Progress(JobProgress::new(
                    &label,
                    0.04,
                    "Reusing cached PCB grid (remapping boundaries)…",
                )));
                ctx.request_repaint();
                let mut reused = (*prev).clone();
                reused.remap_boundaries(&project);
                Arc::new(reused)
            } else {
                let raster_detail = if compute.is_gpu() {
                    "Rasterizing multi-layer PCB grid (GPU)…"
                } else {
                    "Rasterizing multi-layer PCB grid (CPU)…"
                };
                let _ = tx.send(JobEvent::Progress(JobProgress::new(
                    &label,
                    0.02,
                    raster_detail,
                )));
                ctx.request_repaint();

                match SimGrid::build_with_context(
                    Some(&compute),
                    &project,
                    &MaterialLibrary::default_engineering(),
                    prefs.sim_defaults.cell_size_mm,
                    budget,
                    &cancel,
                ) {
                    Ok(g) => Arc::new(g),
                    Err(sim_engine::SimError::Cancelled) => {
                        let _ = tx.send(JobEvent::Cancelled { label });
                        ctx.request_repaint();
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(JobEvent::Failed {
                            label,
                            error: e.to_string(),
                        });
                        ctx.request_repaint();
                        return;
                    }
                }
            };
            let _ = tx.send(JobEvent::SimGridReady { grid: grid.clone() });
            let _ = tx.send(JobEvent::Progress(JobProgress::new(
                &label,
                0.06,
                if solver == SolverId::TransientThermal {
                    "Initializing GPU thermal solver…"
                } else {
                    "Solving initial DC IR-drop…"
                },
            )));
            ctx.request_repaint();

            let mut env = project.boundary_conditions.thermal_env.clone();
            env.ambient_c = prefs.sim_defaults.thermal_ambient_c;
            env.h_top_w_m2k = prefs.sim_defaults.thermal_h_top;
            env.h_bottom_w_m2k = prefs.sim_defaults.thermal_h_bottom;
            env.duration_s = if solver == SolverId::DcIrDrop {
                2.0
            } else {
                prefs.sim_defaults.thermal_duration_s
            };
            env.enable_electro_thermal_coupling =
                prefs.sim_defaults.enable_electro_thermal_coupling;
            env.coupling_interval_s = prefs.sim_defaults.coupling_interval_s;

            let cfg = ThermalConfig {
                env,
                sample_interval_s: if solver == SolverId::DcIrDrop {
                    0.5
                } else {
                    prefs.sim_defaults.sample_interval_s
                },
                ir_config: sim_engine::IrDropConfig {
                    max_iterations: prefs.sim_defaults.max_ir_iterations,
                    convergence_tol: prefs.sim_defaults.ir_convergence_tol,
                    omega: prefs.sim_defaults.sor_omega,
                    load_factor: 1.0,
                    hotpath_count: 10,
                },
                thermal_only: solver == SolverId::TransientThermal,
                load_waveform: pcb_core::LoadWaveform::Constant,
                gpu_substep_batch: 128,
            };

            let (snap_tx, snap_rx) = unbounded::<SimFrameSnapshot>();
            let fwd_tx = tx.clone();
            let fwd_ctx = ctx.clone();
            let forwarder = thread::spawn(move || {
                while let Ok(snap) = snap_rx.recv() {
                    let _ = fwd_tx.send(JobEvent::SimFrame(Box::new(snap)));
                    fwd_ctx.request_repaint();
                }
            });

            let result = if solver == SolverId::ElectroThermalCoupled {
                solve_coupled_thermal_with_mna(
                    &compute,
                    &project,
                    &grid,
                    &cfg,
                    &mna_cfg,
                    &probes,
                    Some(&snap_tx),
                    &cancel,
                )
            } else {
                solve_coupled_thermal(&compute, &grid, &cfg, &probes, Some(&snap_tx), &cancel)
            };
            drop(snap_tx);
            let _ = forwarder.join();

            match result {
                Ok(res) => {
                    if let Some(mna) = res.mna.as_ref() {
                        let _ = tx.send(JobEvent::CircuitTimeSeriesReady(Arc::new(
                            mna.circuit_ts.clone(),
                        )));
                    }
                    let mna_note = res
                        .mna
                        .as_ref()
                        .map(|m| format!(" | MNA: {} steps", m.steps_executed))
                        .unwrap_or_default();
                    let summary = format!(
                        "Completed ({}{mna_note}): T = {:.1}–{:.1} °C | {} steps | dt = {:.4} s",
                        if res.used_gpu { "GPU" } else { "CPU" },
                        res.min_temp_c,
                        res.max_temp_c,
                        res.steps_executed,
                        res.dt_s
                    );
                    let _ = tx.send(JobEvent::SimFinished { summary });
                }
                Err(sim_engine::SimError::Cancelled) => {
                    let _ = tx.send(JobEvent::Cancelled { label });
                }
                Err(e) => {
                    let _ = tx.send(JobEvent::Failed {
                        label,
                        error: e.to_string(),
                    });
                }
            }
            ctx.request_repaint();
        });
    }
}
