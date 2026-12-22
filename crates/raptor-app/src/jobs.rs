use crossbeam_channel::{Receiver, Sender, unbounded};
use kicad_io::{merge_schematic_into_pcb, parse_kicad_pcb_file, parse_kicad_sch_file};
use pcb_core::{
    AppPreferences, CancellationToken, JobProgress, MaterialLibrary, PcbProject, Probe,
    UiColorSchema,
};
use pcb_mesh3d::{AssembledScene, AssemblyOptions, assemble_scene};
use sim_engine::{
    ComputeContext, SimFrameSnapshot, SimGrid, SolverId, ThermalConfig, VramBudget,
    solve_coupled_thermal,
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

            let result = solve_coupled_thermal(&compute, &grid, &cfg, &probes, Some(&snap_tx), &cancel);
            drop(snap_tx);
            let _ = forwarder.join();

            match result {
                Ok(res) => {
                    let summary = format!(
                        "Completed ({}): T = {:.1}–{:.1} °C | {} steps | dt = {:.4} s",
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
