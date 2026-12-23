use crate::SimError;
use crate::backend::ComputeContext;
use crate::grid::SimGrid;
use crate::ir_drop::{HotpathReport, IrDropConfig, IrDropResult, IrSolverSession, buf_layout};
use crate::probe_eval::{ProbeGatherPlan, evaluate_probes};
use bytemuck::{Pod, Zeroable};
use crossbeam_channel::Sender;
use pcb_core::{
    CancellationToken, CircuitTimeSeries, ElementId, ElementMetrics, ElementWaveform,
    FieldQuantity, JobProgress, LoadWaveform, PcbProject, Probe, ThermalEnvironment,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

const SIGMA_SB: f64 = 5.670_374_419e-8;
const IMPLICIT_SWEEPS: u32 = 12;
const OMEGA_TH: f32 = 1.20;
/// Minimum wall-clock interval between full-grid 3D heatmap readbacks during live UI streaming.
/// Graph probe samples & min/max telemetry still stream at full `sample_interval_s` cadence via
/// tiny (<= 32 KB) GPU reductions.
const FULL_HEATMAP_INTERVAL: Duration = Duration::from_millis(500);
/// Skip redundant coupled IR re-solves when peak temperature changed by less than this threshold
/// (copper conductivity σ(T) shifts by < 0.8% per 2 °C) and load factor is unchanged.
const COUPLE_TEMP_DELTA_C: f32 = 2.0;

#[derive(Debug, Clone)]
pub struct ThermalConfig {
    pub env: ThermalEnvironment,
    pub sample_interval_s: f32,
    pub ir_config: IrDropConfig,
    /// When `true`, skips IR drop & Joule heating and simulates component TDP only.
    pub thermal_only: bool,
    /// Optional load waveform scale applied during transient sweeps.
    pub load_waveform: LoadWaveform,
    /// Maximum number of implicit macro sub-steps per GPU command submit.
    pub gpu_substep_batch: u32,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            env: ThermalEnvironment::default(),
            sample_interval_s: 0.5,
            ir_config: IrDropConfig::default(),
            thermal_only: false,
            load_waveform: LoadWaveform::Constant,
            gpu_substep_batch: 16,
        }
    }
}

/// Streaming telemetry snapshot emitted from the solver to the UI thread.
/// Full-grid arrays are `Arc`-shared so unchanged fields cost zero RAM copies between ticks.
#[derive(Debug, Clone)]
pub struct SimFrameSnapshot {
    pub sim_time_s: f64,
    pub temperature_c: Arc<Vec<f32>>,
    pub voltage_v: Arc<Vec<f32>>,
    pub voltage_drop_mv: Arc<Vec<f32>>,
    pub current_a: Arc<Vec<f32>>,
    pub current_density_a_mm2: Arc<Vec<f32>>,
    pub power_density_mw_mm3: Arc<Vec<f32>>,
    pub temp_min_c: f32,
    pub temp_max_c: f32,
    pub max_drop_mv: f32,
    pub max_j_a_mm2: f32,
    pub probe_samples: Vec<(u32, FieldQuantity, f64)>,
    pub element_metrics: HashMap<ElementId, ElementMetrics>,
    pub hotpaths: Vec<HotpathReport>,
    pub circuit_ts: Arc<CircuitTimeSeries>,
    pub progress: JobProgress,
    pub used_gpu: bool,
    pub heatmap_dirty: bool,
    pub done: bool,
}

#[derive(Debug, Clone)]
pub struct ThermalResult {
    pub final_temp_c: Vec<f32>,
    pub max_temp_c: f32,
    pub min_temp_c: f32,
    pub last_ir: Option<IrDropResult>,
    pub mna: Option<crate::mna::MnaResult>,
    pub steps_executed: u64,
    pub dt_s: f32,
    pub used_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThermalParamsUniform {
    nx: u32,
    ny: u32,
    num_layers: u32,
    parity: u32,
    dt_s: f32,
    ambient_c: f32,
    h_top_area: f32,
    h_bottom_area: f32,
    rad_coeff: f32,
    omega_th: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ThermalReduceParamsUniform {
    cell_count: u32,
    probe_index_count: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuThermalViaEntry {
    neighbor: u32,
    g_therm: f32,
}

struct ThermalPrecompute {
    inv_cap: Vec<f32>,
    g_xy: Vec<f32>,
    g_z_down: Vec<f32>,
    via_offset: Vec<u32>,
    via_count: Vec<u32>,
    via_entries: Vec<GpuThermalViaEntry>,
    h_top_area: f32,
    h_bottom_area: f32,
    rad_coeff: f32,
    macro_dt_s: f32,
}

fn precompute_thermal(grid: &SimGrid, env: &ThermalEnvironment) -> ThermalPrecompute {
    let n = grid.cell_count();
    let nx = grid.nx;
    let ny = grid.ny;
    let plane = nx * ny;
    let dx = grid.cell_size_m as f64;
    let area = dx * dx;

    let mut inv_cap = vec![0.0f32; n];
    let mut g_xy = vec![0.0f32; n];
    let mut g_z_down = vec![0.0f32; n];

    // Parallelize cell thermal property precomputation across all layers & rows.
    inv_cap
        .par_chunks_mut(nx)
        .zip(g_xy.par_chunks_mut(nx))
        .zip(g_z_down.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(row_g, ((cap_row, gxy_row), gz_row))| {
            let l = row_g / ny;
            let y = row_g % ny;
            let base = l * plane + y * nx;
            let fr4_t = grid.layer_fr4_thickness_m[l] as f64;
            let g_z = if l + 1 < grid.num_layers {
                (grid.k_fr4_z as f64 * area / grid.dz_m[l] as f64) as f32
            } else {
                0.0
            };
            for x in 0..nx {
                let idx = base + x;
                let cu_t = if grid.copper_mask[idx] != 0 {
                    grid.cu_thickness_m[idx] as f64
                } else {
                    0.0
                };
                let c_th = area * (grid.rho_cp_fr4 as f64 * fr4_t + grid.rho_cp_cu as f64 * cu_t);
                cap_row[x] = (1.0 / c_th.max(1e-9)) as f32;
                let k_eff_t = grid.k_fr4_xy as f64 * fr4_t + grid.k_cu as f64 * cu_t;
                gxy_row[x] = k_eff_t as f32;
                gz_row[x] = g_z;
            }
        });

    let mut via_count = vec![0u32; n];
    for link in &grid.via_links {
        via_count[link.cell_a as usize] += 1;
        via_count[link.cell_b as usize] += 1;
    }
    let mut via_offset = Vec::with_capacity(n);
    let mut total_via = 0u32;
    for &c in &via_count {
        via_offset.push(total_via);
        total_via += c;
    }
    let mut via_entries = if total_via == 0 {
        vec![GpuThermalViaEntry {
            neighbor: 0,
            g_therm: 0.0,
        }]
    } else {
        vec![
            GpuThermalViaEntry {
                neighbor: 0,
                g_therm: 0.0,
            };
            total_via as usize
        ]
    };
    if total_via > 0 {
        let mut cursor = via_offset.clone();
        for link in &grid.via_links {
            let a = link.cell_a as usize;
            let b = link.cell_b as usize;
            let pa = cursor[a] as usize;
            cursor[a] += 1;
            via_entries[pa] = GpuThermalViaEntry {
                neighbor: link.cell_b,
                g_therm: link.g_therm_wk,
            };
            let pb = cursor[b] as usize;
            cursor[b] += 1;
            via_entries[pb] = GpuThermalViaEntry {
                neighbor: link.cell_a,
                g_therm: link.g_therm_wk,
            };
        }
    }

    let h_top_area = (env.effective_h_top() * area) as f32;
    let h_bottom_area = (env.effective_h_bottom() * area) as f32;
    let rad_coeff = (env.emissivity.clamp(0.0, 1.0) as f64 * SIGMA_SB * area) as f32;

    // Implicit Backward Euler is unconditionally stable — macro timestep only needs to resolve
    // the transient heating curve, completely independent of fine dx or stiff thermal vias!
    let macro_dt_s = if env.duration_s > 60.0 { 0.5 } else { 0.1 };

    ThermalPrecompute {
        inv_cap,
        g_xy,
        g_z_down,
        via_offset,
        via_count,
        via_entries,
        h_top_area,
        h_bottom_area,
        rad_coeff,
        macro_dt_s,
    }
}

/// Runs a transient thermal simulation using unconditionally stable Implicit Backward Euler
/// solved via race-free Red-Black Gauss-Seidel/SOR (optionally coupled 2-way with DC IR drop),
/// streaming telemetry snapshots to `stream_tx` and obeying `cancel` immediately between steps.
pub fn solve_coupled_thermal(
    ctx: &ComputeContext,
    grid: &SimGrid,
    config: &ThermalConfig,
    probes: &[Probe],
    stream_tx: Option<&Sender<SimFrameSnapshot>>,
    cancel: &CancellationToken,
) -> Result<ThermalResult, SimError> {
    cancel.check()?;
    let n = grid.cell_count();
    let pre = precompute_thermal(grid, &config.env);
    let duration_s = config.env.duration_s.max(pre.macro_dt_s) as f64;
    let sample_dt = config.sample_interval_s.max(0.05) as f64;
    let coupling_dt = config.env.coupling_interval_s.max(sample_dt as f32) as f64;

    let mut temp = vec![config.env.ambient_c; n];
    let mut last_ir: Option<IrDropResult> = None;

    // Persistent IR-drop solver session: runs BFS & compiles GPU pipeline ONCE and keeps
    // `voltage` warm in VRAM across all coupling steps.
    let mut ir_session = if !config.thermal_only {
        let mut ir_cfg = config.ir_config.clone();
        ir_cfg.load_factor = config.load_waveform.factor_at(0.0);
        let mut session = IrSolverSession::new(ctx, grid, &ir_cfg, Some(&temp))?;
        let ir = session.solve_step(grid, &ir_cfg, Some(&temp), false, cancel)?;
        last_ir = Some(ir);
        Some(session)
    } else {
        None
    };

    let mut power_w = build_total_power(grid, last_ir.as_ref());
    let used_gpu = ctx.gpu.is_some();

    let temp_probe_plan = ProbeGatherPlan::build(grid, probes, false);
    let mut cached_ir_probe_samples = evaluate_ir_probes(grid, last_ir.as_ref(), probes);
    let zero_field = Arc::new(vec![0.0f32; n]);

    let mut gpu_state = ctx.gpu.as_ref().map(|gpu| {
        GpuThermalState::new(
            gpu,
            grid,
            &pre,
            &config.env,
            &temp,
            &power_w,
            &temp_probe_plan,
        )
    });

    let mut t_cur = 0.0f64;
    let mut next_sample_t = 0.0f64;
    let mut next_couple_t = coupling_dt;
    let mut steps_executed = 0u64;
    let mut temp_prev = temp.clone();

    let mut last_temp_arc = Arc::new(temp.clone());
    let mut last_element_metrics = build_element_metrics(grid, &temp, last_ir.as_ref());
    let mut last_full_heatmap_at = Instant::now() - FULL_HEATMAP_INTERVAL;
    let mut temp_host_valid = true;
    let mut force_full_heatmap = true;
    let mut last_minmax = (config.env.ambient_c, config.env.ambient_c);
    let mut last_ir_peak_temp_c = config.env.ambient_c;
    let mut last_ir_load_factor = config.load_waveform.factor_at(0.0);

    let streaming = stream_tx.is_some();
    let transient_start = Instant::now();
    let mut smoothed_eta_s: Option<f64> = None;

    while t_cur <= duration_s + 1e-9 {
        cancel.check()?;
        let is_done = t_cur >= duration_s - 1e-9;

        if streaming && (t_cur >= next_sample_t - 1e-9 || is_done) {
            let need_full_heatmap =
                is_done || force_full_heatmap || last_full_heatmap_at.elapsed() >= FULL_HEATMAP_INTERVAL;

            let (temp_min_c, temp_max_c, temp_probe_samples) = if need_full_heatmap {
                if !temp_host_valid
                    && let Some(gs) = gpu_state.as_ref()
                {
                    gs.readback(&mut temp)?;
                    temp_host_valid = true;
                }
                let (mn, mx) = parallel_minmax(&temp);
                last_minmax = (mn, mx);
                last_temp_arc = Arc::new(temp.clone());
                last_element_metrics = build_element_metrics(grid, &temp, last_ir.as_ref());
                last_full_heatmap_at = Instant::now();
                force_full_heatmap = false;
                let ps = evaluate_probes(grid, &temp, probes, false);
                (mn, mx, ps)
            } else if let Some(gs) = gpu_state.as_ref() {
                // Lightweight GPU-side min/max + probe gather (<= 8-32 KB PCIe readback).
                let (mn, mx, gathered) = gs.readback_light_stats(&temp_probe_plan)?;
                last_minmax = (mn, mx);
                let ps = if temp_probe_plan.is_empty() {
                    Vec::new()
                } else {
                    temp_probe_plan.evaluate_from_gathered(&gathered)
                };
                (mn, mx, ps)
            } else {
                let (mn, mx) = parallel_minmax(&temp);
                last_minmax = (mn, mx);
                let ps = evaluate_probes(grid, &temp, probes, false);
                (mn, mx, ps)
            };

            let sim_frac = (t_cur / duration_s).clamp(0.0, 1.0);
            let overall_frac = if is_done {
                1.0f32
            } else {
                (0.10 + 0.90 * sim_frac).clamp(0.0, 1.0) as f32
            };
            let eta_s = if is_done {
                Some(0.0f32)
            } else {
                let elapsed = transient_start.elapsed().as_secs_f64();
                if sim_frac >= 0.01 && elapsed >= 0.25 {
                    let raw = (elapsed * (1.0 - sim_frac) / sim_frac).max(0.0);
                    let next = match smoothed_eta_s {
                        Some(prev) => 0.75 * prev + 0.25 * raw,
                        None => raw,
                    };
                    smoothed_eta_s = Some(next);
                    Some(next as f32)
                } else {
                    None
                }
            };

            let progress = JobProgress::new(
                if config.thermal_only {
                    "Transient Thermal (Implicit)"
                } else {
                    "Coupled Electro-Thermal"
                },
                overall_frac,
                format!("t = {t_cur:.2} / {duration_s:.1} s"),
            )
            .with_eta(eta_s);

            if let Some(tx) = stream_tx {
                let mut probe_samples =
                    Vec::with_capacity(temp_probe_samples.len() + cached_ir_probe_samples.len());
                for (pid, val) in temp_probe_samples {
                    probe_samples.push((pid, FieldQuantity::TemperatureC, val));
                }
                probe_samples.extend_from_slice(&cached_ir_probe_samples);

                let snap = SimFrameSnapshot {
                    sim_time_s: t_cur,
                    temperature_c: Arc::clone(&last_temp_arc),
                    voltage_v: last_ir
                        .as_ref()
                        .map(|r| Arc::clone(&r.voltage_v))
                        .unwrap_or_else(|| Arc::clone(&zero_field)),
                    voltage_drop_mv: last_ir
                        .as_ref()
                        .map(|r| Arc::clone(&r.voltage_drop_mv))
                        .unwrap_or_else(|| Arc::clone(&zero_field)),
                    current_a: last_ir
                        .as_ref()
                        .map(|r| Arc::clone(&r.current_a))
                        .unwrap_or_else(|| Arc::clone(&zero_field)),
                    current_density_a_mm2: last_ir
                        .as_ref()
                        .map(|r| Arc::clone(&r.current_density_a_mm2))
                        .unwrap_or_else(|| Arc::clone(&zero_field)),
                    power_density_mw_mm3: last_ir
                        .as_ref()
                        .map(|r| Arc::clone(&r.power_density_mw_mm3))
                        .unwrap_or_else(|| Arc::clone(&zero_field)),
                    temp_min_c,
                    temp_max_c,
                    max_drop_mv: last_ir.as_ref().map(|r| r.max_drop_mv).unwrap_or(0.0),
                    max_j_a_mm2: last_ir.as_ref().map(|r| r.max_j_a_mm2).unwrap_or(0.0),
                    probe_samples,
                    element_metrics: if need_full_heatmap {
                        last_element_metrics.clone()
                    } else {
                        HashMap::new()
                    },
                    hotpaths: if need_full_heatmap {
                        last_ir
                            .as_ref()
                            .map(|r| r.hotpaths.clone())
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    },
                    circuit_ts: Arc::new(CircuitTimeSeries::default()),
                    progress,
                    used_gpu,
                    heatmap_dirty: need_full_heatmap,
                    done: is_done,
                };
                let _ = tx.send(snap);
            }
            next_sample_t += sample_dt;
        }

        if is_done {
            break;
        }

        // Advance up to the next sample/coupling milestone using implicit Backward Euler sub-steps.
        // When not streaming (headless), skip intermediate sample milestones to keep the GPU
        // saturated across entire coupling intervals without PCIe stalls.
        let couple_target = if config.env.enable_electro_thermal_coupling && !config.thermal_only {
            next_couple_t
        } else {
            duration_s
        };
        let target_t = if streaming {
            next_sample_t.min(couple_target).min(duration_s)
        } else {
            couple_target.min(duration_s)
        };

        let dt = pre.macro_dt_s as f64;
        let substeps_needed = ((target_t - t_cur) / dt).ceil().max(1.0) as u64;
        let step_dt = ((target_t - t_cur) / substeps_needed as f64) as f32;

        let mut remaining = substeps_needed;
        while remaining > 0 {
            cancel.check()?;
            let batch = remaining.min(config.gpu_substep_batch.max(1) as u64) as u32;
            if let Some(gs) = gpu_state.as_mut() {
                gs.step_batch(step_dt, batch, IMPLICIT_SWEEPS)?;
                temp_host_valid = false;
            } else {
                for _ in 0..batch {
                    cancel.check()?;
                    temp_prev.copy_from_slice(&temp);
                    step_thermal_implicit_cpu(
                        grid,
                        &pre,
                        &config.env,
                        &power_w,
                        &temp_prev,
                        &mut temp,
                        step_dt,
                        IMPLICIT_SWEEPS,
                    );
                }
                temp_host_valid = true;
            }
            steps_executed += batch as u64;
            remaining -= batch as u64;
        }

        t_cur = target_t;

        // 2-way electro-thermal coupling: refresh σ(T) and Joule power periodically when
        // temperature has actually shifted enough to alter copper conductivity (or load changed).
        if !config.thermal_only
            && config.env.enable_electro_thermal_coupling
            && t_cur >= next_couple_t - 1e-9
            && t_cur < duration_s - 1e-9
        {
            let cur_load_factor = config.load_waveform.factor_at(t_cur as f32);
            let load_changed = (cur_load_factor - last_ir_load_factor).abs() > 1e-4;
            let peak_temp_now = if !temp_host_valid
                && let Some(gs) = gpu_state.as_ref()
            {
                let (mn, mx, _) = gs.readback_light_stats(&temp_probe_plan)?;
                last_minmax = (mn, mx);
                mx
            } else {
                parallel_minmax(&temp).1
            };

            if load_changed || (peak_temp_now - last_ir_peak_temp_c).abs() >= COUPLE_TEMP_DELTA_C {
                if !temp_host_valid
                    && let Some(gs) = gpu_state.as_ref()
                {
                    gs.readback(&mut temp)?;
                    temp_host_valid = true;
                }
                let mut ir_cfg = config.ir_config.clone();
                ir_cfg.load_factor = cur_load_factor;
                ir_cfg.max_iterations = ir_cfg.max_iterations.min(2048);
                if let Some(session) = ir_session.as_mut() {
                    let ir = session.solve_step(grid, &ir_cfg, Some(&temp), true, cancel)?;
                    power_w = build_total_power(grid, Some(&ir));
                    if let Some(gs) = gpu_state.as_ref() {
                        gs.update_power(&power_w);
                    }
                    cached_ir_probe_samples = evaluate_ir_probes(grid, Some(&ir), probes);
                    last_ir = Some(ir);
                    last_ir_peak_temp_c = peak_temp_now;
                    last_ir_load_factor = cur_load_factor;
                    force_full_heatmap = true;
                }
            }
            next_couple_t += coupling_dt;
        }
    }

    if !temp_host_valid
        && let Some(gs) = gpu_state.as_ref()
    {
        gs.readback(&mut temp)?;
    }

    let (min_t, max_t) = if temp_host_valid {
        parallel_minmax(&temp)
    } else {
        let mm = parallel_minmax(&temp);
        let _ = last_minmax;
        mm
    };

    if let Some(ir) = last_ir.as_mut() {
        ir.element_metrics = build_element_metrics(grid, &temp, Some(ir));
    }

    Ok(ThermalResult {
        final_temp_c: temp,
        max_temp_c: max_t,
        min_temp_c: min_t,
        last_ir,
        mna: None,
        steps_executed,
        dt_s: pre.macro_dt_s,
        used_gpu,
    })
}

/// Runs the pure-Rust `f64` transient MNA RLC solver first, feeds its RMS component power losses
/// into the grid where manual TDP was unset, runs the coupled 2.5D GPU IR-drop & 3D-layered
/// thermal solver, and merges per-element thermal/IR waveforms into `circuit_ts`.
#[allow(clippy::too_many_arguments)]
pub fn solve_coupled_thermal_with_mna(
    ctx: &ComputeContext,
    project: &PcbProject,
    grid: &SimGrid,
    config: &ThermalConfig,
    mna_cfg: &crate::mna::MnaConfig,
    probes: &[Probe],
    stream_tx: Option<&Sender<SimFrameSnapshot>>,
    cancel: &CancellationToken,
) -> Result<ThermalResult, SimError> {
    cancel.check()?;
    let mut mna_res = crate::mna::solve_transient_mna(project, mna_cfg, cancel)?;

    // Build an updated boundary copy:
    // 1. Augment unset manual TDP with MNA RMS losses (spread across all pad cells).
    // 2. Drive passively-fed nets (without explicit VoltageSource) from MNA pad voltages & currents.
    let mut grid_for_solve = grid.clone();

    if !mna_res.component_power_w.is_empty() {
        let mut comp_cells: HashMap<u32, Vec<u32>> = HashMap::new();
        for pad in &project.pads {
            let Some(&p_mna) = mna_res.component_power_w.get(&pad.footprint_id) else {
                continue;
            };
            if p_mna < 1e-5 {
                continue;
            }
            let manual_tdp = project
                .footprints
                .iter()
                .find(|f| f.id == pad.footprint_id)
                .map(|f| f.power_dissipation_w)
                .unwrap_or(0.0);
            if manual_tdp > 1e-4 {
                continue;
            }
            comp_cells
                .entry(pad.footprint_id)
                .or_default()
                .extend(grid_for_solve.find_pad_cells(pad));
        }
        for (fid, mut cells) in comp_cells {
            cells.sort_unstable();
            cells.dedup();
            if cells.is_empty() {
                continue;
            }
            let p_mna = mna_res.component_power_w.get(&fid).copied().unwrap_or(0.0);
            let p_per_cell = (p_mna / cells.len() as f32).min(5.0);
            for cell in cells {
                grid_for_solve.boundaries.component_power_w[cell as usize] += p_per_cell;
            }
        }
    }

    // Inject MNA-solved boundary anchors for passively-fed power/signal nets without explicit VoltageSource.
    let explicit_vs_nets: std::collections::HashSet<u32> = project
        .boundary_conditions
        .voltage_sources
        .iter()
        .filter(|vs| vs.enabled && vs.net_id != 0)
        .map(|vs| vs.net_id)
        .collect();
    let explicit_load_pads: std::collections::HashSet<u32> = project
        .boundary_conditions
        .current_loads
        .iter()
        .filter(|ld| ld.enabled)
        .flat_map(|ld| ld.pad_id.into_iter().chain(ld.return_pad_id))
        .collect();
    let ground_nets: std::collections::HashSet<u32> = project
        .nets
        .iter()
        .filter(|n| n.hint == pcb_core::NetClassHint::Ground)
        .map(|n| n.id)
        .collect();
    let mut dirichlet_set: std::collections::HashSet<u32> = grid_for_solve
        .boundaries
        .dirichlet_cells
        .iter()
        .map(|&(c, _)| c)
        .collect();

    // Compute peak |I| per passively-fed net so noisy high-Z signal nets (< 5 mA) are skipped.
    let mut net_max_pad_i: HashMap<u32, f32> = HashMap::new();
    for pad in &project.pads {
        if pad.net_id == 0
            || ground_nets.contains(&pad.net_id)
            || explicit_vs_nets.contains(&pad.net_id)
        {
            continue;
        }
        if let Some(&i_pad) = mna_res.pad_currents_a.get(&pad.id)
            && i_pad.is_finite()
        {
            net_max_pad_i
                .entry(pad.net_id)
                .and_modify(|cur| *cur = cur.max(i_pad.abs()))
                .or_insert(i_pad.abs());
        }
    }

    // Group routed pads per active passively-fed net (>= 5 mA) and pick highest-voltage pad as supply anchor.
    let mut net_anchor_pad: HashMap<u32, (&pcb_core::Pad, f32)> = HashMap::new();
    for pad in &project.pads {
        if pad.net_id == 0
            || ground_nets.contains(&pad.net_id)
            || explicit_vs_nets.contains(&pad.net_id)
            || explicit_load_pads.contains(&pad.id)
        {
            continue;
        }
        if net_max_pad_i.get(&pad.net_id).copied().unwrap_or(0.0) < 5e-3 {
            continue;
        }
        let Some(&v_pad) = mna_res.pad_voltages_v.get(&pad.id) else {
            continue;
        };
        if !v_pad.is_finite() || v_pad.abs() <= 1e-3 {
            continue;
        }
        let cells = grid_for_solve.find_pad_cells(pad);
        if !cells
            .iter()
            .any(|&c| grid_for_solve.copper_mask[c as usize] != 0)
        {
            continue;
        }
        net_anchor_pad
            .entry(pad.net_id)
            .and_modify(|cur| {
                if v_pad > cur.1 {
                    *cur = (pad, v_pad);
                }
            })
            .or_insert((pad, v_pad));
    }

    let mut synthetic_load_idx = project.boundary_conditions.current_loads.len();
    for (&nid, &(anchor_pad, v_pad)) in &net_anchor_pad {
        for cell in grid_for_solve.find_pad_cells(anchor_pad) {
            if grid_for_solve.copper_mask[cell as usize] != 0 && dirichlet_set.insert(cell) {
                grid_for_solve.boundaries.dirichlet_cells.push((cell, v_pad));
            }
        }
        // Inject settled component pad currents spread across full pad area (opposite sign:
        // MNA `i_into_comp` enters component from copper).
        for pad in &project.pads {
            if pad.net_id != nid || pad.id == anchor_pad.id || explicit_load_pads.contains(&pad.id)
            {
                continue;
            }
            let Some(&i_into_comp) = mna_res.pad_currents_a.get(&pad.id) else {
                continue;
            };
            if !i_into_comp.is_finite() || i_into_comp.abs() < 5e-3 {
                continue;
            }
            let target_cells: Vec<u32> = grid_for_solve
                .find_pad_cells(pad)
                .into_iter()
                .filter(|c| {
                    grid_for_solve.copper_mask[*c as usize] != 0 && !dirichlet_set.contains(c)
                })
                .collect();
            if target_cells.is_empty() {
                continue;
            }
            let per_cell = -i_into_comp / target_cells.len() as f32;
            for pcell in target_cells {
                grid_for_solve.boundaries.current_injections.push((
                    pcell,
                    per_cell,
                    nid,
                    synthetic_load_idx,
                ));
            }
            synthetic_load_idx += 1;
        }
    }

    // Intercept streamed frames so we can attach `circuit_ts` and merge MNA peak/branch metrics.
    let (mid_tx, mid_rx) = crossbeam_channel::unbounded::<SimFrameSnapshot>();
    let forwarder = stream_tx.map(|outer_tx| {
        let outer = outer_tx.clone();
        let circuit_arc = Arc::new(mna_res.circuit_ts.clone());
        let peak_map = mna_res.branch_peak_current_a.clone();
        let settled_i_map = mna_res.branch_settled_current_a.clone();
        let settled_v_map = mna_res.branch_settled_voltage_v.clone();
        let rms_p_map = mna_res.branch_rms_power_w.clone();
        std::thread::spawn(move || {
            let mut sent_circuit = false;
            while let Ok(mut snap) = mid_rx.recv() {
                if !sent_circuit || snap.done {
                    snap.circuit_ts = Arc::clone(&circuit_arc);
                    sent_circuit = true;
                }
                if snap.heatmap_dirty || !snap.element_metrics.is_empty() || snap.done {
                    for (&eid, &pk) in &peak_map {
                        let e = snap.element_metrics.entry(eid).or_default();
                        e.peak_current_a = Some(e.peak_current_a.unwrap_or(0.0).max(pk));
                        if e.current_a.is_none()
                            && let Some(&si) = settled_i_map.get(&eid)
                        {
                            e.current_a = Some(si);
                        }
                        if e.voltage_v.is_none()
                            && let Some(&sv) = settled_v_map.get(&eid)
                        {
                            e.voltage_v = Some(sv);
                        }
                        if e.power_loss_mw.is_none()
                            && let Some(&pw) = rms_p_map.get(&eid)
                        {
                            e.power_loss_mw = Some(pw * 1000.0);
                        }
                    }
                }
                let _ = outer.send(snap);
            }
        })
    });

    let mut res = solve_coupled_thermal(
        ctx,
        &grid_for_solve,
        config,
        probes,
        if stream_tx.is_some() { Some(&mid_tx) } else { None },
        cancel,
    )?;
    drop(mid_tx);
    if let Some(h) = forwarder {
        let _ = h.join();
    }

    // Merge MNA branch peak/settled metrics into `last_ir.element_metrics`, and preserve MNA
    // transient waveforms (only fall back to flat 2-point DC IR lines if MNA omitted an element).
    let t_end = config.env.duration_s.max(0.1) as f64;
    if let Some(ir) = &mut res.last_ir {
        for (&eid, &pk) in &mna_res.branch_peak_current_a {
            let e = ir.element_metrics.entry(eid).or_default();
            e.peak_current_a = Some(e.peak_current_a.unwrap_or(0.0).max(pk));
            if e.current_a.is_none()
                && let Some(&si) = mna_res.branch_settled_current_a.get(&eid)
            {
                e.current_a = Some(si);
            }
            if e.voltage_v.is_none()
                && let Some(&sv) = mna_res.branch_settled_voltage_v.get(&eid)
            {
                e.voltage_v = Some(sv);
            }
            if e.power_loss_mw.is_none()
                && let Some(&pw) = mna_res.branch_rms_power_w.get(&eid)
            {
                e.power_loss_mw = Some(pw * 1000.0);
            }
        }
        for (&eid, m) in &ir.element_metrics {
            let ew = mna_res
                .circuit_ts
                .elements
                .entry(eid)
                .or_insert_with(ElementWaveform::default);
            if ew.voltage_v.is_empty()
                && let Some(v) = m.voltage_v
            {
                ew.voltage_v.push((0.0, v as f64));
                ew.voltage_v.push((t_end, v as f64));
            }
            if ew.current_a.is_empty()
                && let Some(i_a) = m.current_a
            {
                ew.current_a.push((0.0, i_a as f64));
                ew.current_a.push((t_end, i_a as f64));
            }
        }
    }
    let mut temp_metrics =
        build_element_metrics(&grid_for_solve, &res.final_temp_c, res.last_ir.as_ref());
    for (&fid, &p_w) in &mna_res.component_power_w {
        let e = temp_metrics.entry(ElementId::Footprint(fid)).or_default();
        let p_mw = p_w * 1000.0;
        e.power_loss_mw = Some(e.power_loss_mw.unwrap_or(0.0).max(p_mw));
    }
    for (eid, m) in &temp_metrics {
        if let Some(t_pk) = m.temp_c {
            let ew = mna_res
                .circuit_ts
                .elements
                .entry(*eid)
                .or_insert_with(ElementWaveform::default);
            ew.temp_c.push((0.0, config.env.ambient_c as f64));
            ew.temp_c.push((t_end, t_pk as f64));
        }
    }
    if let Some(ir) = &mut res.last_ir {
        ir.element_metrics = temp_metrics;
    }

    res.mna = Some(mna_res);
    Ok(res)
}

fn parallel_minmax(values: &[f32]) -> (f32, f32) {
    values
        .par_iter()
        .fold(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(mn, mx), &v| (mn.min(v), mx.max(v)),
        )
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(mn1, mx1), (mn2, mx2)| (mn1.min(mn2), mx1.max(mx2)),
        )
}

fn build_total_power(grid: &SimGrid, ir: Option<&IrDropResult>) -> Vec<f32> {
    if let Some(res) = ir {
        grid.boundaries
            .component_power_w
            .par_iter()
            .zip(res.joule_power_w.par_iter())
            .map(|(&c, &j)| c + j)
            .collect()
    } else {
        grid.boundaries.component_power_w.clone()
    }
}

fn evaluate_ir_probes(
    grid: &SimGrid,
    ir: Option<&IrDropResult>,
    probes: &[Probe],
) -> Vec<(u32, FieldQuantity, f64)> {
    let mut out = Vec::new();
    let Some(r) = ir else {
        return out;
    };
    if probes.is_empty() {
        return out;
    }
    for (pid, val) in evaluate_probes(grid, &r.voltage_v, probes, true) {
        out.push((pid, FieldQuantity::VoltageV, val));
    }
    for (pid, val) in evaluate_probes(grid, &r.voltage_drop_mv, probes, true) {
        out.push((pid, FieldQuantity::VoltageDropMv, val));
    }
    for (pid, val) in evaluate_probes(grid, &r.current_a, probes, true) {
        out.push((pid, FieldQuantity::CurrentA, val));
    }
    for (pid, val) in evaluate_probes(grid, &r.current_density_a_mm2, probes, true) {
        out.push((pid, FieldQuantity::CurrentDensityAMm2, val));
    }
    for (pid, val) in evaluate_probes(grid, &r.power_density_mw_mm3, probes, true) {
        out.push((pid, FieldQuantity::PowerDensityMwMm3, val));
    }
    out
}

fn build_element_metrics(
    grid: &SimGrid,
    temp: &[f32],
    ir: Option<&IrDropResult>,
) -> HashMap<ElementId, ElementMetrics> {
    let mut element_metrics = ir.map(|r| r.element_metrics.clone()).unwrap_or_default();

    // Parallel per-element peak temperature aggregation via Rayon fold + reduce.
    let temp_peaks: HashMap<ElementId, f32> = temp
        .par_iter()
        .zip(grid.owner_element.par_iter())
        .fold(HashMap::<ElementId, f32>::new, |mut map, (&t, owner)| {
            if let Some(eid) = *owner {
                map.entry(eid)
                    .and_modify(|cur| *cur = cur.max(t))
                    .or_insert(t);
            }
            map
        })
        .reduce(HashMap::new, |mut a, b| {
            for (eid, t) in b {
                a.entry(eid).and_modify(|cur| *cur = cur.max(t)).or_insert(t);
            }
            a
        });

    for (eid, t) in temp_peaks {
        let e = element_metrics.entry(eid).or_default();
        e.temp_c = Some(e.temp_c.unwrap_or(f32::NEG_INFINITY).max(t));
    }

    // Roll up per-pad metrics into owning `ElementId::Footprint(fid)` entries.
    let pad_rollups: Vec<(u32, ElementMetrics)> = element_metrics
        .iter()
        .filter_map(|(eid, m)| {
            if let ElementId::Pad(pid) = eid
                && let Some(&fid) = grid.pad_to_footprint.get(pid)
            {
                Some((fid, *m))
            } else {
                None
            }
        })
        .collect();
    for (fid, m) in pad_rollups {
        let e = element_metrics.entry(ElementId::Footprint(fid)).or_default();
        if let Some(t) = m.temp_c {
            e.temp_c = Some(e.temp_c.unwrap_or(f32::NEG_INFINITY).max(t));
        }
        if let Some(j) = m.current_density_a_mm2 {
            e.current_density_a_mm2 = Some(e.current_density_a_mm2.unwrap_or(0.0).max(j));
        }
        if let Some(vd) = m.voltage_drop_mv {
            e.voltage_drop_mv = Some(e.voltage_drop_mv.unwrap_or(0.0).max(vd));
        }
        if let Some(pmw) = m.power_loss_mw {
            e.power_loss_mw = Some(e.power_loss_mw.unwrap_or(0.0) + pmw);
        }
    }

    // Also include package center temperature for components dissipating body TDP.
    for &(fid, cell) in &grid.footprint_center_cell {
        if cell < temp.len() {
            let t = temp[cell];
            let e = element_metrics.entry(ElementId::Footprint(fid)).or_default();
            e.temp_c = Some(e.temp_c.unwrap_or(f32::NEG_INFINITY).max(t));
        }
    }

    element_metrics
}

#[allow(clippy::too_many_arguments)]
fn step_thermal_implicit_cpu(
    grid: &SimGrid,
    pre: &ThermalPrecompute,
    env: &ThermalEnvironment,
    power_w: &[f32],
    temp_prev: &[f32],
    temp_cur: &mut [f32],
    dt_s: f32,
    sweeps: u32,
) {
    let nx = grid.nx;
    let ny = grid.ny;
    let plane = nx * ny;
    let amb = env.ambient_c;
    let amb_k = amb + 273.15;
    let amb_k2 = amb_k * amb_k;
    let amb_k4 = amb_k2 * amb_k2;
    let num_layers = grid.num_layers;
    let total_cells = plane * num_layers;

    for _ in 0..sweeps {
        for parity in 0..2usize {
            let t_ptr = temp_cur.as_mut_ptr() as usize;
            (0..num_layers * ny).into_par_iter().for_each(|row_g| {
                let l = row_g / ny;
                let y = row_g % ny;
                let base = l * plane + y * nx;
                // SAFETY: Red-Black parity `(x + y + l) & 1` guarantees no thread writes to any neighbor read here.
                let t_ro = unsafe { std::slice::from_raw_parts(t_ptr as *const f32, total_cells) };
                for x in 0..nx {
                    if (x + y + l) & 1 != parity {
                        continue;
                    }
                    let idx = base + x;
                    let t_prev = temp_prev[idx];
                    let a_dt = 1.0 / (pre.inv_cap[idx] * dt_s).max(1e-12);
                    let g_c = pre.g_xy[idx];

                    let mut diag = a_dt;
                    let mut rhs = a_dt * t_prev + power_w[idx];

                    if x > 0 {
                        let nb = idx - 1;
                        let gn = pre.g_xy[nb];
                        let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                        diag += g_edge;
                        rhs += g_edge * t_ro[nb];
                    }
                    if x + 1 < nx {
                        let nb = idx + 1;
                        let gn = pre.g_xy[nb];
                        let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                        diag += g_edge;
                        rhs += g_edge * t_ro[nb];
                    }
                    if y > 0 {
                        let nb = idx - nx;
                        let gn = pre.g_xy[nb];
                        let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                        diag += g_edge;
                        rhs += g_edge * t_ro[nb];
                    }
                    if y + 1 < ny {
                        let nb = idx + nx;
                        let gn = pre.g_xy[nb];
                        let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                        diag += g_edge;
                        rhs += g_edge * t_ro[nb];
                    }
                    if l > 0 {
                        let nb_up = idx - plane;
                        let gz = pre.g_z_down[nb_up];
                        diag += gz;
                        rhs += gz * t_ro[nb_up];
                    }
                    if l + 1 < num_layers {
                        let gz = pre.g_z_down[idx];
                        diag += gz;
                        rhs += gz * t_ro[idx + plane];
                    }
                    let vs = pre.via_offset[idx] as usize;
                    let vc = pre.via_count[idx] as usize;
                    for e in &pre.via_entries[vs..vs + vc] {
                        diag += e.g_therm;
                        rhs += e.g_therm * t_ro[e.neighbor as usize];
                    }

                    let mut h_surf = 0.0f32;
                    let mut rad_mult = 0.0f32;
                    if l == 0 {
                        h_surf += pre.h_top_area;
                        rad_mult += pre.rad_coeff;
                    }
                    if l + 1 == num_layers {
                        h_surf += pre.h_bottom_area;
                        rad_mult += pre.rad_coeff;
                    }
                    if h_surf > 0.0 {
                        diag += h_surf;
                        rhs += h_surf * amb;
                    }
                    if rad_mult > 0.0 {
                        let t0_k = t_prev + 273.15;
                        let t0_k2 = t0_k * t0_k;
                        let q_rad0 = rad_mult * (t0_k2 * t0_k2 - amb_k4);
                        let g_rad = 4.0 * rad_mult * t0_k2 * t0_k;
                        diag += g_rad;
                        rhs += g_rad * t_prev - q_rad0;
                    }

                    let t_gs = rhs / diag.max(1e-20);
                    let t_old = t_ro[idx];
                    unsafe {
                        *(t_ptr as *mut f32).add(idx) =
                            (t_old + OMEGA_TH * (t_gs - t_old)).clamp(-50.0, 500.0);
                    }
                }
            });
        }
    }
}

struct GpuThermalState {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    reduce_minmax_pipeline: wgpu::ComputePipeline,
    gather_probes_pipeline: wgpu::ComputePipeline,
    params_red_buf: wgpu::Buffer,
    params_black_buf: wgpu::Buffer,
    temp_prev: wgpu::Buffer,
    temp_cur: wgpu::Buffer,
    power_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    wg_minmax_buf: wgpu::Buffer,
    wg_minmax_readback: wgpu::Buffer,
    probe_values_buf: wgpu::Buffer,
    probe_values_readback: wgpu::Buffer,
    bg_red: wgpu::BindGroup,
    bg_black: wgpu::BindGroup,
    bg_reduce: wgpu::BindGroup,
    base_params: ThermalParamsUniform,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    reduce_wg: u32,
    probe_index_count: u32,
    cell_count: usize,
}

impl GpuThermalState {
    fn new(
        gpu: &crate::backend::WgpuComputeContext,
        grid: &SimGrid,
        pre: &ThermalPrecompute,
        env: &ThermalEnvironment,
        init_temp: &[f32],
        init_power: &[f32],
        probe_plan: &ProbeGatherPlan,
    ) -> Self {
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let n = grid.cell_count();

        let shader = gpu.cached_shader("thermal_implicit_rb", include_str!("shaders/thermal.wgsl"));
        let reduce_shader =
            gpu.cached_shader("thermal_reduce", include_str!("shaders/thermal_reduce.wgsl"));

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal_bgl"),
            entries: &[
                buf_layout(0, wgpu::BufferBindingType::Uniform),
                buf_layout(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buf_layout(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(4, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(5, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(6, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(7, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(8, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(9, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("thermal_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal_reduce_bgl"),
            entries: &[
                buf_layout(0, wgpu::BufferBindingType::Uniform),
                buf_layout(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(2, wgpu::BufferBindingType::Storage { read_only: false }),
                buf_layout(3, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("thermal_reduce_pl"),
            bind_group_layouts: &[Some(&reduce_bgl)],
            immediate_size: 0,
        });
        let reduce_minmax_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("thermal_reduce_minmax_pipeline"),
                layout: Some(&reduce_pl),
                module: &reduce_shader,
                entry_point: Some("reduce_minmax"),
                compilation_options: Default::default(),
                cache: None,
            });
        let gather_probes_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("thermal_gather_probes_pipeline"),
                layout: Some(&reduce_pl),
                module: &reduce_shader,
                entry_point: Some("gather_probes"),
                compilation_options: Default::default(),
                cache: None,
            });

        let base_params = ThermalParamsUniform {
            nx: grid.nx as u32,
            ny: grid.ny as u32,
            num_layers: grid.num_layers as u32,
            parity: 0,
            dt_s: pre.macro_dt_s,
            ambient_c: env.ambient_c,
            h_top_area: pre.h_top_area,
            h_bottom_area: pre.h_bottom_area,
            rad_coeff: pre.rad_coeff,
            omega_th: OMEGA_TH,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let black_params = ThermalParamsUniform {
            parity: 1,
            ..base_params
        };

        let params_red_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_params_red"),
            contents: bytemuck::bytes_of(&base_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let params_black_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_params_black"),
            contents: bytemuck::bytes_of(&black_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let temp_prev = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_temp_prev"),
            contents: bytemuck::cast_slice(init_temp),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let temp_cur = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_temp_cur"),
            contents: bytemuck::cast_slice(init_temp),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let cap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_cap"),
            contents: bytemuck::cast_slice(&pre.inv_cap),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let gxy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_gxy"),
            contents: bytemuck::cast_slice(&pre.g_xy),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let gz_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_gz"),
            contents: bytemuck::cast_slice(&pre.g_z_down),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let power_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_power"),
            contents: bytemuck::cast_slice(init_power),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let voff_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_voff"),
            contents: bytemuck::cast_slice(&pre.via_offset),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vcnt_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_vcnt"),
            contents: bytemuck::cast_slice(&pre.via_count),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vent_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_vent"),
            contents: bytemuck::cast_slice(&pre.via_entries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th_readback"),
            size: (n * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let reduce_wg = ((n as u32).div_ceil(256)).clamp(1, 1024);
        let wg_minmax_bytes = (reduce_wg as usize * 8) as u64; // vec2<f32> per workgroup
        let wg_minmax_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th_wg_minmax"),
            size: wg_minmax_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let wg_minmax_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th_wg_minmax_readback"),
            size: wg_minmax_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let probe_index_count = probe_plan.flat_indices.len() as u32;
        let dummy_idx = [0u32];
        let probe_idx_slice: &[u32] = if probe_plan.flat_indices.is_empty() {
            &dummy_idx
        } else {
            &probe_plan.flat_indices
        };
        let probe_indices_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_probe_indices"),
            contents: bytemuck::cast_slice(probe_idx_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let probe_val_bytes = (probe_idx_slice.len() * 4) as u64;
        let probe_values_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th_probe_values"),
            size: probe_val_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let probe_values_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("th_probe_values_readback"),
            size: probe_val_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let reduce_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_reduce_params"),
            contents: bytemuck::bytes_of(&ThermalReduceParamsUniform {
                cell_count: n as u32,
                probe_index_count,
                _pad0: 0,
                _pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mk_bg = |pbuf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("th_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: temp_prev.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: temp_cur.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: cap_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: gxy_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: gz_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: power_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: voff_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: vcnt_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: vent_buf.as_entire_binding() },
                ],
            })
        };

        let bg_red = mk_bg(&params_red_buf);
        let bg_black = mk_bg(&params_black_buf);

        let bg_reduce = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("th_reduce_bg"),
            layout: &reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: reduce_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: temp_cur.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wg_minmax_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: probe_indices_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: probe_values_buf.as_entire_binding() },
            ],
        });

        Self {
            device,
            queue,
            pipeline,
            reduce_minmax_pipeline,
            gather_probes_pipeline,
            params_red_buf,
            params_black_buf,
            temp_prev,
            temp_cur,
            power_buf,
            readback_buf,
            wg_minmax_buf,
            wg_minmax_readback,
            probe_values_buf,
            probe_values_readback,
            bg_red,
            bg_black,
            bg_reduce,
            base_params,
            wg_x: (grid.nx as u32).div_ceil(2).div_ceil(16),
            wg_y: (grid.ny as u32).div_ceil(16),
            wg_z: grid.num_layers as u32,
            reduce_wg,
            probe_index_count,
            cell_count: n,
        }
    }

    fn update_power(&self, power_w: &[f32]) {
        self.queue
            .write_buffer(&self.power_buf, 0, bytemuck::cast_slice(power_w));
    }

    fn step_batch(&mut self, dt_s: f32, steps: u32, sweeps: u32) -> Result<(), SimError> {
        if (self.base_params.dt_s - dt_s).abs() > 1e-8 {
            self.base_params.dt_s = dt_s;
            let red = ThermalParamsUniform {
                parity: 0,
                ..self.base_params
            };
            let black = ThermalParamsUniform {
                parity: 1,
                ..self.base_params
            };
            self.queue
                .write_buffer(&self.params_red_buf, 0, bytemuck::bytes_of(&red));
            self.queue
                .write_buffer(&self.params_black_buf, 0, bytemuck::bytes_of(&black));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("th_implicit_batch"),
            });
        let byte_size = (self.cell_count * 4) as u64;
        for _ in 0..steps {
            encoder.copy_buffer_to_buffer(&self.temp_cur, 0, &self.temp_prev, 0, byte_size);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("th_rb_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for _ in 0..sweeps {
                pass.set_bind_group(0, &self.bg_red, &[]);
                pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                pass.set_bind_group(0, &self.bg_black, &[]);
                pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::Poll);
        Ok(())
    }

    /// Reads back only GPU-reduced min/max (<= 8 KB) and active probe cells (few KB),
    /// eliminating full-grid PCIe readbacks on high-frequency `0.1 s` graph ticks.
    fn readback_light_stats(
        &self,
        probe_plan: &ProbeGatherPlan,
    ) -> Result<(f32, f32, Vec<f32>), SimError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("th_light_stats_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("th_reduce_minmax_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_minmax_pipeline);
            pass.set_bind_group(0, &self.bg_reduce, &[]);
            pass.dispatch_workgroups(self.reduce_wg, 1, 1);

            if self.probe_index_count > 0 {
                pass.set_pipeline(&self.gather_probes_pipeline);
                pass.set_bind_group(0, &self.bg_reduce, &[]);
                pass.dispatch_workgroups(self.probe_index_count.div_ceil(256), 1, 1);
            }
        }

        let mm_bytes = (self.reduce_wg as usize * 8) as u64;
        encoder.copy_buffer_to_buffer(&self.wg_minmax_buf, 0, &self.wg_minmax_readback, 0, mm_bytes);
        let p_bytes = (self.probe_index_count as usize * 4) as u64;
        if self.probe_index_count > 0 {
            encoder.copy_buffer_to_buffer(
                &self.probe_values_buf,
                0,
                &self.probe_values_readback,
                0,
                p_bytes,
            );
        }
        self.queue.submit(Some(encoder.finish()));

        let mm_slice = self.wg_minmax_readback.slice(..);
        let (tx_mm, rx_mm) = std::sync::mpsc::channel();
        mm_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_mm.send(res);
        });

        let rx_p = if self.probe_index_count > 0 {
            let p_slice = self.probe_values_readback.slice(..);
            let (tx_p, rx_p) = std::sync::mpsc::channel();
            p_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_p.send(res);
            });
            Some(rx_p)
        } else {
            None
        };

        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        rx_mm
            .recv()
            .map_err(|_| SimError::GpuUnavailable("minmax readback channel dropped".into()))?
            .map_err(|e| SimError::GpuUnavailable(format!("minmax map failed: {e}")))?;

        let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
        {
            let data = mm_slice.get_mapped_range().map_err(|e| {
                SimError::GpuUnavailable(format!("minmax map range failed: {e}"))
            })?;
            let pairs: &[[f32; 2]] = bytemuck::cast_slice(&data);
            for &[lo, hi] in pairs {
                mn = mn.min(lo);
                mx = mx.max(hi);
            }
        }
        self.wg_minmax_readback.unmap();

        let gathered = if let Some(rx_p) = rx_p {
            rx_p.recv()
                .map_err(|_| SimError::GpuUnavailable("probe readback channel dropped".into()))?
                .map_err(|e| SimError::GpuUnavailable(format!("probe map failed: {e}")))?;
            let p_slice = self.probe_values_readback.slice(..);
            let vals = {
                let data = p_slice.get_mapped_range().map_err(|e| {
                    SimError::GpuUnavailable(format!("probe map range failed: {e}"))
                })?;
                let floats: &[f32] = bytemuck::cast_slice(&data);
                floats[..probe_plan.flat_indices.len()].to_vec()
            };
            self.probe_values_readback.unmap();
            vals
        } else {
            Vec::new()
        };

        Ok((mn, mx, gathered))
    }

    fn readback(&self, dst: &mut [f32]) -> Result<(), SimError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("th_readback_enc"),
            });
        encoder.copy_buffer_to_buffer(
            &self.temp_cur,
            0,
            &self.readback_buf,
            0,
            (self.cell_count * 4) as u64,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| SimError::GpuUnavailable("thermal readback channel dropped".into()))?
            .map_err(|e| SimError::GpuUnavailable(format!("thermal map failed: {e}")))?;
        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| SimError::GpuUnavailable(format!("thermal map range failed: {e}")))?;
            dst.copy_from_slice(bytemuck::cast_slice(&data));
        }
        self.readback_buf.unmap();
        Ok(())
    }
}
