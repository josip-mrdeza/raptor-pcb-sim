use crate::SimError;
use crate::backend::ComputeContext;
use crate::grid::SimGrid;
use crate::ir_drop::{HotpathReport, IrDropConfig, IrDropResult, buf_layout, solve_ir_drop};
use crate::probe_eval::evaluate_probes;
use bytemuck::{Pod, Zeroable};
use crossbeam_channel::Sender;
use pcb_core::{
    CancellationToken, ElementId, ElementMetrics, FieldQuantity, JobProgress, LoadWaveform, Probe,
    ThermalEnvironment,
};
use rayon::prelude::*;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

const SIGMA_SB: f64 = 5.670_374_419e-8;

#[derive(Debug, Clone)]
pub struct ThermalConfig {
    pub env: ThermalEnvironment,
    pub sample_interval_s: f32,
    pub ir_config: IrDropConfig,
    /// When `true`, skips IR drop & Joule heating and simulates component TDP only.
    pub thermal_only: bool,
    /// Optional load waveform scale applied during transient sweeps.
    pub load_waveform: LoadWaveform,
    /// Maximum number of explicit sub-steps per GPU command submit.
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
            gpu_substep_batch: 128,
        }
    }
}

/// Streaming telemetry snapshot emitted from the solver to the UI thread.
#[derive(Debug, Clone)]
pub struct SimFrameSnapshot {
    pub sim_time_s: f64,
    pub temperature_c: Vec<f32>,
    pub voltage_v: Vec<f32>,
    pub voltage_drop_mv: Vec<f32>,
    pub current_density_a_mm2: Vec<f32>,
    pub power_density_mw_mm3: Vec<f32>,
    pub temp_min_c: f32,
    pub temp_max_c: f32,
    pub max_drop_mv: f32,
    pub max_j_a_mm2: f32,
    pub probe_samples: Vec<(u32, FieldQuantity, f64)>,
    pub element_metrics: HashMap<ElementId, ElementMetrics>,
    pub hotpaths: Vec<HotpathReport>,
    pub progress: JobProgress,
    pub used_gpu: bool,
    pub done: bool,
}

#[derive(Debug, Clone)]
pub struct ThermalResult {
    pub final_temp_c: Vec<f32>,
    pub max_temp_c: f32,
    pub min_temp_c: f32,
    pub last_ir: Option<IrDropResult>,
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
    _pad0: u32,
    dt_s: f32,
    ambient_c: f32,
    h_top_area: f32,
    h_bottom_area: f32,
    rad_coeff: f32,
    g_z_fr4: f32,
    _pad1: f32,
    _pad2: f32,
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
    dt_cfl_s: f32,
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

    for l in 0..grid.num_layers {
        let fr4_t = grid.layer_fr4_thickness_m[l] as f64;
        let g_z = if l + 1 < grid.num_layers {
            (grid.k_fr4_z as f64 * area / grid.dz_m[l] as f64) as f32
        } else {
            0.0
        };
        for y in 0..ny {
            for x in 0..nx {
                let idx = l * plane + y * nx + x;
                let cu_t = if grid.copper_mask[idx] != 0 {
                    grid.cu_thickness_m[idx] as f64
                } else {
                    0.0
                };
                let c_th = area * (grid.rho_cp_fr4 as f64 * fr4_t + grid.rho_cp_cu as f64 * cu_t);
                inv_cap[idx] = (1.0 / c_th.max(1e-9)) as f32;
                // Parallel composite in-plane thermal sheet conductance
                let k_eff_t = grid.k_fr4_xy as f64 * fr4_t + grid.k_cu as f64 * cu_t;
                g_xy[idx] = k_eff_t as f32;
                g_z_down[idx] = g_z;
            }
        }
    }

    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for link in &grid.via_links {
        adj[link.cell_a as usize].push((link.cell_b, link.g_therm_wk));
        adj[link.cell_b as usize].push((link.cell_a, link.g_therm_wk));
    }
    let mut via_offset = Vec::with_capacity(n);
    let mut via_count = Vec::with_capacity(n);
    let mut via_entries = Vec::new();
    for list in adj {
        via_offset.push(via_entries.len() as u32);
        via_count.push(list.len() as u32);
        for (neighbor, g_therm) in list {
            via_entries.push(GpuThermalViaEntry { neighbor, g_therm });
        }
    }
    if via_entries.is_empty() {
        via_entries.push(GpuThermalViaEntry {
            neighbor: 0,
            g_therm: 0.0,
        });
    }

    let h_top_area = (env.effective_h_top() * area) as f32;
    let h_bottom_area = (env.effective_h_bottom() * area) as f32;
    let rad_coeff = (env.emissivity.clamp(0.0, 1.0) as f64 * SIGMA_SB * area) as f32;

    // Conservative CFL stability limit across all cells (includes linearized rad allowance).
    let mut min_tau = f64::INFINITY;
    for l in 0..grid.num_layers {
        for y in 0..ny {
            for x in 0..nx {
                let idx = l * plane + y * nx + x;
                let g_c = g_xy[idx] as f64;
                let mut g_sum = 0.0f64;
                if x > 0 {
                    let gn = g_xy[idx - 1] as f64;
                    g_sum += (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                }
                if x + 1 < nx {
                    let gn = g_xy[idx + 1] as f64;
                    g_sum += (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                }
                if y > 0 {
                    let gn = g_xy[idx - nx] as f64;
                    g_sum += (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                }
                if y + 1 < ny {
                    let gn = g_xy[idx + nx] as f64;
                    g_sum += (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                }
                if l > 0 {
                    g_sum += g_z_down[idx - plane] as f64;
                }
                if l + 1 < grid.num_layers {
                    g_sum += g_z_down[idx] as f64;
                }
                let vs = via_offset[idx] as usize;
                let vc = via_count[idx] as usize;
                for e in &via_entries[vs..vs + vc] {
                    g_sum += e.g_therm as f64;
                }
                if l == 0 {
                    g_sum += h_top_area as f64 + 12.0 * area;
                }
                if l + 1 == grid.num_layers {
                    g_sum += h_bottom_area as f64 + 12.0 * area;
                }
                let c_th = 1.0 / (inv_cap[idx] as f64).max(1e-12);
                if g_sum > 1e-20 {
                    min_tau = min_tau.min(c_th / g_sum);
                }
            }
        }
    }
    let dt_cfl_s = (min_tau * 0.42).clamp(1e-5, 0.25) as f32;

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
        dt_cfl_s,
    }
}

/// Runs a transient thermal simulation (optionally coupled 2-way with DC IR drop & Joule heating),
/// streaming telemetry snapshots to `stream_tx` and obeying `cancel` immediately between batches.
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
    let duration_s = config.env.duration_s.max(pre.dt_cfl_s) as f64;
    let sample_dt = config.sample_interval_s.max(pre.dt_cfl_s) as f64;
    let coupling_dt = config.env.coupling_interval_s.max(sample_dt as f32) as f64;

    let mut temp = vec![config.env.ambient_c; n];
    let mut last_ir: Option<IrDropResult> = None;

    if !config.thermal_only {
        let mut ir_cfg = config.ir_config.clone();
        ir_cfg.load_factor = config.load_waveform.factor_at(0.0);
        let ir = solve_ir_drop(ctx, grid, &ir_cfg, Some(&temp), None, cancel)?;
        last_ir = Some(ir);
    }

    let mut power_w = build_total_power(grid, last_ir.as_ref());
    let used_gpu = ctx.gpu.is_some();

    let mut gpu_state = ctx
        .gpu
        .as_ref()
        .map(|gpu| GpuThermalState::new(gpu, grid, &pre, &config.env, &temp, &power_w));

    let mut t_cur = 0.0f64;
    let mut next_sample_t = 0.0f64;
    let mut next_couple_t = coupling_dt;
    let mut steps_executed = 0u64;
    let mut scratch_temp = temp.clone();

    while t_cur <= duration_s + 1e-9 {
        cancel.check()?;

        if t_cur >= next_sample_t - 1e-9 || t_cur >= duration_s - 1e-9 {
            let progress = JobProgress::new(
                if config.thermal_only {
                    "Transient Thermal"
                } else {
                    "Coupled Electro-Thermal"
                },
                (t_cur / duration_s).clamp(0.0, 1.0) as f32,
                format!("t = {t_cur:.2} / {duration_s:.1} s"),
            );

            if let Some(tx) = stream_tx {
                let snap = build_snapshot(
                    grid,
                    t_cur,
                    &temp,
                    last_ir.as_ref(),
                    probes,
                    progress,
                    used_gpu,
                    t_cur >= duration_s - 1e-9,
                );
                let _ = tx.send(snap);
            }
            next_sample_t += sample_dt;
        }

        if t_cur >= duration_s - 1e-9 {
            break;
        }

        // Advance up to the next sample/coupling milestone using CFL-safe sub-steps.
        let target_t = next_sample_t
            .min(if config.env.enable_electro_thermal_coupling && !config.thermal_only {
                next_couple_t
            } else {
                duration_s
            })
            .min(duration_s);

        let dt = pre.dt_cfl_s as f64;
        let substeps_needed = ((target_t - t_cur) / dt).ceil().max(1.0) as u64;
        let step_dt = ((target_t - t_cur) / substeps_needed as f64) as f32;

        let mut remaining = substeps_needed;
        while remaining > 0 {
            cancel.check()?;
            let batch = remaining.min(config.gpu_substep_batch.max(8) as u64) as u32;
            if let Some(gs) = gpu_state.as_mut() {
                gs.step_batch(step_dt, batch)?;
            } else {
                step_thermal_cpu(
                    grid,
                    &pre,
                    &config.env,
                    &power_w,
                    &mut temp,
                    &mut scratch_temp,
                    step_dt,
                    batch,
                );
            }
            steps_executed += batch as u64;
            remaining -= batch as u64;
        }

        if let Some(gs) = gpu_state.as_ref() {
            gs.readback(&mut temp)?;
        }
        t_cur = target_t;

        // 2-way electro-thermal coupling: refresh σ(T) and Joule power periodically.
        if !config.thermal_only
            && config.env.enable_electro_thermal_coupling
            && t_cur >= next_couple_t - 1e-9
            && t_cur < duration_s - 1e-9
        {
            let mut ir_cfg = config.ir_config.clone();
            ir_cfg.load_factor = config.load_waveform.factor_at(t_cur as f32);
            ir_cfg.max_iterations = ir_cfg.max_iterations.min(1200);
            let prev_v = last_ir.as_ref().map(|r| r.voltage_v.as_slice());
            let ir = solve_ir_drop(ctx, grid, &ir_cfg, Some(&temp), prev_v, cancel)?;
            power_w = build_total_power(grid, Some(&ir));
            if let Some(gs) = gpu_state.as_ref() {
                gs.update_power(&power_w);
            }
            last_ir = Some(ir);
            next_couple_t += coupling_dt;
        }
    }

    let (min_t, max_t) = temp
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
            (mn.min(v), mx.max(v))
        });

    Ok(ThermalResult {
        final_temp_c: temp,
        max_temp_c: max_t,
        min_temp_c: min_t,
        last_ir,
        steps_executed,
        dt_s: pre.dt_cfl_s,
        used_gpu,
    })
}

fn build_total_power(grid: &SimGrid, ir: Option<&IrDropResult>) -> Vec<f32> {
    let mut p = grid.boundaries.component_power_w.clone();
    if let Some(res) = ir {
        for (dst, &j) in p.iter_mut().zip(res.joule_power_w.iter()) {
            *dst += j;
        }
    }
    p
}

#[allow(clippy::too_many_arguments)]
fn build_snapshot(
    grid: &SimGrid,
    sim_time_s: f64,
    temp: &[f32],
    ir: Option<&IrDropResult>,
    probes: &[Probe],
    progress: JobProgress,
    used_gpu: bool,
    done: bool,
) -> SimFrameSnapshot {
    let (temp_min_c, temp_max_c) = temp
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
            (mn.min(v), mx.max(v))
        });
    let n = grid.cell_count();
    let voltage_v = ir
        .map(|r| r.voltage_v.clone())
        .unwrap_or_else(|| vec![0.0; n]);
    let voltage_drop_mv = ir
        .map(|r| r.voltage_drop_mv.clone())
        .unwrap_or_else(|| vec![0.0; n]);
    let current_density_a_mm2 = ir
        .map(|r| r.current_density_a_mm2.clone())
        .unwrap_or_else(|| vec![0.0; n]);
    let power_density_mw_mm3 = ir
        .map(|r| r.power_density_mw_mm3.clone())
        .unwrap_or_else(|| vec![0.0; n]);

    let mut probe_samples = Vec::new();
    for (pid, val) in evaluate_probes(grid, temp, probes, false) {
        probe_samples.push((pid, FieldQuantity::TemperatureC, val));
    }
    if ir.is_some() {
        for (pid, val) in evaluate_probes(grid, &voltage_v, probes, true) {
            probe_samples.push((pid, FieldQuantity::VoltageV, val));
        }
        for (pid, val) in evaluate_probes(grid, &voltage_drop_mv, probes, true) {
            probe_samples.push((pid, FieldQuantity::VoltageDropMv, val));
        }
        for (pid, val) in evaluate_probes(grid, &current_density_a_mm2, probes, true) {
            probe_samples.push((pid, FieldQuantity::CurrentDensityAMm2, val));
        }
        for (pid, val) in evaluate_probes(grid, &power_density_mw_mm3, probes, true) {
            probe_samples.push((pid, FieldQuantity::PowerDensityMwMm3, val));
        }
    }

    let mut element_metrics = ir.map(|r| r.element_metrics.clone()).unwrap_or_default();
    for (idx, &t) in temp.iter().enumerate() {
        if let Some(eid) = grid.owner_element[idx] {
            let e = element_metrics.entry(eid).or_default();
            e.temp_c = Some(e.temp_c.unwrap_or(f32::NEG_INFINITY).max(t));
        }
    }

    SimFrameSnapshot {
        sim_time_s,
        temperature_c: temp.to_vec(),
        voltage_v,
        voltage_drop_mv,
        current_density_a_mm2,
        power_density_mw_mm3,
        temp_min_c,
        temp_max_c,
        max_drop_mv: ir.map(|r| r.max_drop_mv).unwrap_or(0.0),
        max_j_a_mm2: ir.map(|r| r.max_j_a_mm2).unwrap_or(0.0),
        probe_samples,
        element_metrics,
        hotpaths: ir.map(|r| r.hotpaths.clone()).unwrap_or_default(),
        progress,
        used_gpu,
        done,
    }
}

#[allow(clippy::too_many_arguments)]
fn step_thermal_cpu(
    grid: &SimGrid,
    pre: &ThermalPrecompute,
    env: &ThermalEnvironment,
    power_w: &[f32],
    temp_a: &mut Vec<f32>,
    temp_b: &mut Vec<f32>,
    dt_s: f32,
    steps: u32,
) {
    let nx = grid.nx;
    let ny = grid.ny;
    let plane = nx * ny;
    let amb = env.ambient_c;
    let amb_k = amb + 273.15;
    let amb_k4 = amb_k * amb_k * amb_k * amb_k;
    let num_layers = grid.num_layers;

    for _ in 0..steps {
        let src: &[f32] = temp_a;
        temp_b.par_chunks_mut(nx).enumerate().for_each(|(row_g, out_row)| {
            let l = row_g / ny;
            let y = row_g % ny;
            let base = l * plane + y * nx;
            for (x, out_val) in out_row.iter_mut().enumerate() {
                let idx = base + x;
                let t_c = src[idx];
                let g_c = pre.g_xy[idx];
                let mut q = power_w[idx];

                if x > 0 {
                    let gn = pre.g_xy[idx - 1];
                    let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                    q += g_edge * (src[idx - 1] - t_c);
                }
                if x + 1 < nx {
                    let gn = pre.g_xy[idx + 1];
                    let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                    q += g_edge * (src[idx + 1] - t_c);
                }
                if y > 0 {
                    let gn = pre.g_xy[idx - nx];
                    let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                    q += g_edge * (src[idx - nx] - t_c);
                }
                if y + 1 < ny {
                    let gn = pre.g_xy[idx + nx];
                    let g_edge = (2.0 * g_c * gn) / (g_c + gn + 1e-30);
                    q += g_edge * (src[idx + nx] - t_c);
                }
                if l > 0 {
                    let nb_up = idx - plane;
                    q += pre.g_z_down[nb_up] * (src[nb_up] - t_c);
                }
                if l + 1 < num_layers {
                    q += pre.g_z_down[idx] * (src[idx + plane] - t_c);
                }
                let vs = pre.via_offset[idx] as usize;
                let vc = pre.via_count[idx] as usize;
                for e in &pre.via_entries[vs..vs + vc] {
                    q += e.g_therm * (src[e.neighbor as usize] - t_c);
                }

                let t_k = t_c + 273.15;
                let t_k2 = t_k * t_k;
                let rad_diff = t_k2 * t_k2 - amb_k4;
                if l == 0 {
                    q -= pre.h_top_area * (t_c - amb);
                    q -= pre.rad_coeff * rad_diff;
                }
                if l + 1 == num_layers {
                    q -= pre.h_bottom_area * (t_c - amb);
                    q -= pre.rad_coeff * rad_diff;
                }

                *out_val = (t_c + dt_s * q * pre.inv_cap[idx]).clamp(-50.0, 500.0);
            }
        });
        std::mem::swap(temp_a, temp_b);
    }
}

struct GpuThermalState {
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    temp_a: wgpu::Buffer,
    temp_b: wgpu::Buffer,
    power_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    ping: bool,
    base_params: ThermalParamsUniform,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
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
    ) -> Self {
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let n = grid.cell_count();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("thermal_pingpong"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/thermal.wgsl").into()),
        });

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

        let base_params = ThermalParamsUniform {
            nx: grid.nx as u32,
            ny: grid.ny as u32,
            num_layers: grid.num_layers as u32,
            _pad0: 0,
            dt_s: pre.dt_cfl_s,
            ambient_c: env.ambient_c,
            h_top_area: pre.h_top_area,
            h_bottom_area: pre.h_bottom_area,
            rad_coeff: pre.rad_coeff,
            g_z_fr4: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_params"),
            contents: bytemuck::bytes_of(&base_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let temp_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_temp_a"),
            contents: bytemuck::cast_slice(init_temp),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let temp_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("th_temp_b"),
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

        let mk_bg = |t_in: &wgpu::Buffer, t_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("th_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: t_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: t_out.as_entire_binding() },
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

        let bg_a_to_b = mk_bg(&temp_a, &temp_b);
        let bg_b_to_a = mk_bg(&temp_b, &temp_a);

        Self {
            device,
            queue,
            pipeline,
            params_buf,
            temp_a,
            temp_b,
            power_buf,
            readback_buf,
            bg_a_to_b,
            bg_b_to_a,
            ping: true,
            base_params,
            wg_x: (grid.nx as u32).div_ceil(16),
            wg_y: (grid.ny as u32).div_ceil(16),
            wg_z: grid.num_layers as u32,
            cell_count: n,
        }
    }

    fn update_power(&self, power_w: &[f32]) {
        self.queue
            .write_buffer(&self.power_buf, 0, bytemuck::cast_slice(power_w));
    }

    fn step_batch(&mut self, dt_s: f32, steps: u32) -> Result<(), SimError> {
        if (self.base_params.dt_s - dt_s).abs() > 1e-8 {
            self.base_params.dt_s = dt_s;
            self.queue
                .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.base_params));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("th_batch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("th_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for _ in 0..steps {
                let bg = if self.ping {
                    &self.bg_a_to_b
                } else {
                    &self.bg_b_to_a
                };
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                self.ping = !self.ping;
            }
        }
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::Poll);
        Ok(())
    }

    fn readback(&self, dst: &mut [f32]) -> Result<(), SimError> {
        let src_buf = if self.ping {
            &self.temp_a
        } else {
            &self.temp_b
        };
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("th_readback_enc"),
            });
        encoder.copy_buffer_to_buffer(
            src_buf,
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
