use crate::SimError;
use crate::backend::ComputeContext;
use crate::grid::SimGrid;
use bytemuck::{Pod, Zeroable};
use pcb_core::{CancellationToken, ElementId, ElementMetrics};
use rayon::prelude::*;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

#[derive(Debug, Clone)]
pub struct IrDropConfig {
    pub max_iterations: u32,
    pub convergence_tol: f32,
    pub omega: f32,
    pub load_factor: f32,
    pub hotpath_count: usize,
}

impl Default for IrDropConfig {
    fn default() -> Self {
        Self {
            max_iterations: 6000,
            convergence_tol: 1e-4,
            omega: 1.82,
            load_factor: 1.0,
            hotpath_count: 10,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HotpathReport {
    pub rank: usize,
    pub element_id: Option<ElementId>,
    pub layer_name: String,
    pub position_mm: [f32; 3],
    pub current_density_a_mm2: f32,
    pub voltage_drop_mv: f32,
    pub joule_power_mw: f32,
}

#[derive(Debug, Clone)]
pub struct IrDropResult {
    pub voltage_v: Vec<f32>,
    pub voltage_drop_mv: Vec<f32>,
    pub current_density_a_mm2: Vec<f32>,
    /// Per-cell Joule heating [W].
    pub joule_power_w: Vec<f32>,
    /// Per-cell power density [mW/mm³].
    pub power_density_mw_mm3: Vec<f32>,
    pub max_drop_mv: f32,
    pub max_j_a_mm2: f32,
    pub total_joule_power_w: f32,
    pub hotpaths: Vec<HotpathReport>,
    pub element_metrics: HashMap<ElementId, ElementMetrics>,
    pub iterations: u32,
    pub residual: f32,
    pub used_gpu: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrParamsUniform {
    nx: u32,
    ny: u32,
    num_layers: u32,
    parity: u32,
    omega: f32,
    inv_cell_sq_dummy: f32,
    load_factor: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuViaEntry {
    neighbor: u32,
    g_elec: f32,
}

/// Precomputed CSR adjacency list of vertical via links for both GPU and CPU solvers.
pub(crate) struct ViaCsr {
    pub offset: Vec<u32>,
    pub count: Vec<u32>,
    pub entries: Vec<GpuViaEntry>,
}

pub(crate) fn build_via_csr(grid: &SimGrid, temp_c: Option<&[f32]>) -> ViaCsr {
    let n = grid.cell_count();
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for link in &grid.via_links {
        let ta = temp_c.map(|t| t[link.cell_a as usize]).unwrap_or(20.0);
        let tb = temp_c.map(|t| t[link.cell_b as usize]).unwrap_or(20.0);
        let t_avg = 0.5 * (ta + tb);
        let scale = 1.0 / (1.0 + grid.alpha_cu * (t_avg - 20.0)).max(0.1);
        let g = link.g_elec_s * scale;
        adj[link.cell_a as usize].push((link.cell_b, g));
        adj[link.cell_b as usize].push((link.cell_a, g));
    }

    let mut offset = Vec::with_capacity(n);
    let mut count = Vec::with_capacity(n);
    let mut entries = Vec::new();
    for list in adj {
        offset.push(entries.len() as u32);
        count.push(list.len() as u32);
        for (neighbor, g_elec) in list {
            entries.push(GpuViaEntry { neighbor, g_elec });
        }
    }
    if entries.is_empty() {
        // Keep storage buffer non-empty for strict wgpu validation.
        entries.push(GpuViaEntry {
            neighbor: 0,
            g_elec: 0.0,
        });
    }
    ViaCsr {
        offset,
        count,
        entries,
    }
}

/// Computes per-cell sheet conductance `g_eff = sigma(T) * thickness` [S].
pub(crate) fn compute_sheet_conductance(grid: &SimGrid, temp_c: Option<&[f32]>) -> Vec<f32> {
    let n = grid.cell_count();
    (0..n)
        .into_par_iter()
        .map(|i| {
            if grid.copper_mask[i] == 0 {
                0.0
            } else {
                let t = temp_c.map(|arr| arr[i]).unwrap_or(20.0);
                let sigma = grid.sigma_cu_20 / (1.0 + grid.alpha_cu * (t - 20.0)).max(0.1);
                sigma * grid.cu_thickness_m[i]
            }
        })
        .collect()
}

/// Solves 2.5D multi-layer DC IR drop on GPU (`wgpu` WGSL) when available or CPU (`rayon`) fallback.
pub fn solve_ir_drop(
    ctx: &ComputeContext,
    grid: &SimGrid,
    config: &IrDropConfig,
    temp_c: Option<&[f32]>,
    initial_voltage: Option<&[f32]>,
    cancel: &CancellationToken,
) -> Result<IrDropResult, SimError> {
    cancel.check()?;
    let n = grid.cell_count();
    if n == 0 {
        return Err(SimError::InvalidSetup("empty simulation grid".into()));
    }

    let g_eff = compute_sheet_conductance(grid, temp_c);
    let csr = build_via_csr(grid, temp_c);

    let mut fixed_flag = vec![0u32; n];
    let mut voltage = initial_voltage
        .map(|v| v.to_vec())
        .unwrap_or_else(|| vec![0.0f32; n]);
    let mut net_src_v: HashMap<u32, f32> = HashMap::new();

    // Seed each copper cell with its net's nominal source voltage for fast SOR convergence.
    for &(cell, v) in &grid.boundaries.dirichlet_cells {
        let ci = cell as usize;
        if ci < n {
            fixed_flag[ci] = 1;
            voltage[ci] = v;
            net_src_v.insert(grid.net_id[ci], v);
        }
    }
    if initial_voltage.is_none() {
        for i in 0..n {
            if grid.copper_mask[i] != 0
                && fixed_flag[i] == 0
                && let Some(&v) = net_src_v.get(&grid.net_id[i])
            {
                voltage[i] = v;
            }
        }
    }

    let mut injection_a = vec![0.0f32; n];
    for &(cell, curr_a, _net, _idx) in &grid.boundaries.current_injections {
        let ci = cell as usize;
        if ci < n {
            injection_a[ci] += curr_a;
        }
    }

    // O(N) BFS anchor guard: ensure every active connected copper component reaches at least one
    // Dirichlet anchor. Floating islands with current injection have no finite KCL solution and
    // would otherwise drift toward ±∞, destabilizing iterative solvers and GPU/CPU parity.
    {
        let nx = grid.nx;
        let ny = grid.ny;
        let plane = nx * ny;
        let mut anchored = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        for i in 0..n {
            if fixed_flag[i] != 0 && grid.copper_mask[i] != 0 {
                anchored[i] = true;
                queue.push_back(i);
            }
        }
        while let Some(idx) = queue.pop_front() {
            let my_net = grid.net_id[idx];
            if my_net == 0 {
                continue;
            }
            let rem = idx % plane;
            let y = rem / nx;
            let x = rem % nx;
            let mut try_push = |nb: usize| {
                if !anchored[nb] && grid.copper_mask[nb] != 0 && grid.net_id[nb] == my_net {
                    anchored[nb] = true;
                    queue.push_back(nb);
                }
            };
            if x > 0 {
                try_push(idx - 1);
            }
            if x + 1 < nx {
                try_push(idx + 1);
            }
            if y > 0 {
                try_push(idx - nx);
            }
            if y + 1 < ny {
                try_push(idx + nx);
            }
            let vs = csr.offset[idx] as usize;
            let vc = csr.count[idx] as usize;
            for entry in &csr.entries[vs..vs + vc] {
                try_push(entry.neighbor as usize);
            }
        }
        for i in 0..n {
            if grid.copper_mask[i] != 0 && !anchored[i] {
                fixed_flag[i] = 1;
                injection_a[i] = 0.0;
            }
        }
    }

    let (iterations, residual, used_gpu) = if let Some(gpu) = &ctx.gpu {
        let res = solve_ir_drop_wgpu(
            gpu,
            grid,
            config,
            &mut voltage,
            &g_eff,
            &fixed_flag,
            &injection_a,
            &csr,
            cancel,
        )?;
        (res.0, res.1, true)
    } else {
        let res = solve_ir_drop_cpu(
            grid,
            config,
            &mut voltage,
            &g_eff,
            &fixed_flag,
            &injection_a,
            &csr,
            cancel,
        )?;
        (res.0, res.1, false)
    };

    Ok(postprocess_ir_drop(
        grid,
        &voltage,
        &g_eff,
        &net_src_v,
        &csr,
        config.hotpath_count,
        iterations,
        residual,
        used_gpu,
    ))
}

fn effective_omega(grid: &SimGrid, requested: f32) -> f32 {
    let n_eff = (grid.nx.max(grid.ny) as f32).max(16.0);
    if n_eff >= 150.0 {
        let omega_opt = (2.0 / (1.0 + (std::f32::consts::PI / n_eff).sin())).clamp(1.75, 1.94);
        requested.max(omega_opt).clamp(1.0, 1.94)
    } else {
        requested.clamp(1.0, 1.94)
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_ir_drop_cpu(
    grid: &SimGrid,
    config: &IrDropConfig,
    voltage: &mut [f32],
    g_eff: &[f32],
    fixed_flag: &[u32],
    injection_a: &[f32],
    csr: &ViaCsr,
    cancel: &CancellationToken,
) -> Result<(u32, f32), SimError> {
    let nx = grid.nx;
    let ny = grid.ny;
    let plane = nx * ny;
    let omega = effective_omega(grid, config.omega);
    let load_factor = config.load_factor;

    let mut iters = 0u32;
    let mut max_delta = f32::INFINITY;
    let mut prev_snapshot = voltage.to_vec();

    let batch = 32u32;
    while iters < config.max_iterations {
        cancel.check()?;
        let do_check = (iters + batch >= config.max_iterations) || iters.is_multiple_of(128);
        if do_check {
            prev_snapshot.copy_from_slice(voltage);
        }

        let steps = batch.min(config.max_iterations - iters);
        for _ in 0..steps {
            for parity in 0..2usize {
                // Parallelize across Y rows using disjoint mutable slices safely via ptr wrapper.
                let v_ptr = voltage.as_mut_ptr() as usize;
                let n_layers = grid.num_layers;
                (0..n_layers * ny).into_par_iter().for_each(|row_global| {
                    let l = row_global / ny;
                    let y = row_global % ny;
                    let base = l * plane + y * nx;
                    for x in 0..nx {
                        if (x + y + l) & 1 != parity {
                            continue;
                        }
                        let idx = base + x;
                        if grid.copper_mask[idx] == 0 || fixed_flag[idx] != 0 {
                            continue;
                        }
                        let g_c = g_eff[idx];
                        if g_c <= 0.0 {
                            continue;
                        }
                        let my_net = grid.net_id[idx];
                        if my_net == 0 {
                            continue;
                        }
                        let mut sum_gv = injection_a[idx] * load_factor;
                        let mut sum_g = 0.0f32;

                        // SAFETY: Red-Black parity guarantees no thread writes to any neighbor read here.
                        let v_ro = unsafe { std::slice::from_raw_parts(v_ptr as *const f32, plane * n_layers) };

                        let mut add_nb = |nb: usize| {
                            if grid.copper_mask[nb] != 0 && grid.net_id[nb] == my_net {
                                let g_n = g_eff[nb];
                                let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
                                sum_g += g_edge;
                                sum_gv += g_edge * v_ro[nb];
                            }
                        };

                        if x > 0 {
                            add_nb(idx - 1);
                        }
                        if x + 1 < nx {
                            add_nb(idx + 1);
                        }
                        if y > 0 {
                            add_nb(idx - nx);
                        }
                        if y + 1 < ny {
                            add_nb(idx + nx);
                        }

                        let vs = csr.offset[idx] as usize;
                        let vc = csr.count[idx] as usize;
                        for entry in &csr.entries[vs..vs + vc] {
                            let nb = entry.neighbor as usize;
                            if grid.net_id[nb] == my_net {
                                sum_g += entry.g_elec;
                                sum_gv += entry.g_elec * v_ro[nb];
                            }
                        }

                        if sum_g > 1e-30 {
                            let v_gs = sum_gv / sum_g;
                            let v_old = v_ro[idx];
                            unsafe {
                                *(v_ptr as *mut f32).add(idx) = v_old + omega * (v_gs - v_old);
                            }
                        }
                    }
                });
            }
            iters += 1;
        }

        if do_check {
            max_delta = voltage
                .par_iter()
                .zip(prev_snapshot.par_iter())
                .map(|(a, b)| (a - b).abs())
                .reduce(|| 0.0f32, f32::max);
            if max_delta < config.convergence_tol {
                break;
            }
        }
    }

    Ok((iters, max_delta))
}

#[allow(clippy::too_many_arguments)]
fn solve_ir_drop_wgpu(
    gpu: &crate::backend::WgpuComputeContext,
    grid: &SimGrid,
    config: &IrDropConfig,
    voltage: &mut [f32],
    g_eff: &[f32],
    fixed_flag: &[u32],
    injection_a: &[f32],
    csr: &ViaCsr,
    cancel: &CancellationToken,
) -> Result<(u32, f32), SimError> {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let n = grid.cell_count();
    let cu_u32: Vec<u32> = grid.copper_mask.iter().map(|&m| m as u32).collect();

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ir_drop_rb_sor"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ir_drop.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ir_drop_bgl"),
        entries: &[
            buf_layout(0, wgpu::BufferBindingType::Uniform),
            buf_layout(1, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_layout(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(4, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(5, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(6, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(7, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(8, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_layout(9, wgpu::BufferBindingType::Storage { read_only: true }),
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ir_drop_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ir_drop_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let omega = effective_omega(grid, config.omega);
    let mk_uniform = |parity: u32| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ir_params"),
            contents: bytemuck::bytes_of(&IrParamsUniform {
                nx: grid.nx as u32,
                ny: grid.ny as u32,
                num_layers: grid.num_layers as u32,
                parity,
                omega,
                inv_cell_sq_dummy: 0.0,
                load_factor: config.load_factor,
                _pad: 0.0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let params_red = mk_uniform(0);
    let params_black = mk_uniform(1);

    let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_voltage"),
        contents: bytemuck::cast_slice(voltage),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_geff"),
        contents: bytemuck::cast_slice(g_eff),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cu_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_cu"),
        contents: bytemuck::cast_slice(&cu_u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let net_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_net"),
        contents: bytemuck::cast_slice(&grid.net_id),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let fix_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_fixed"),
        contents: bytemuck::cast_slice(fixed_flag),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let inj_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_inj"),
        contents: bytemuck::cast_slice(injection_a),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let voff_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_via_off"),
        contents: bytemuck::cast_slice(&csr.offset),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let vcnt_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_via_cnt"),
        contents: bytemuck::cast_slice(&csr.count),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let vent_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ir_via_entries"),
        contents: bytemuck::cast_slice(&csr.entries),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ir_readback"),
        size: (n * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mk_bg = |params_buf: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ir_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: v_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: g_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cu_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: net_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: fix_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: inj_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: voff_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: vcnt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: vent_buf.as_entire_binding() },
            ],
        })
    };
    let bg_red = mk_bg(&params_red);
    let bg_black = mk_bg(&params_black);

    let wg_x = (grid.nx as u32).div_ceil(16);
    let wg_y = (grid.ny as u32).div_ceil(16);
    let wg_z = grid.num_layers as u32;

    // Time-sliced submissions keep Windows WDDM responsive & enable immediate cancellation.
    let slice_iters = 128u32;
    let mut iters = 0u32;
    let mut last_residual = f32::INFINITY;
    let mut prev_v = voltage.to_vec();

    while iters < config.max_iterations {
        cancel.check()?;
        let batch = slice_iters.min(config.max_iterations - iters);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ir_drop_batch"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ir_drop_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            for _ in 0..batch {
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                pass.set_bind_group(0, &bg_black, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            }
        }
        iters += batch;

        let check_now = iters.is_multiple_of(256) || iters >= config.max_iterations;
        if check_now {
            encoder.copy_buffer_to_buffer(&v_buf, 0, &readback_buf, 0, (n * 4) as u64);
        }
        queue.submit(Some(encoder.finish()));

        if check_now {
            let slice = readback_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|_| SimError::GpuUnavailable("readback channel dropped".into()))?
                .map_err(|e| SimError::GpuUnavailable(format!("buffer map failed: {e}")))?;

            {
                let data = slice
                    .get_mapped_range()
                    .map_err(|e| SimError::GpuUnavailable(format!("get_mapped_range failed: {e}")))?;
                let floats: &[f32] = bytemuck::cast_slice(&data);
                last_residual = floats
                    .par_iter()
                    .zip(prev_v.par_iter())
                    .map(|(a, b)| (a - b).abs())
                    .reduce(|| 0.0f32, f32::max);
                prev_v.copy_from_slice(floats);
            }
            readback_buf.unmap();
            if last_residual < config.convergence_tol {
                break;
            }
        } else {
            let _ = device.poll(wgpu::PollType::Poll);
        }
    }

    voltage.copy_from_slice(&prev_v);
    Ok((iters, last_residual))
}

#[allow(clippy::too_many_arguments)]
fn postprocess_ir_drop(
    grid: &SimGrid,
    voltage: &[f32],
    g_eff: &[f32],
    net_src_v: &HashMap<u32, f32>,
    csr: &ViaCsr,
    hotpath_count: usize,
    iterations: u32,
    residual: f32,
    used_gpu: bool,
) -> IrDropResult {
    let n = grid.cell_count();
    let nx = grid.nx;
    let ny = grid.ny;
    let plane = nx * ny;
    let dx = grid.cell_size_m;

    let mut voltage_drop_mv = vec![0.0f32; n];
    let mut current_density_a_mm2 = vec![0.0f32; n];
    let mut joule_power_w = vec![0.0f32; n];
    let mut power_density_mw_mm3 = vec![0.0f32; n];

    let mut max_drop_mv = 0.0f32;
    let mut max_j = 0.0f32;
    let mut total_joule_w = 0.0f32;

    for l in 0..grid.num_layers {
        for y in 0..ny {
            for x in 0..nx {
                let idx = l * plane + y * nx + x;
                if grid.copper_mask[idx] == 0 {
                    continue;
                }
                let my_net = grid.net_id[idx];
                if my_net == 0 {
                    continue;
                }
                let v_c = voltage[idx];
                if let Some(&v_src) = net_src_v.get(&my_net) {
                    let drop = (v_src - v_c).abs() * 1000.0;
                    voltage_drop_mv[idx] = drop;
                    max_drop_mv = max_drop_mv.max(drop);
                }

                let g_c = g_eff[idx];
                let cu_t = grid.cu_thickness_m[idx].max(1e-6);
                let mut i_x = 0.0f32;
                let mut i_y = 0.0f32;
                let mut p_joule = 0.0f32;

                let mut eval_edge = |nb: usize, is_x: bool, sign: f32| {
                    if grid.copper_mask[nb] != 0 && grid.net_id[nb] == my_net {
                        let g_n = g_eff[nb];
                        let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
                        let dv = v_c - voltage[nb];
                        let i_edge = g_edge * dv;
                        p_joule += 0.5 * g_edge * dv * dv;
                        if is_x {
                            i_x += 0.5 * sign * i_edge;
                        } else {
                            i_y += 0.5 * sign * i_edge;
                        }
                    }
                };

                if x > 0 {
                    eval_edge(idx - 1, true, -1.0);
                }
                if x + 1 < nx {
                    eval_edge(idx + 1, true, 1.0);
                }
                if y > 0 {
                    eval_edge(idx - nx, false, -1.0);
                }
                if y + 1 < ny {
                    eval_edge(idx + nx, false, 1.0);
                }

                let vs = csr.offset[idx] as usize;
                let vc = csr.count[idx] as usize;
                for entry in &csr.entries[vs..vs + vc] {
                    let nb = entry.neighbor as usize;
                    if grid.net_id[nb] == my_net {
                        let dv = v_c - voltage[nb];
                        p_joule += 0.5 * entry.g_elec * dv * dv;
                    }
                }

                let i_mag = (i_x * i_x + i_y * i_y).sqrt();
                let area_mm2 = (dx * cu_t) * 1e6;
                let j_a_mm2 = i_mag / area_mm2.max(1e-6);

                current_density_a_mm2[idx] = j_a_mm2;
                joule_power_w[idx] = p_joule;
                let vol_mm3 = (dx * dx * cu_t) * 1e9;
                power_density_mw_mm3[idx] = (p_joule * 1000.0) / vol_mm3.max(1e-9);
                max_j = max_j.max(j_a_mm2);
                total_joule_w += p_joule;
            }
        }
    }

    // Aggregate per-element telemetry & pick top-K unique hotpaths.
    let mut element_metrics: HashMap<ElementId, ElementMetrics> = HashMap::new();
    let mut candidates: Vec<(usize, f32)> = Vec::new();

    for (idx, &j) in current_density_a_mm2.iter().enumerate() {
        if grid.copper_mask[idx] == 0 {
            continue;
        }
        if j > 1.0 {
            candidates.push((idx, j));
        }
        if let Some(eid) = grid.owner_element[idx] {
            let entry = element_metrics.entry(eid).or_default();
            entry.voltage_v = Some(voltage[idx]);
            entry.voltage_drop_mv = Some(
                entry
                    .voltage_drop_mv
                    .unwrap_or(0.0)
                    .max(voltage_drop_mv[idx]),
            );
            entry.current_density_a_mm2 = Some(entry.current_density_a_mm2.unwrap_or(0.0).max(j));
            entry.power_loss_mw = Some(entry.power_loss_mw.unwrap_or(0.0) + joule_power_w[idx] * 1000.0);
        }
    }

    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut hotpaths = Vec::new();
    let mut seen_elements = std::collections::HashSet::new();
    for (idx, j) in candidates {
        let eid = grid.owner_element[idx];
        if let Some(e) = eid
            && !seen_elements.insert(e)
        {
            continue;
        }
        let l = idx / plane;
        let rem = idx % plane;
        let y = rem / nx;
        let x = rem % nx;
        hotpaths.push(HotpathReport {
            rank: hotpaths.len() + 1,
            element_id: eid,
            layer_name: grid.layer_names[l].clone(),
            position_mm: grid.cell_center_mm(l, x, y),
            current_density_a_mm2: j,
            voltage_drop_mv: voltage_drop_mv[idx],
            joule_power_mw: joule_power_w[idx] * 1000.0,
        });
        if hotpaths.len() >= hotpath_count {
            break;
        }
    }

    IrDropResult {
        voltage_v: voltage.to_vec(),
        voltage_drop_mv,
        current_density_a_mm2,
        joule_power_w,
        power_density_mw_mm3,
        max_drop_mv,
        max_j_a_mm2: max_j,
        total_joule_power_w: total_joule_w,
        hotpaths,
        element_metrics,
        iterations,
        residual,
        used_gpu,
    }
}

pub(crate) fn buf_layout(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
