use crate::SimError;
use crate::backend::ComputeContext;
use crate::grid::SimGrid;
use bytemuck::{Pod, Zeroable};
use pcb_core::{CancellationToken, ElementId, ElementMetrics};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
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
            max_iterations: 16000,
            convergence_tol: 1e-5,
            omega: 1.90,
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
    pub voltage_v: Arc<Vec<f32>>,
    pub voltage_drop_mv: Arc<Vec<f32>>,
    /// Per-cell current magnitude [A] (exact KCL trace/via current on traces/arcs/vias, local cell flux on pours/pads).
    pub current_a: Arc<Vec<f32>>,
    pub current_density_a_mm2: Arc<Vec<f32>>,
    /// Per-cell Joule heating [W].
    pub joule_power_w: Vec<f32>,
    /// Per-cell power density [mW/mm³].
    pub power_density_mw_mm3: Arc<Vec<f32>>,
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
struct ReduceParamsUniform {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
    let mut count = vec![0u32; n];
    for link in &grid.via_links {
        count[link.cell_a as usize] += 1;
        count[link.cell_b as usize] += 1;
    }

    let mut offset = Vec::with_capacity(n);
    let mut total = 0u32;
    for &c in &count {
        offset.push(total);
        total += c;
    }

    let mut entries = if total == 0 {
        // Keep storage buffer non-empty for strict wgpu validation.
        vec![GpuViaEntry {
            neighbor: 0,
            g_elec: 0.0,
        }]
    } else {
        vec![
            GpuViaEntry {
                neighbor: 0,
                g_elec: 0.0,
            };
            total as usize
        ]
    };

    if total > 0 {
        let mut cursor = offset.clone();
        for link in &grid.via_links {
            let a = link.cell_a as usize;
            let b = link.cell_b as usize;
            let ta = temp_c.map(|t| t[a]).unwrap_or(20.0);
            let tb = temp_c.map(|t| t[b]).unwrap_or(20.0);
            let t_avg = 0.5 * (ta + tb);
            let scale = 1.0 / (1.0 + grid.alpha_cu * (t_avg - 20.0)).max(0.1);
            let g = link.g_elec_s * scale;

            let pa = cursor[a] as usize;
            cursor[a] += 1;
            entries[pa] = GpuViaEntry {
                neighbor: link.cell_b,
                g_elec: g,
            };

            let pb = cursor[b] as usize;
            cursor[b] += 1;
            entries[pb] = GpuViaEntry {
                neighbor: link.cell_a,
                g_elec: g,
            };
        }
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

/// Immutable per-grid IR topology (anchors, injections, perturbation seed `u = V - V_ref`, BFS guard).
/// Computed once per simulation and reused across all electro-thermal coupling steps.
pub(crate) struct IrTopology {
    pub fixed_flag: Vec<u32>,
    pub injection_a: Vec<f32>,
    pub net_src_v: HashMap<u32, f32>,
    pub seed_u: Vec<f32>,
}

impl IrTopology {
    pub(crate) fn build(grid: &SimGrid) -> Self {
        let n = grid.cell_count();
        let base_csr = build_via_csr(grid, None);

        let mut fixed_flag = vec![0u32; n];
        let mut seed_u = vec![0.0f32; n];
        let mut net_src_v: HashMap<u32, f32> = HashMap::new();

        for &(cell, v) in &grid.boundaries.dirichlet_cells {
            let ci = cell as usize;
            if ci < n {
                fixed_flag[ci] = 1;
                let v_ref = *net_src_v.entry(grid.net_id[ci]).or_insert(v);
                seed_u[ci] = v - v_ref;
            }
        }

        let mut injection_a = vec![0.0f32; n];
        for &(cell, curr_a, _net, _idx) in &grid.boundaries.current_injections {
            let ci = cell as usize;
            if ci < n {
                injection_a[ci] += curr_a;
            }
        }

        // O(N) BFS anchor guard: ensure every active connected copper component reaches at least
        // one Dirichlet anchor so floating islands never drift toward ±∞.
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
                let vs = base_csr.offset[idx] as usize;
                let vc = base_csr.count[idx] as usize;
                for entry in &base_csr.entries[vs..vs + vc] {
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

        Self {
            fixed_flag,
            injection_a,
            net_src_v,
            seed_u,
        }
    }
}

/// Persistent GPU IR-drop solver state reused across electro-thermal coupling steps.
/// Compiles shaders/pipelines once, keeps `voltage` warm in VRAM, and performs GPU-side
/// workgroup reduction so convergence checks read back <= 4 KB instead of full-grid arrays.
pub(crate) struct GpuIrDropState {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    sor_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    params_red: wgpu::Buffer,
    params_black: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    v_snap_buf: wgpu::Buffer,
    g_buf: wgpu::Buffer,
    vent_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    wg_max_buf: wgpu::Buffer,
    wg_max_readback_buf: wgpu::Buffer,
    bg_red: wgpu::BindGroup,
    bg_black: wgpu::BindGroup,
    bg_reduce: wgpu::BindGroup,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    reduce_wg: u32,
    cell_count: usize,
    nx: u32,
    ny: u32,
    num_layers: u32,
    last_omega: f32,
    last_load_factor: f32,
}

impl GpuIrDropState {
    fn new(
        gpu: &crate::backend::WgpuComputeContext,
        grid: &SimGrid,
        topo: &IrTopology,
        initial_voltage: &[f32],
        g_eff: &[f32],
        csr: &ViaCsr,
        config: &IrDropConfig,
    ) -> Self {
        let device = gpu.device.clone();
        let queue = gpu.queue.clone();
        let n = grid.cell_count();
        let cu_u32: Vec<u32> = grid.copper_mask.par_iter().map(|&m| m as u32).collect();

        let sor_shader = gpu.cached_shader("ir_drop_rb_sor", include_str!("shaders/ir_drop.wgsl"));
        let reduce_shader =
            gpu.cached_shader("ir_drop_reduce", include_str!("shaders/ir_reduce.wgsl"));

        let sor_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let sor_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ir_drop_pl"),
            bind_group_layouts: &[Some(&sor_bgl)],
            immediate_size: 0,
        });
        let sor_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ir_drop_pipeline"),
            layout: Some(&sor_pl),
            module: &sor_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ir_reduce_bgl"),
            entries: &[
                buf_layout(0, wgpu::BufferBindingType::Uniform),
                buf_layout(1, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(2, wgpu::BufferBindingType::Storage { read_only: true }),
                buf_layout(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ir_reduce_pl"),
            bind_group_layouts: &[Some(&reduce_bgl)],
            immediate_size: 0,
        });
        let reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ir_reduce_pipeline"),
            layout: Some(&reduce_pl),
            module: &reduce_shader,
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
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let params_red = mk_uniform(0);
        let params_black = mk_uniform(1);

        let reduce_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ir_reduce_params"),
            contents: bytemuck::bytes_of(&ReduceParamsUniform {
                count: n as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ir_voltage"),
            contents: bytemuck::cast_slice(initial_voltage),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let v_snap_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir_voltage_snap"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let g_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ir_geff"),
            contents: bytemuck::cast_slice(g_eff),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
            contents: bytemuck::cast_slice(&topo.fixed_flag),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let inj_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ir_inj"),
            contents: bytemuck::cast_slice(&topo.injection_a),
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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir_readback"),
            size: (n * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let reduce_wg = ((n as u32).div_ceil(256)).clamp(1, 1024);
        let wg_max_bytes = (reduce_wg as usize * std::mem::size_of::<f32>()) as u64;
        let wg_max_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir_wg_max"),
            size: wg_max_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let wg_max_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir_wg_max_readback"),
            size: wg_max_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mk_bg = |params_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ir_bg"),
                layout: &sor_bgl,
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

        let bg_reduce = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ir_reduce_bg"),
            layout: &reduce_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: reduce_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: v_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: v_snap_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wg_max_buf.as_entire_binding() },
            ],
        });

        Self {
            device,
            queue,
            sor_pipeline,
            reduce_pipeline,
            params_red,
            params_black,
            v_buf,
            v_snap_buf,
            g_buf,
            vent_buf,
            readback_buf,
            wg_max_buf,
            wg_max_readback_buf,
            bg_red,
            bg_black,
            bg_reduce,
            wg_x: (grid.nx as u32).div_ceil(2).div_ceil(16),
            wg_y: (grid.ny as u32).div_ceil(16),
            wg_z: grid.num_layers as u32,
            reduce_wg,
            cell_count: n,
            nx: grid.nx as u32,
            ny: grid.ny as u32,
            num_layers: grid.num_layers as u32,
            last_omega: omega,
            last_load_factor: config.load_factor,
        }
    }

    fn update_conductance(&self, g_eff: &[f32], csr: &ViaCsr) {
        self.queue
            .write_buffer(&self.g_buf, 0, bytemuck::cast_slice(g_eff));
        self.queue
            .write_buffer(&self.vent_buf, 0, bytemuck::cast_slice(&csr.entries));
    }

    fn sync_params(&mut self, grid: &SimGrid, config: &IrDropConfig) {
        let omega = effective_omega(grid, config.omega);
        if (omega - self.last_omega).abs() > 1e-7
            || (config.load_factor - self.last_load_factor).abs() > 1e-7
        {
            self.last_omega = omega;
            self.last_load_factor = config.load_factor;
            for (parity, buf) in [(0u32, &self.params_red), (1u32, &self.params_black)] {
                let u = IrParamsUniform {
                    nx: self.nx,
                    ny: self.ny,
                    num_layers: self.num_layers,
                    parity,
                    omega,
                    inv_cell_sq_dummy: 0.0,
                    load_factor: config.load_factor,
                    _pad: 0.0,
                };
                self.queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
            }
        }
    }

    fn solve(
        &mut self,
        grid: &SimGrid,
        config: &IrDropConfig,
        voltage_out: &mut [f32],
        cancel: &CancellationToken,
    ) -> Result<(u32, f32), SimError> {
        self.sync_params(grid, config);

        let byte_size = (self.cell_count * std::mem::size_of::<f32>()) as u64;
        let wg_max_bytes = (self.reduce_wg as usize * std::mem::size_of::<f32>()) as u64;

        // Time-sliced submissions keep Windows WDDM responsive & enable cancellation while
        // checking convergence strictly on GPU (<= 4 KB readback per check).
        // Snapshot `v_buf` right before the last `RESIDUAL_WINDOW` iterations of each check
        // so the convergence metric reflects local per-window drift rather than a 512-iter sum.
        const RESIDUAL_WINDOW: u32 = 16;
        let slice_iters = 128u32;
        let mut iters = 0u32;
        let mut last_residual = f32::INFINITY;

        while iters < config.max_iterations {
            cancel.check()?;
            let check_stride = if iters >= 512 { 512u32 } else { 256u32 };
            let target_iters = (iters + check_stride).min(config.max_iterations);

            while iters < target_iters {
                cancel.check()?;
                let batch = slice_iters.min(target_iters - iters);
                let is_check_slice = iters + batch >= target_iters;

                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ir_drop_batch"),
                        });

                if is_check_slice {
                    let tail = batch.min(RESIDUAL_WINDOW);
                    let lead = batch - tail;
                    if lead > 0 {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ir_drop_lead_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.sor_pipeline);
                        for _ in 0..lead {
                            pass.set_bind_group(0, &self.bg_red, &[]);
                            pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                            pass.set_bind_group(0, &self.bg_black, &[]);
                            pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                        }
                    }
                    // VRAM-to-VRAM snapshot right before the final `tail` iterations.
                    encoder.copy_buffer_to_buffer(&self.v_buf, 0, &self.v_snap_buf, 0, byte_size);
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ir_drop_tail_pass"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.sor_pipeline);
                        for _ in 0..tail {
                            pass.set_bind_group(0, &self.bg_red, &[]);
                            pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                            pass.set_bind_group(0, &self.bg_black, &[]);
                            pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                        }
                    }
                    {
                        let mut rpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ir_reduce_pass"),
                            timestamp_writes: None,
                        });
                        rpass.set_pipeline(&self.reduce_pipeline);
                        rpass.set_bind_group(0, &self.bg_reduce, &[]);
                        rpass.dispatch_workgroups(self.reduce_wg, 1, 1);
                    }
                    encoder.copy_buffer_to_buffer(
                        &self.wg_max_buf,
                        0,
                        &self.wg_max_readback_buf,
                        0,
                        wg_max_bytes,
                    );
                } else {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ir_drop_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.sor_pipeline);
                    for _ in 0..batch {
                        pass.set_bind_group(0, &self.bg_red, &[]);
                        pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                        pass.set_bind_group(0, &self.bg_black, &[]);
                        pass.dispatch_workgroups(self.wg_x, self.wg_y, self.wg_z);
                    }
                }

                self.queue.submit(Some(encoder.finish()));
                iters += batch;

                if is_check_slice {
                    let slice = self.wg_max_readback_buf.slice(..);
                    let (tx, rx) = std::sync::mpsc::channel();
                    slice.map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                    let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                    rx.recv()
                        .map_err(|_| SimError::GpuUnavailable("readback channel dropped".into()))?
                        .map_err(|e| SimError::GpuUnavailable(format!("buffer map failed: {e}")))?;

                    {
                        let data = slice.get_mapped_range().map_err(|e| {
                            SimError::GpuUnavailable(format!("get_mapped_range failed: {e}"))
                        })?;
                        let partials: &[f32] = bytemuck::cast_slice(&data);
                        last_residual = partials.iter().copied().fold(0.0f32, f32::max);
                    }
                    self.wg_max_readback_buf.unmap();
                } else {
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
            }

            if last_residual < config.convergence_tol {
                break;
            }
        }

        // Single final readback of converged voltage field.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ir_final_readback"),
            });
        encoder.copy_buffer_to_buffer(&self.v_buf, 0, &self.readback_buf, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| SimError::GpuUnavailable("final readback channel dropped".into()))?
            .map_err(|e| SimError::GpuUnavailable(format!("final buffer map failed: {e}")))?;
        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| SimError::GpuUnavailable(format!("get_mapped_range failed: {e}")))?;
            voltage_out.copy_from_slice(bytemuck::cast_slice(&data));
        }
        self.readback_buf.unmap();

        Ok((iters, last_residual))
    }
}

/// Reusable IR-drop solver session for coupled electro-thermal loops.
/// Avoids redoing BFS, shader compilation, and GPU buffer allocations on every coupling step.
pub(crate) struct IrSolverSession {
    topo: IrTopology,
    gpu: Option<GpuIrDropState>,
    cpu_u: Vec<f32>,
}

impl IrSolverSession {
    pub(crate) fn new(
        ctx: &ComputeContext,
        grid: &SimGrid,
        config: &IrDropConfig,
        initial_temp_c: Option<&[f32]>,
    ) -> Result<Self, SimError> {
        let n = grid.cell_count();
        if n == 0 {
            return Err(SimError::InvalidSetup("empty simulation grid".into()));
        }
        let topo = IrTopology::build(grid);
        let cpu_u = topo.seed_u.clone();
        let gpu = if let Some(g) = &ctx.gpu {
            let g_eff = compute_sheet_conductance(grid, initial_temp_c);
            let csr = if initial_temp_c.is_some() {
                build_via_csr(grid, initial_temp_c)
            } else {
                build_via_csr(grid, None)
            };
            Some(GpuIrDropState::new(
                g,
                grid,
                &topo,
                &topo.seed_u,
                &g_eff,
                &csr,
                config,
            ))
        } else {
            None
        };
        Ok(Self {
            topo,
            gpu,
            cpu_u,
        })
    }

    pub(crate) fn solve_step(
        &mut self,
        grid: &SimGrid,
        config: &IrDropConfig,
        temp_c: Option<&[f32]>,
        update_gpu_conductance: bool,
        cancel: &CancellationToken,
    ) -> Result<IrDropResult, SimError> {
        cancel.check()?;
        let g_eff = compute_sheet_conductance(grid, temp_c);
        let csr = build_via_csr(grid, temp_c);

        let (iterations, residual, used_gpu) = if let Some(gpu_state) = self.gpu.as_mut() {
            if update_gpu_conductance {
                gpu_state.update_conductance(&g_eff, &csr);
            }
            let (it, res) = gpu_state.solve(grid, config, &mut self.cpu_u, cancel)?;
            (it, res, true)
        } else {
            let (it, res) = solve_ir_drop_cpu(
                grid,
                config,
                &mut self.cpu_u,
                &g_eff,
                &self.topo.fixed_flag,
                &self.topo.injection_a,
                &csr,
                cancel,
            )?;
            (it, res, false)
        };

        Ok(postprocess_ir_drop(
            grid,
            &self.cpu_u,
            &g_eff,
            &self.topo.net_src_v,
            &csr,
            config.hotpath_count,
            iterations,
            residual,
            used_gpu,
        ))
    }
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

    let topo = IrTopology::build(grid);
    let g_eff = compute_sheet_conductance(grid, temp_c);
    let csr = build_via_csr(grid, temp_c);

    let mut u_pert = if let Some(init_v) = initial_voltage {
        let mut u: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                if grid.copper_mask[i] != 0 {
                    let v_ref = topo.net_src_v.get(&grid.net_id[i]).copied().unwrap_or(0.0);
                    init_v[i] - v_ref
                } else {
                    0.0
                }
            })
            .collect();
        for &(cell, val) in &grid.boundaries.dirichlet_cells {
            let ci = cell as usize;
            if ci < n {
                let v_ref = topo.net_src_v.get(&grid.net_id[ci]).copied().unwrap_or(0.0);
                u[ci] = val - v_ref;
            }
        }
        u
    } else {
        topo.seed_u.clone()
    };

    let (iterations, residual, used_gpu) = if let Some(gpu) = &ctx.gpu {
        let mut state = GpuIrDropState::new(gpu, grid, &topo, &u_pert, &g_eff, &csr, config);
        let res = state.solve(grid, config, &mut u_pert, cancel)?;
        (res.0, res.1, true)
    } else {
        let res = solve_ir_drop_cpu(
            grid,
            config,
            &mut u_pert,
            &g_eff,
            &topo.fixed_flag,
            &topo.injection_a,
            &csr,
            cancel,
        )?;
        (res.0, res.1, false)
    };

    Ok(postprocess_ir_drop(
        grid,
        &u_pert,
        &g_eff,
        &topo.net_src_v,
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
        let omega_opt = (2.0 / (1.0 + (std::f32::consts::PI / n_eff).sin())).clamp(1.75, 1.92);
        requested.max(omega_opt).clamp(1.0, 1.92)
    } else {
        requested.clamp(1.0, 1.92)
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
                        // SAFETY: Red-Black parity guarantees no thread writes to any neighbor read here.
                        let v_ro = unsafe {
                            std::slice::from_raw_parts(v_ptr as *const f32, plane * n_layers)
                        };
                        let u_old = v_ro[idx];
                        let mut residual = injection_a[idx] * load_factor;
                        let mut sum_g = 0.0f32;

                        let mut add_nb = |nb: usize| {
                            if grid.copper_mask[nb] != 0 && grid.net_id[nb] == my_net {
                                let g_n = g_eff[nb];
                                let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
                                sum_g += g_edge;
                                residual += g_edge * (v_ro[nb] - u_old);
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
                                residual += entry.g_elec * (v_ro[nb] - u_old);
                            }
                        }

                        if sum_g > 1e-30 {
                            unsafe {
                                *(v_ptr as *mut f32).add(idx) = u_old + omega * (residual / sum_g);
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
fn postprocess_ir_drop(
    grid: &SimGrid,
    u_pert: &[f32],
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

    let voltage_abs: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if grid.copper_mask[i] != 0 && grid.net_id[i] != 0 {
                let v_ref = net_src_v.get(&grid.net_id[i]).copied().unwrap_or(0.0);
                v_ref + u_pert[i]
            } else {
                0.0
            }
        })
        .collect();

    let mut voltage_drop_mv = vec![0.0f32; n];
    let mut current_a = vec![0.0f32; n];
    let mut current_density_a_mm2 = vec![0.0f32; n];
    let mut joule_power_w = vec![0.0f32; n];
    let mut power_density_mw_mm3 = vec![0.0f32; n];

    // Parallel per-row computation of ΔV, I_cell, J, Joule power, and power density via Rayon.
    // All voltage differences use perturbation `u_pert` directly to eliminate cancellation error.
    let (max_drop_mv, max_j, total_joule_w, mut element_metrics, trace_j_accum, mut candidates) =
        voltage_drop_mv
            .par_chunks_mut(nx)
            .zip(current_a.par_chunks_mut(nx))
            .zip(current_density_a_mm2.par_chunks_mut(nx))
            .zip(joule_power_w.par_chunks_mut(nx))
            .zip(power_density_mw_mm3.par_chunks_mut(nx))
            .enumerate()
            .fold(
                || {
                    (
                        0.0f32,
                        0.0f32,
                        0.0f64,
                        HashMap::<ElementId, ElementMetrics>::new(),
                        HashMap::<ElementId, (f64, u32)>::new(),
                        Vec::<(usize, f32)>::new(),
                    )
                },
                |(
                    mut l_max_drop,
                    mut l_max_j,
                    mut l_total_p,
                    mut l_metrics,
                    mut l_trace_j,
                    mut l_cands,
                ),
                 (row_global, ((((drop_row, i_row), j_row), p_row), pd_row))| {
                    let l = row_global / ny;
                    let y = row_global % ny;
                    let base = l * plane + y * nx;

                    for x in 0..nx {
                        let idx = base + x;
                        if grid.copper_mask[idx] == 0 {
                            continue;
                        }
                        let my_net = grid.net_id[idx];
                        if my_net == 0 {
                            continue;
                        }
                        let u_c = u_pert[idx];
                        let v_c = voltage_abs[idx];
                        let drop = if net_src_v.contains_key(&my_net) {
                            let d = u_c.abs() * 1000.0;
                            drop_row[x] = d;
                            l_max_drop = l_max_drop.max(d);
                            d
                        } else {
                            0.0
                        };

                        let g_c = g_eff[idx];
                        let cu_t = grid.cu_thickness_m[idx].max(1e-6);
                        let mut i_x = 0.0f32;
                        let mut i_y = 0.0f32;
                        let mut p_joule = 0.0f32;

                        let mut eval_edge = |nb: usize, is_x: bool, sign: f32| {
                            if grid.copper_mask[nb] != 0 && grid.net_id[nb] == my_net {
                                let g_n = g_eff[nb];
                                let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
                                let dv = u_c - u_pert[nb];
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
                                let dv = u_c - u_pert[nb];
                                p_joule += 0.5 * entry.g_elec * dv * dv;
                            }
                        }

                        let i_mag = (i_x * i_x + i_y * i_y).sqrt();
                        let area_mm2 = (dx * cu_t) * 1e6;
                        let j_a_mm2 = i_mag / area_mm2.max(1e-6);

                        i_row[x] = i_mag;
                        j_row[x] = j_a_mm2;
                        p_row[x] = p_joule;
                        let vol_mm3 = (dx * dx * cu_t) * 1e9;
                        pd_row[x] = (p_joule * 1000.0) / vol_mm3.max(1e-9);
                        l_max_j = l_max_j.max(j_a_mm2);
                        l_total_p += p_joule as f64;

                        if j_a_mm2 > 1.0 {
                            l_cands.push((idx, j_a_mm2));
                        }
                        if let Some(eid) = grid.owner_element[idx] {
                            let entry = l_metrics.entry(eid).or_default();
                            entry.voltage_v = Some(v_c);
                            entry.voltage_drop_mv =
                                Some(entry.voltage_drop_mv.unwrap_or(0.0).max(drop));
                            entry.current_density_a_mm2 =
                                Some(entry.current_density_a_mm2.unwrap_or(0.0).max(j_a_mm2));
                            entry.power_loss_mw =
                                Some(entry.power_loss_mw.unwrap_or(0.0) + p_joule * 1000.0);
                            if matches!(eid, ElementId::Segment(_) | ElementId::Arc(_)) {
                                let acc = l_trace_j.entry(eid).or_insert((0.0, 0));
                                acc.0 += j_a_mm2 as f64;
                                acc.1 += 1;
                            }
                        }
                    }

                    (
                        l_max_drop,
                        l_max_j,
                        l_total_p,
                        l_metrics,
                        l_trace_j,
                        l_cands,
                    )
                },
            )
            .reduce(
                || {
                    (
                        0.0f32,
                        0.0f32,
                        0.0f64,
                        HashMap::new(),
                        HashMap::new(),
                        Vec::new(),
                    )
                },
                |(d1, j1, p1, mut m1, mut tj1, mut c1), (d2, j2, p2, m2, tj2, mut c2)| {
                    for (eid, e2) in m2 {
                        let e1 = m1.entry(eid).or_default();
                        if e2.voltage_v.is_some() {
                            e1.voltage_v = e2.voltage_v;
                        }
                        if let Some(vd) = e2.voltage_drop_mv {
                            e1.voltage_drop_mv = Some(e1.voltage_drop_mv.unwrap_or(0.0).max(vd));
                        }
                        if let Some(jd) = e2.current_density_a_mm2 {
                            e1.current_density_a_mm2 =
                                Some(e1.current_density_a_mm2.unwrap_or(0.0).max(jd));
                        }
                        if let Some(pmw) = e2.power_loss_mw {
                            e1.power_loss_mw = Some(e1.power_loss_mw.unwrap_or(0.0) + pmw);
                        }
                    }
                    for (eid, (js, jc)) in tj2 {
                        let acc = tj1.entry(eid).or_insert((0.0, 0));
                        acc.0 += js;
                        acc.1 += jc;
                    }
                    c1.append(&mut c2);
                    (d1.max(d2), j1.max(j2), p1 + p2, m1, tj1, c1)
                },
            );

    // Populate per-trace / per-arc total current [A] via exact discrete KCL cross-section flux cuts
    // (invariant to trace angle, 45° staircase rasterization, and grid-width quantization),
    // falling back to `mean(J) * cross_section_mm2` only for degenerate zero-length stubs.
    let kcl_currents: Vec<(ElementId, Option<f32>)> = grid
        .trace_geometries
        .par_iter()
        .map(|tg| (tg.element_id, compute_trace_kcl_current(grid, tg, u_pert, g_eff)))
        .collect();
    for (eid, kcl_i) in kcl_currents {
        if let Some(i_val) = kcl_i {
            element_metrics.entry(eid).or_default().current_a = Some(i_val);
        }
    }
    for (eid, (j_sum, j_cnt)) in trace_j_accum {
        if j_cnt > 0
            && element_metrics.get(&eid).and_then(|m| m.current_a).is_none()
            && let Some(&area_mm2) = grid.trace_cross_section_mm2.get(&eid)
        {
            let j_avg = (j_sum / j_cnt as f64) as f32;
            element_metrics.entry(eid).or_default().current_a = Some(j_avg * area_mm2);
        }
    }
    // Populate per-via vertical current [A] from via barrel conductance * |Δu|.
    for vl in &grid.via_links {
        if vl.via_id == 0 {
            continue;
        }
        let a = vl.cell_a as usize;
        let b = vl.cell_b as usize;
        if grid.net_id[a] != 0 && grid.net_id[a] == grid.net_id[b] {
            let i_via = vl.g_elec_s * (u_pert[a] - u_pert[b]).abs();
            let entry = element_metrics.entry(ElementId::Via(vl.via_id)).or_default();
            entry.current_a = Some(entry.current_a.unwrap_or(0.0).max(i_via));
        }
    }

    // Project exact KCL trace/arc/via currents onto owned cells so `Current [A]` heatmaps and
    // probes placed on traces read the exact branch current in Amperes.
    current_a
        .par_iter_mut()
        .zip(grid.owner_element.par_iter())
        .for_each(|(dst, owner)| {
            if let Some(eid) = *owner
                && matches!(
                    eid,
                    ElementId::Segment(_) | ElementId::Arc(_) | ElementId::Via(_)
                )
                && let Some(i_val) = element_metrics.get(&eid).and_then(|m| m.current_a)
            {
                *dst = i_val;
            }
        });

    candidates.par_sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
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
        voltage_v: Arc::new(voltage_abs),
        voltage_drop_mv: Arc::new(voltage_drop_mv),
        current_a: Arc::new(current_a),
        current_density_a_mm2: Arc::new(current_density_a_mm2),
        joule_power_w,
        power_density_mw_mm3: Arc::new(power_density_mw_mm3),
        max_drop_mv,
        max_j_a_mm2: max_j,
        total_joule_power_w: total_joule_w as f32,
        hotpaths,
        element_metrics,
        iterations,
        residual,
        used_gpu,
    }
}

/// Computes exact discrete KCL branch current [A] across perpendicular cross-section cuts of a
/// trace or arc segment. By discrete Gauss's divergence theorem on the finite-volume resistor
/// network, summing `g_edge * (V_u - V_v)` over all edges crossing a cut plane is invariant to
/// trace angle (0°/45°/90°), grid-width quantization, and endpoint/pad overlaps.
fn compute_trace_kcl_current(
    grid: &SimGrid,
    tg: &crate::grid::TraceGeometry,
    voltage: &[f32],
    g_eff: &[f32],
) -> Option<f32> {
    if tg.net_id == 0 || tg.layer_idx >= grid.num_layers {
        return None;
    }
    let dx_seg = tg.end_mm[0] - tg.start_mm[0];
    let dy_seg = tg.end_mm[1] - tg.start_mm[1];
    let len = dx_seg.hypot(dy_seg);
    if len < 1e-4 {
        return None;
    }

    let tx = dx_seg / len;
    let ty = dy_seg / len;
    let nx_n = -ty;
    let ny_n = tx;
    let cell = grid.cell_size_mm;
    let half_w = 0.5 * tg.width_mm.max(cell * 1.1) + 0.85 * cell;
    let r_box = half_w + cell;
    let plane = grid.nx * grid.ny;
    let layer_base = tg.layer_idx * plane;

    let fracs: &[f32] = if len >= 3.0 * cell {
        &[0.25, 0.50, 0.75]
    } else {
        &[0.50]
    };

    let mut cut_values = Vec::with_capacity(fracs.len());
    for &frac in fracs {
        let px = tg.start_mm[0] + frac * dx_seg;
        let py = tg.start_mm[1] + frac * dy_seg;

        let ix0 = ((px - r_box - grid.origin_mm[0]) / cell)
            .floor()
            .max(0.0) as usize;
        let ix1 = ((px + r_box - grid.origin_mm[0]) / cell)
            .ceil()
            .min(grid.nx.saturating_sub(1) as f32) as usize;
        let iy0 = ((py - r_box - grid.origin_mm[1]) / cell)
            .floor()
            .max(0.0) as usize;
        let iy1 = ((py + r_box - grid.origin_mm[1]) / cell)
            .ceil()
            .min(grid.ny.saturating_sub(1) as f32) as usize;

        if ix0 > ix1 || iy0 > iy1 {
            continue;
        }

        let mut flux_a = 0.0f64;
        let mut crossed = 0u32;

        for y in iy0..=iy1 {
            let cy_u = grid.origin_mm[1] + (y as f32 + 0.5) * cell;
            let row = layer_base + y * grid.nx;
            for x in ix0..=ix1 {
                let u = row + x;
                if grid.copper_mask[u] == 0 || grid.net_id[u] != tg.net_id {
                    continue;
                }
                let cx_u = grid.origin_mm[0] + (x as f32 + 0.5) * cell;
                let s_u = (cx_u - px) * tx + (cy_u - py) * ty;
                let g_u = g_eff[u];
                let v_u = voltage[u];

                // Visit +X and +Y edges only so each undirected grid edge is counted at most once.
                let neighbors = [
                    (x + 1 < grid.nx).then_some((u + 1, cx_u + cell, cy_u)),
                    (y + 1 < grid.ny).then_some((u + grid.nx, cx_u, cy_u + cell)),
                ];
                for nb in neighbors.into_iter().flatten() {
                    let (v, cx_v, cy_v) = nb;
                    if grid.copper_mask[v] == 0 || grid.net_id[v] != tg.net_id {
                        continue;
                    }
                    let s_v = (cx_v - px) * tx + (cy_v - py) * ty;
                    let dir_sign = if s_u < 0.0 && s_v >= 0.0 {
                        1.0f64
                    } else if s_v < 0.0 && s_u >= 0.0 {
                        -1.0f64
                    } else {
                        continue;
                    };
                    let mx = 0.5 * (cx_u + cx_v) - px;
                    let my = 0.5 * (cy_u + cy_v) - py;
                    let perp = (mx * nx_n + my * ny_n).abs();
                    if perp > half_w {
                        continue;
                    }
                    let g_v = g_eff[v];
                    let g_edge = (2.0 * g_u * g_v) / (g_u + g_v + 1e-30);
                    let i_edge = (g_edge * (v_u - voltage[v])) as f64;
                    flux_a += dir_sign * i_edge;
                    crossed += 1;
                }
            }
        }

        if crossed > 0 {
            cut_values.push(flux_a.abs() as f32);
        }
    }

    if cut_values.is_empty() {
        return None;
    }
    cut_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = cut_values.len() / 2;
    if cut_values.len().is_multiple_of(2) {
        Some(0.5 * (cut_values[mid - 1] + cut_values[mid]))
    } else {
        Some(cut_values[mid])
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
