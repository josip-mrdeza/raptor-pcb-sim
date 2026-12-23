use crate::SimError;
use crate::backend::{ComputeContext, VramBudget};
use crate::gpu_raster::rasterize_layers_gpu;
use pcb_core::{CancellationToken, ElementId, MaterialLibrary, PcbProject};
use rayon::prelude::*;

/// Sparse vertical link representing a plated copper via barrel connecting two copper layers.
#[derive(Debug, Clone, Copy)]
pub struct ViaLink {
    /// Source cell index in flat `[layer][y][x]` array.
    pub cell_a: u32,
    /// Destination cell index in flat `[layer][y][x]` array.
    pub cell_b: u32,
    /// Electrical conductance [S] at 20 °C.
    pub g_elec_s: f32,
    /// Thermal conductance [W/K].
    pub g_therm_wk: f32,
    pub via_id: u32,
}

/// Compact trace/arc geometry retained on `SimGrid` for exact discrete KCL cross-section flux cuts.
#[derive(Debug, Clone, Copy)]
pub struct TraceGeometry {
    pub element_id: ElementId,
    pub layer_idx: usize,
    pub net_id: u32,
    pub start_mm: [f32; 2],
    pub end_mm: [f32; 2],
    pub width_mm: f32,
}

#[derive(Debug, Clone, Default)]
pub struct BoundaryNodeLists {
    /// `(cell_idx, voltage_v)` Dirichlet voltage anchors.
    pub dirichlet_cells: Vec<(u32, f32)>,
    /// `(cell_idx, current_a, net_id, load_idx)` Neumann current injections (negative = sink).
    pub current_injections: Vec<(u32, f32, u32, usize)>,
    /// Per-cell component TDP power injection [W].
    pub component_power_w: Vec<f32>,
}

/// 2.5D multi-layer structured PCB simulation grid (`[layer * nx * ny + y * nx + x]`).
#[derive(Debug, Clone)]
pub struct SimGrid {
    pub nx: usize,
    pub ny: usize,
    pub num_layers: usize,
    pub origin_mm: [f32; 2],
    pub cell_size_mm: f32,
    pub cell_size_m: f32,
    /// Z center height [mm] of each copper layer (ordered top-to-bottom: 0 = F.Cu).
    pub layer_z_mm: Vec<f32>,
    pub layer_names: Vec<String>,
    /// Effective dielectric thickness [m] between copper layer `l` and `l+1`.
    pub dz_m: Vec<f32>,
    /// Per-cell copper presence (`1` = copper, `0` = dielectric/empty).
    pub copper_mask: Vec<u8>,
    /// Per-cell net ID (`0` = unassigned/dielectric).
    pub net_id: Vec<u32>,
    /// Per-cell copper thickness [m] (`0` where non-copper).
    pub cu_thickness_m: Vec<f32>,
    /// Owning CAD element for direct click-back & hotpath attribution.
    pub owner_element: Vec<Option<ElementId>>,
    /// Per-layer dielectric background thickness [m] assigned to thermal mass & FR-4 conduction.
    pub layer_fr4_thickness_m: Vec<f32>,
    pub via_links: Vec<ViaLink>,
    /// Effective cross-sectional area [mm²] (`max(width_mm, 1.1*cell_mm) * cu_t_mm`) for traces & arcs.
    pub trace_cross_section_mm2: std::collections::HashMap<ElementId, f32>,
    /// Trace & arc centerlines for exact discrete KCL cross-section flux integration (`I_trace [A]`).
    pub trace_geometries: Vec<TraceGeometry>,
    /// Lookup mapping physical pad ID -> owning footprint ID for component thermal aggregation.
    pub pad_to_footprint: std::collections::HashMap<u32, u32>,
    /// `(footprint_id, center_cell_idx)` pairs for non-DNP footprints inside grid bounds.
    pub footprint_center_cell: Vec<(u32, usize)>,
    pub boundaries: BoundaryNodeLists,
    pub warnings: Vec<String>,
    /// Base copper conductivity at 20 °C [S/m].
    pub sigma_cu_20: f32,
    /// Copper temperature coefficient of resistance [1/K].
    pub alpha_cu: f32,
    /// Base copper thermal conductivity [W/(m·K)].
    pub k_cu: f32,
    pub rho_cp_cu: f32,
    pub k_fr4_xy: f32,
    pub k_fr4_z: f32,
    pub rho_cp_fr4: f32,
}

impl SimGrid {
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.nx * self.ny * self.num_layers
    }

    #[inline]
    pub fn idx(&self, layer: usize, x: usize, y: usize) -> usize {
        layer * self.nx * self.ny + y * self.nx + x
    }

    #[inline]
    pub fn cell_center_mm(&self, layer: usize, x: usize, y: usize) -> [f32; 3] {
        [
            self.origin_mm[0] + (x as f32 + 0.5) * self.cell_size_mm,
            self.origin_mm[1] + (y as f32 + 0.5) * self.cell_size_mm,
            self.layer_z_mm[layer],
        ]
    }

    /// Builds a 2.5D multi-layer grid from `project` with automatic VRAM budget guard (CPU rasterizer).
    pub fn build(
        project: &PcbProject,
        materials: &MaterialLibrary,
        requested_cell_mm: f32,
        vram_budget: VramBudget,
        cancel: &CancellationToken,
    ) -> Result<Self, SimError> {
        Self::build_with_context(None, project, materials, requested_cell_mm, vram_budget, cancel)
    }

    /// Builds a 2.5D multi-layer grid using GPU hardware rasterization when `ctx` provides
    /// an active `wgpu` device, automatically falling back to the scanline CPU rasterizer.
    pub fn build_with_context(
        ctx: Option<&ComputeContext>,
        project: &PcbProject,
        materials: &MaterialLibrary,
        requested_cell_mm: f32,
        vram_budget: VramBudget,
        cancel: &CancellationToken,
    ) -> Result<Self, SimError> {
        cancel.check()?;
        let (min_xy, max_xy) = project.board_bounds_mm();
        let width_mm = (max_xy[0] - min_xy[0]).max(1.0);
        let height_mm = (max_xy[1] - min_xy[1]).max(1.0);

        let copper_layers = project.stackup.copper_layers();
        let num_layers = copper_layers.len().max(1);
        let mut warnings = Vec::new();

        let mut cell_mm = requested_cell_mm.clamp(0.05, 5.0);
        let mut nx = (width_mm / cell_mm).ceil().max(4.0) as usize;
        let mut ny = (height_mm / cell_mm).ceil().max(4.0) as usize;

        // Auto-coarsen if grid would exceed VRAM budget (or sane cap for responsive UI).
        while vram_budget.check(nx, ny, num_layers).is_err() || nx * ny * num_layers > 8_000_000 {
            if cell_mm >= 5.0 {
                return Err(SimError::VramExceeded {
                    estimated_mb: VramBudget::estimate_bytes(nx, ny, num_layers) as f64
                        / (1024.0 * 1024.0),
                    budget_mb: vram_budget.budget_bytes as f64 / (1024.0 * 1024.0),
                });
            }
            cell_mm *= 1.4;
            nx = (width_mm / cell_mm).ceil().max(4.0) as usize;
            ny = (height_mm / cell_mm).ceil().max(4.0) as usize;
        }
        if (cell_mm - requested_cell_mm).abs() > 0.01 {
            warnings.push(format!(
                "Grid coarsened from {requested_cell_mm:.2} mm to {cell_mm:.2} mm ({nx}×{ny}×{num_layers}) to fit VRAM budget."
            ));
        }

        let cu = materials.copper();
        let fr4 = materials.dielectric("fr4");

        let layer_z_mm: Vec<f32> = if copper_layers.is_empty() {
            vec![project.stackup.total_thickness_mm * 0.5]
        } else {
            copper_layers
                .iter()
                .map(|l| 0.5 * (l.z_bottom_mm + l.z_top_mm))
                .collect()
        };
        let layer_names: Vec<String> = if copper_layers.is_empty() {
            vec!["F.Cu".to_string()]
        } else {
            copper_layers.iter().map(|l| l.name.clone()).collect()
        };
        let layer_cu_t_m: Vec<f32> = if copper_layers.is_empty() {
            vec![0.035e-3]
        } else {
            copper_layers
                .iter()
                .map(|l| l.thickness_mm.max(0.01) * 1e-3)
                .collect()
        };

        let mut dz_m = Vec::with_capacity(num_layers.saturating_sub(1));
        for l in 0..num_layers.saturating_sub(1) {
            dz_m.push(((layer_z_mm[l] - layer_z_mm[l + 1]).abs().max(0.05)) * 1e-3);
        }
        let total_t_m = project.stackup.total_thickness_mm.max(0.4) * 1e-3;
        let layer_fr4_thickness_m = vec![total_t_m / num_layers as f32; num_layers];

        let total_cells = nx * ny * num_layers;
        let plane_size = nx * ny;
        let layer_idx_of = |name: &str| -> Option<usize> {
            layer_names.iter().position(|n| n == name)
        };

        // Try GPU hardware rasterization first; fall back to scanline CPU rasterizer.
        let gpu_layers = if let Some(gpu) = ctx.and_then(|c| c.gpu.as_ref()) {
            match rasterize_layers_gpu(
                gpu,
                project,
                &layer_names,
                &layer_cu_t_m,
                min_xy,
                cell_mm,
                nx,
                ny,
                cancel,
            ) {
                Ok(layers) => layers,
                Err(SimError::Cancelled) => return Err(SimError::Cancelled),
                Err(e) => {
                    tracing::warn!("GPU rasterization failed ({e}); falling back to CPU rasterizer");
                    None
                }
            }
        } else {
            None
        };

        let (copper_mask, net_id, cu_thickness_m, owner_element) = if let Some(gl) = gpu_layers {
            (gl.copper_mask, gl.net_id, gl.cu_thickness_m, gl.owner_element)
        } else {
            let mut copper_mask = vec![0u8; total_cells];
            let mut net_id = vec![0u32; total_cells];
            let mut cu_thickness_m = vec![0.0f32; total_cells];
            let mut owner_element = vec![None; total_cells];

            // Rasterize layers in parallel on CPU.
            let per_layer: Result<Vec<_>, SimError> = (0..num_layers)
                .into_par_iter()
                .map(|l| {
                    cancel.check()?;
                    let lname = &layer_names[l];
                    let cu_t = layer_cu_t_m[l];
                    let mut mask = vec![0u8; plane_size];
                    let mut nets = vec![0u32; plane_size];
                    let mut thick = vec![0.0f32; plane_size];
                    let mut owners = vec![None; plane_size];

                    // 1. Zones (scanline polygon fill)
                    for zone in &project.zones {
                        if zone.is_keepout || &zone.layer_name != lname {
                            continue;
                        }
                        let polys = if !zone.filled_polygons.is_empty() {
                            &zone.filled_polygons
                        } else if zone.outline.len() >= 3 {
                            std::slice::from_ref(&zone.outline)
                        } else {
                            continue;
                        };
                        for poly in polys {
                            rasterize_polygon(
                                poly,
                                min_xy,
                                cell_mm,
                                nx,
                                ny,
                                zone.net_id,
                                cu_t,
                                ElementId::Zone(zone.id),
                                &mut mask,
                                &mut nets,
                                &mut thick,
                                &mut owners,
                            );
                        }
                    }

                    // 2. Segments (always overwrite zone fill so narrow traces preserve exact ownership)
                    for seg in &project.segments {
                        if &seg.layer_name != lname {
                            continue;
                        }
                        rasterize_capsule(
                            seg.start_mm,
                            seg.end_mm,
                            seg.width_mm,
                            min_xy,
                            cell_mm,
                            nx,
                            ny,
                            seg.net_id,
                            cu_t,
                            ElementId::Segment(seg.id),
                            &mut mask,
                            &mut nets,
                            &mut thick,
                            &mut owners,
                        );
                    }

                    // 2b. Trace arcs (discretized into 16 sub-capsules preserving exact ownership)
                    for arc in &project.arcs {
                        if &arc.layer_name != lname {
                            continue;
                        }
                        let pts = discretize_arc_3pt(arc.start_mm, arc.mid_mm, arc.end_mm, 16);
                        for w in pts.windows(2) {
                            rasterize_capsule(
                                w[0],
                                w[1],
                                arc.width_mm,
                                min_xy,
                                cell_mm,
                                nx,
                                ny,
                                arc.net_id,
                                cu_t,
                                ElementId::Arc(arc.id),
                                &mut mask,
                                &mut nets,
                                &mut thick,
                                &mut owners,
                            );
                        }
                    }

                    // 3. Pads (honoring rotation_deg and Circle/Oval shapes)
                    for pad in &project.pads {
                        let on_layer = pad.layers.iter().any(|pl| pl == "*.Cu" || pl == lname);
                        if !on_layer || pad.kind == pcb_core::PadKind::NpThruHole {
                            continue;
                        }
                        rasterize_pad(
                            pad.pos_mm,
                            pad.size_mm,
                            pad.rotation_deg,
                            pad.shape,
                            min_xy,
                            cell_mm,
                            nx,
                            ny,
                            pad.net_id,
                            cu_t,
                            ElementId::Pad(pad.id),
                            &mut mask,
                            &mut nets,
                            &mut thick,
                            &mut owners,
                        );
                    }

                    // 4. Vias (ensure annular ring is copper on spanned layers)
                    for via in &project.vias {
                        let la = layer_idx_of(&via.start_layer).unwrap_or(0);
                        let lb = layer_idx_of(&via.end_layer).unwrap_or(num_layers - 1);
                        let (lo, hi) = (la.min(lb), la.max(lb));
                        if l >= lo && l <= hi {
                            rasterize_capsule(
                                via.pos_mm,
                                via.pos_mm,
                                via.size_mm.max(cell_mm * 0.9),
                                min_xy,
                                cell_mm,
                                nx,
                                ny,
                                via.net_id,
                                cu_t,
                                ElementId::Via(via.id),
                                &mut mask,
                                &mut nets,
                                &mut thick,
                                &mut owners,
                            );
                        }
                    }

                    Ok((l, mask, nets, thick, owners))
                })
                .collect();

            for (l, mask, nets, thick, owners) in per_layer? {
                let start = l * plane_size;
                copper_mask[start..start + plane_size].copy_from_slice(&mask);
                net_id[start..start + plane_size].copy_from_slice(&nets);
                cu_thickness_m[start..start + plane_size].copy_from_slice(&thick);
                owner_element[start..start + plane_size].copy_from_slice(&owners);
            }
            (copper_mask, net_id, cu_thickness_m, owner_element)
        };

        // Build vertical via links (hollow plated barrel conductance between adjacent layers on same net).
        let mut via_links = Vec::new();
        for via in &project.vias {
            let cx = ((via.pos_mm[0] - min_xy[0]) / cell_mm).floor() as isize;
            let cy = ((via.pos_mm[1] - min_xy[1]) / cell_mm).floor() as isize;
            if cx < 0 || cy < 0 || cx >= nx as isize || cy >= ny as isize {
                continue;
            }
            let (ux, uy) = (cx as usize, cy as usize);
            let la = layer_idx_of(&via.start_layer).unwrap_or(0);
            let lb = layer_idx_of(&via.end_layer).unwrap_or(num_layers - 1);
            let (lo, hi) = (la.min(lb), la.max(lb));

            let d_drill = (via.drill_mm.max(0.1)) * 1e-3;
            let t_plate = (via.plating_thickness_mm.max(0.015)) * 1e-3;
            let area_barrel = std::f64::consts::PI * (d_drill * t_plate + t_plate * t_plate) as f64;
            let max_area = std::f64::consts::FRAC_PI_4 * (d_drill * d_drill) as f64;
            let eff_area = area_barrel.min(max_area.max(area_barrel));

            for (l, &dz_val) in dz_m.iter().enumerate().take(hi).skip(lo) {
                let dz = dz_val as f64;
                let a = (l * plane_size + uy * nx + ux) as u32;
                let b = ((l + 1) * plane_size + uy * nx + ux) as u32;
                let g_elec = (cu.electrical_conductivity_s_m * eff_area / dz) as f32;
                let g_therm = (cu.thermal_k_z * eff_area / dz) as f32;
                via_links.push(ViaLink {
                    cell_a: a,
                    cell_b: b,
                    g_elec_s: g_elec,
                    g_therm_wk: g_therm,
                    via_id: via.id,
                });
            }
        }

        // Thru-hole pads also act as conductive barrels connecting all spanned copper layers!
        for pad in &project.pads {
            if pad.kind != pcb_core::PadKind::ThruHole {
                continue;
            }
            let cx = ((pad.pos_mm[0] - min_xy[0]) / cell_mm).floor() as isize;
            let cy = ((pad.pos_mm[1] - min_xy[1]) / cell_mm).floor() as isize;
            if cx < 0 || cy < 0 || cx >= nx as isize || cy >= ny as isize {
                continue;
            }
            let (ux, uy) = (cx as usize, cy as usize);
            let d_drill = pad.drill_mm.unwrap_or(0.8).max(0.2) * 1e-3;
            let t_plate = 0.030e-3;
            let eff_area = std::f64::consts::PI * (d_drill * t_plate + t_plate * t_plate) as f64;
            for (l, &dz_val) in dz_m.iter().enumerate().take(num_layers.saturating_sub(1)) {
                let dz = dz_val as f64;
                let a = (l * plane_size + uy * nx + ux) as u32;
                let b = ((l + 1) * plane_size + uy * nx + ux) as u32;
                via_links.push(ViaLink {
                    cell_a: a,
                    cell_b: b,
                    g_elec_s: (cu.electrical_conductivity_s_m * eff_area / dz) as f32,
                    g_therm_wk: (cu.thermal_k_z * eff_area / dz) as f32,
                    via_id: 0,
                });
            }
        }

        // Precompute effective trace/arc cross-sectional areas [mm²] and centerlines for exact KCL current [A].
        let mut trace_cross_section_mm2 =
            std::collections::HashMap::with_capacity(project.segments.len() + project.arcs.len());
        let mut trace_geometries = Vec::with_capacity(project.segments.len() + project.arcs.len());
        let layer_cu_mm = |lname: &str| -> f32 {
            project
                .stackup
                .copper_layer_by_name(lname)
                .map(|cl| cl.thickness_mm.max(0.015))
                .unwrap_or(0.035)
        };
        for seg in &project.segments {
            let w_eff = seg.width_mm.max(cell_mm * 1.1);
            let eid = ElementId::Segment(seg.id);
            trace_cross_section_mm2.insert(eid, w_eff * layer_cu_mm(&seg.layer_name));
            if let Some(l_idx) = layer_idx_of(&seg.layer_name) {
                trace_geometries.push(TraceGeometry {
                    element_id: eid,
                    layer_idx: l_idx,
                    net_id: seg.net_id,
                    start_mm: seg.start_mm,
                    end_mm: seg.end_mm,
                    width_mm: seg.width_mm,
                });
            }
        }
        for arc in &project.arcs {
            let w_eff = arc.width_mm.max(cell_mm * 1.1);
            let eid = ElementId::Arc(arc.id);
            trace_cross_section_mm2.insert(eid, w_eff * layer_cu_mm(&arc.layer_name));
            if let Some(l_idx) = layer_idx_of(&arc.layer_name) {
                let pts = discretize_arc_3pt(arc.start_mm, arc.mid_mm, arc.end_mm, 8);
                let (s_pt, e_pt) = if pts.len() >= 6 {
                    (pts[3], pts[5])
                } else {
                    (arc.start_mm, arc.end_mm)
                };
                trace_geometries.push(TraceGeometry {
                    element_id: eid,
                    layer_idx: l_idx,
                    net_id: arc.net_id,
                    start_mm: s_pt,
                    end_mm: e_pt,
                    width_mm: arc.width_mm,
                });
            }
        }

        let pad_to_footprint: std::collections::HashMap<u32, u32> = project
            .pads
            .iter()
            .map(|p| (p.id, p.footprint_id))
            .collect();
        let plane_size_fp = nx * ny;
        let footprint_center_cell: Vec<(u32, usize)> = project
            .footprints
            .iter()
            .filter(|fp| !fp.dnp)
            .filter_map(|fp| {
                let cx = ((fp.pos_mm[0] - min_xy[0]) / cell_mm).floor() as isize;
                let cy = ((fp.pos_mm[1] - min_xy[1]) / cell_mm).floor() as isize;
                if cx >= 0 && cy >= 0 && cx < nx as isize && cy < ny as isize {
                    let l = layer_names
                        .iter()
                        .position(|n| n == &fp.layer_name)
                        .unwrap_or(0);
                    Some((fp.id, l * plane_size_fp + cy as usize * nx + cx as usize))
                } else {
                    None
                }
            })
            .collect();

        let mut grid = Self {
            nx,
            ny,
            num_layers,
            origin_mm: min_xy,
            cell_size_mm: cell_mm,
            cell_size_m: cell_mm * 1e-3,
            layer_z_mm,
            layer_names,
            dz_m,
            copper_mask,
            net_id,
            cu_thickness_m,
            owner_element,
            layer_fr4_thickness_m,
            via_links,
            trace_cross_section_mm2,
            trace_geometries,
            pad_to_footprint,
            footprint_center_cell,
            boundaries: BoundaryNodeLists::default(),
            warnings,
            sigma_cu_20: cu.electrical_conductivity_s_m as f32,
            alpha_cu: cu.temp_coeff_per_k as f32,
            k_cu: cu.thermal_k_xy as f32,
            rho_cp_cu: (cu.density_kg_m3 * cu.specific_heat_j_kgk) as f32,
            k_fr4_xy: fr4.thermal_k_xy as f32,
            k_fr4_z: fr4.thermal_k_z as f32,
            rho_cp_fr4: (fr4.density_kg_m3 * fr4.specific_heat_j_kgk) as f32,
        };
        grid.remap_boundaries(project);
        Ok(grid)
    }

    /// Returns all rasterized same-net copper cell indices covered by `pad` (falling back to
    /// the pad center cell if the pad is smaller than one grid cell).
    pub fn find_pad_cells(&self, pad: &pcb_core::Pad) -> Vec<u32> {
        let nx = self.nx;
        let ny = self.ny;
        let plane_size = nx * ny;
        let min_xy = self.origin_mm;
        let cell_mm = self.cell_size_mm;
        let l = pad
            .layers
            .iter()
            .find_map(|ln| self.layer_names.iter().position(|n| n == ln))
            .unwrap_or(0);
        let hx = (pad.size_mm[0] * 0.5).max(cell_mm * 0.5);
        let hy = (pad.size_mm[1] * 0.5).max(cell_mm * 0.5);
        let (sr, cr) = (-pad.rotation_deg).to_radians().sin_cos();
        let extent = hx.max(hy);
        let ix0 = ((pad.pos_mm[0] - extent - min_xy[0]) / cell_mm)
            .floor()
            .max(0.0) as usize;
        let ix1 = ((pad.pos_mm[0] + extent - min_xy[0]) / cell_mm)
            .ceil()
            .min((nx - 1) as f32) as usize;
        let iy0 = ((pad.pos_mm[1] - extent - min_xy[1]) / cell_mm)
            .floor()
            .max(0.0) as usize;
        let iy1 = ((pad.pos_mm[1] + extent - min_xy[1]) / cell_mm)
            .ceil()
            .min((ny - 1) as f32) as usize;
        let is_round = matches!(
            pad.shape,
            pcb_core::PadShape::Circle | pcb_core::PadShape::Oval
        );
        let mut cells = Vec::new();
        for iy in iy0..=iy1 {
            let py = min_xy[1] + (iy as f32 + 0.5) * cell_mm;
            let dy = py - pad.pos_mm[1];
            for ix in ix0..=ix1 {
                let px = min_xy[0] + (ix as f32 + 0.5) * cell_mm;
                let dx = px - pad.pos_mm[0];
                let lx = dx * cr - dy * sr;
                let ly = dx * sr + dy * cr;
                let inside = if is_round {
                    (lx / hx.max(1e-4)).powi(2) + (ly / hy.max(1e-4)).powi(2) <= 1.0
                } else {
                    lx.abs() <= hx && ly.abs() <= hy
                };
                if inside {
                    let idx = l * plane_size + iy * nx + ix;
                    if self.copper_mask[idx] != 0
                        && (pad.net_id == 0 || self.net_id[idx] == pad.net_id)
                    {
                        cells.push(idx as u32);
                    }
                }
            }
        }
        if cells.is_empty() {
            let cx = ((pad.pos_mm[0] - min_xy[0]) / cell_mm).floor() as isize;
            let cy = ((pad.pos_mm[1] - min_xy[1]) / cell_mm).floor() as isize;
            if cx >= 0 && cy >= 0 && cx < nx as isize && cy < ny as isize {
                cells.push((l * plane_size + cy as usize * nx + cx as usize) as u32);
            }
        }
        cells
    }

    /// Re-maps voltage sources, current loads/sinks, and component TDP onto an existing
    /// rasterized `SimGrid` without re-rasterizing PCB copper geometry.
    pub fn remap_boundaries(&mut self, project: &PcbProject) {
        let total_cells = self.cell_count();
        let plane_size = self.nx * self.ny;
        let nx = self.nx;
        let ny = self.ny;
        let min_xy = self.origin_mm;
        let cell_mm = self.cell_size_mm;

        let mut boundaries = BoundaryNodeLists {
            component_power_w: vec![0.0; total_cells],
            ..Default::default()
        };

        // Strip previous boundary-conflict warnings while preserving rasterization/coarsening warnings.
        self.warnings
            .retain(|w| !w.starts_with("Conflicting voltage sources on net "));

        let layer_idx_of = |name: &str| -> Option<usize> {
            self.layer_names.iter().position(|n| n == name)
        };

        let find_pad_cells = |pad_id: u32| -> Vec<u32> {
            project
                .pads
                .iter()
                .find(|p| p.id == pad_id)
                .map(|p| self.find_pad_cells(p))
                .unwrap_or_default()
        };

        let mut seen_net_voltage: std::collections::HashMap<u32, (f32, String)> =
            std::collections::HashMap::new();
        let mut conflict_warnings: Vec<String> = Vec::new();
        for vs in &project.boundary_conditions.voltage_sources {
            if !vs.enabled {
                continue;
            }
            if vs.net_id != 0 {
                if let Some((prev_v, prev_name)) = seen_net_voltage.get(&vs.net_id) {
                    if (prev_v - vs.voltage_v).abs() > 1e-3 {
                        conflict_warnings.push(format!(
                            "Conflicting voltage sources on net '{}' (#{}): '{}' ({:.2} V) vs '{}' ({:.2} V) — causes a direct copper short.",
                            project.net_name(vs.net_id),
                            vs.net_id,
                            prev_name,
                            prev_v,
                            vs.name,
                            vs.voltage_v
                        ));
                    }
                } else {
                    seen_net_voltage.insert(vs.net_id, (vs.voltage_v, vs.name.clone()));
                }
            }
            let cells = vs.pad_id.map(find_pad_cells).unwrap_or_default();
            if !cells.is_empty() {
                for c in cells {
                    boundaries.dirichlet_cells.push((c, vs.voltage_v));
                }
            } else if let Some(c) = (0..total_cells)
                .find(|&i| self.copper_mask[i] != 0 && self.net_id[i] == vs.net_id)
                .map(|i| i as u32)
            {
                boundaries.dirichlet_cells.push((c, vs.voltage_v));
            }
        }

        for (load_idx, ld) in project.boundary_conditions.current_loads.iter().enumerate() {
            if !ld.enabled {
                continue;
            }
            let total_i = if ld.is_source {
                ld.current_a
            } else {
                -ld.current_a
            };
            if let Some(pid) = ld.pad_id {
                let cells = find_pad_cells(pid);
                if !cells.is_empty() {
                    let per_cell = total_i / cells.len() as f32;
                    for c in cells {
                        boundaries
                            .current_injections
                            .push((c, per_cell, ld.net_id, load_idx));
                    }
                }
            }
            if let Some(ret_pid) = ld.return_pad_id {
                let ret_net = project
                    .pads
                    .iter()
                    .find(|p| p.id == ret_pid)
                    .map(|p| p.net_id)
                    .unwrap_or(0);
                let ret_cells = find_pad_cells(ret_pid);
                if !ret_cells.is_empty() {
                    let per_cell = -total_i / ret_cells.len() as f32;
                    for c in ret_cells {
                        boundaries
                            .current_injections
                            .push((c, per_cell, ret_net, load_idx));
                    }
                }
            }
        }
        self.warnings.extend(conflict_warnings);

        for fp in &project.footprints {
            if fp.power_dissipation_w <= 1e-6 || fp.dnp {
                continue;
            }
            let l = layer_idx_of(&fp.layer_name).unwrap_or(0);
            let (hx, hy) = fp
                .courtyard_local_mm
                .map(|(mn, mx)| (0.38 * (mx[0] - mn[0]).max(1.0), 0.38 * (mx[1] - mn[1]).max(1.0)))
                .unwrap_or((1.5, 1.5));
            let x0 = ((fp.pos_mm[0] - hx - min_xy[0]) / cell_mm).floor().max(0.0) as usize;
            let x1 = ((fp.pos_mm[0] + hx - min_xy[0]) / cell_mm).ceil().min((nx - 1) as f32) as usize;
            let y0 = ((fp.pos_mm[1] - hy - min_xy[1]) / cell_mm).floor().max(0.0) as usize;
            let y1 = ((fp.pos_mm[1] + hy - min_xy[1]) / cell_mm).ceil().min((ny - 1) as f32) as usize;
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)).max(1) as f32;
            let p_per_cell = fp.power_dissipation_w / count;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let idx = l * plane_size + y * nx + x;
                    boundaries.component_power_w[idx] += p_per_cell;
                }
            }
        }

        self.boundaries = boundaries;
    }

    /// Deterministic hash of all copper/stackup geometry + grid discretization inputs
    /// (excluding boundary conditions & component TDP so cached grids can be reused via `remap_boundaries`).
    pub fn geometry_fingerprint(project: &PcbProject, cell_size_mm: f32, budget_bytes: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        project.name.hash(&mut h);
        cell_size_mm.to_bits().hash(&mut h);
        budget_bytes.hash(&mut h);
        project.stackup.total_thickness_mm.to_bits().hash(&mut h);
        for l in &project.stackup.layers {
            l.name.hash(&mut h);
            l.thickness_mm.to_bits().hash(&mut h);
        }
        project.outline.outer.len().hash(&mut h);
        for p in &project.outline.outer {
            p[0].to_bits().hash(&mut h);
            p[1].to_bits().hash(&mut h);
        }
        project.segments.len().hash(&mut h);
        for s in &project.segments {
            s.id.hash(&mut h);
            s.net_id.hash(&mut h);
            s.layer_name.hash(&mut h);
            s.start_mm[0].to_bits().hash(&mut h);
            s.start_mm[1].to_bits().hash(&mut h);
            s.end_mm[0].to_bits().hash(&mut h);
            s.end_mm[1].to_bits().hash(&mut h);
            s.width_mm.to_bits().hash(&mut h);
        }
        project.arcs.len().hash(&mut h);
        for a in &project.arcs {
            a.id.hash(&mut h);
            a.net_id.hash(&mut h);
            a.layer_name.hash(&mut h);
            a.width_mm.to_bits().hash(&mut h);
        }
        project.vias.len().hash(&mut h);
        for v in &project.vias {
            v.id.hash(&mut h);
            v.net_id.hash(&mut h);
            v.pos_mm[0].to_bits().hash(&mut h);
            v.pos_mm[1].to_bits().hash(&mut h);
            v.size_mm.to_bits().hash(&mut h);
            v.drill_mm.to_bits().hash(&mut h);
        }
        project.pads.len().hash(&mut h);
        for p in &project.pads {
            p.id.hash(&mut h);
            p.net_id.hash(&mut h);
            p.pos_mm[0].to_bits().hash(&mut h);
            p.pos_mm[1].to_bits().hash(&mut h);
            p.size_mm[0].to_bits().hash(&mut h);
            p.size_mm[1].to_bits().hash(&mut h);
        }
        project.zones.len().hash(&mut h);
        for z in &project.zones {
            z.id.hash(&mut h);
            z.net_id.hash(&mut h);
            z.layer_name.hash(&mut h);
            z.is_keepout.hash(&mut h);
            z.filled_polygons.len().hash(&mut h);
        }
        h.finish()
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_capsule(
    a: [f32; 2],
    b: [f32; 2],
    width_mm: f32,
    origin: [f32; 2],
    cell_mm: f32,
    nx: usize,
    ny: usize,
    net: u32,
    cu_t: f32,
    owner: ElementId,
    mask: &mut [u8],
    nets: &mut [u32],
    thick: &mut [f32],
    owners: &mut [Option<ElementId>],
) {
    // Ensure thin traces are always at least ~0.55 cell half-width so rasterized connectivity never breaks.
    let r = (width_mm * 0.5).max(cell_mm * 0.55);
    let r2 = r * r;
    let min_x = a[0].min(b[0]) - r;
    let max_x = a[0].max(b[0]) + r;
    let min_y = a[1].min(b[1]) - r;
    let max_y = a[1].max(b[1]) + r;

    let ix0 = ((min_x - origin[0]) / cell_mm).floor().max(0.0) as usize;
    let ix1 = ((max_x - origin[0]) / cell_mm).ceil().min((nx - 1) as f32) as usize;
    let iy0 = ((min_y - origin[1]) / cell_mm).floor().max(0.0) as usize;
    let iy1 = ((max_y - origin[1]) / cell_mm).ceil().min((ny - 1) as f32) as usize;

    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let ab2 = abx * abx + aby * aby;

    for iy in iy0..=iy1 {
        let py = origin[1] + (iy as f32 + 0.5) * cell_mm;
        for ix in ix0..=ix1 {
            let px = origin[0] + (ix as f32 + 0.5) * cell_mm;
            let t = if ab2 > 1e-8 {
                (((px - a[0]) * abx + (py - a[1]) * aby) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = px - (a[0] + t * abx);
            let dy = py - (a[1] + t * aby);
            if dx * dx + dy * dy <= r2 {
                let idx = iy * nx + ix;
                mask[idx] = 1;
                nets[idx] = net;
                // Record effective width-ratio thickness scaling for sub-grid narrow traces so resistance stays realistic!
                let eff_scale = if width_mm < cell_mm {
                    (width_mm / cell_mm).clamp(0.15, 1.0)
                } else {
                    1.0
                };
                thick[idx] = cu_t * eff_scale;
                owners[idx] = Some(owner);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_pad(
    center: [f32; 2],
    size: [f32; 2],
    rot_deg: f32,
    shape: pcb_core::PadShape,
    origin: [f32; 2],
    cell_mm: f32,
    nx: usize,
    ny: usize,
    net: u32,
    cu_t: f32,
    owner: ElementId,
    mask: &mut [u8],
    nets: &mut [u32],
    thick: &mut [f32],
    owners: &mut [Option<ElementId>],
) {
    let hx = (size[0] * 0.5).max(cell_mm * 0.55);
    let hy = (size[1] * 0.5).max(cell_mm * 0.55);
    let extent = hx.max(hy);
    let ix0 = ((center[0] - extent - origin[0]) / cell_mm).floor().max(0.0) as usize;
    let ix1 = ((center[0] + extent - origin[0]) / cell_mm).ceil().min((nx - 1) as f32) as usize;
    let iy0 = ((center[1] - extent - origin[1]) / cell_mm).floor().max(0.0) as usize;
    let iy1 = ((center[1] + extent - origin[1]) / cell_mm).ceil().min((ny - 1) as f32) as usize;
    let (sr, cr) = (-rot_deg).to_radians().sin_cos();
    let is_round = matches!(shape, pcb_core::PadShape::Circle | pcb_core::PadShape::Oval);
    for iy in iy0..=iy1 {
        let py = origin[1] + (iy as f32 + 0.5) * cell_mm;
        let dy = py - center[1];
        for ix in ix0..=ix1 {
            let px = origin[0] + (ix as f32 + 0.5) * cell_mm;
            let dx = px - center[0];
            let lx = dx * cr - dy * sr;
            let ly = dx * sr + dy * cr;
            let inside = if is_round {
                (lx / hx).powi(2) + (ly / hy).powi(2) <= 1.0
            } else {
                lx.abs() <= hx && ly.abs() <= hy
            };
            if inside {
                let idx = iy * nx + ix;
                mask[idx] = 1;
                nets[idx] = net;
                thick[idx] = cu_t;
                owners[idx] = Some(owner);
            }
        }
    }
}

pub(crate) fn discretize_arc_3pt(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], steps: usize) -> Vec<[f32; 2]> {
    let d = 2.0 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
    if d.abs() < 1e-6 {
        return vec![p0, p2];
    }
    let p0_sq = p0[0] * p0[0] + p0[1] * p0[1];
    let p1_sq = p1[0] * p1[0] + p1[1] * p1[1];
    let p2_sq = p2[0] * p2[0] + p2[1] * p2[1];
    let cx = (p0_sq * (p1[1] - p2[1]) + p1_sq * (p2[1] - p0[1]) + p2_sq * (p0[1] - p1[1])) / d;
    let cy = (p0_sq * (p2[0] - p1[0]) + p1_sq * (p0[0] - p2[0]) + p2_sq * (p1[0] - p0[0])) / d;
    let r = ((p0[0] - cx).powi(2) + (p0[1] - cy).powi(2)).sqrt();
    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let a1 = (p1[1] - cy).atan2(p1[0] - cx);
    let a2 = (p2[1] - cy).atan2(p2[0] - cx);
    let tau = std::f32::consts::TAU;
    let norm = |a: f32| a.rem_euclid(tau);
    let span_ccw = norm(a2 - a0);
    let mid_ccw = norm(a1 - a0);
    let sweep = if mid_ccw <= span_ccw {
        span_ccw
    } else {
        span_ccw - tau
    };
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let a = a0 + sweep * (i as f32 / steps as f32);
        out.push([cx + r * a.cos(), cy + r * a.sin()]);
    }
    out
}

/// Scanline even-odd polygon fill: O(ny * verts + filled_pixels) instead of O(pixels * verts).
#[allow(clippy::too_many_arguments)]
fn rasterize_polygon(
    poly: &[[f32; 2]],
    origin: [f32; 2],
    cell_mm: f32,
    nx: usize,
    ny: usize,
    net: u32,
    cu_t: f32,
    owner: ElementId,
    mask: &mut [u8],
    nets: &mut [u32],
    thick: &mut [f32],
    owners: &mut [Option<ElementId>],
) {
    let n = poly.len();
    if n < 3 {
        return;
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in poly {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let iy0 = ((min_y - origin[1]) / cell_mm).floor().max(0.0) as usize;
    let iy1 = ((max_y - origin[1]) / cell_mm).ceil().min((ny - 1) as f32) as usize;
    if iy0 > iy1 {
        return;
    }

    let inv_cell = 1.0 / cell_mm;
    let mut xs = Vec::<f32>::with_capacity(32);

    for iy in iy0..=iy1 {
        let py = origin[1] + (iy as f32 + 0.5) * cell_mm;
        xs.clear();
        let mut j = n - 1;
        for i in 0..n {
            let (xi, yi) = (poly[i][0], poly[i][1]);
            let (xj, yj) = (poly[j][0], poly[j][1]);
            if (yi > py) != (yj > py) {
                let x_hit = xi + (py - yi) * (xj - xi) / (yj - yi);
                xs.push(x_hit);
            }
            j = i;
        }
        if xs.len() < 2 {
            continue;
        }
        xs.sort_unstable_by(|a, b| a.total_cmp(b));
        let row_base = iy * nx;
        for pair in xs.as_chunks::<2>().0 {
            let x_start = ((pair[0] - origin[0]) * inv_cell - 0.5).ceil().max(0.0) as usize;
            let x_end = ((pair[1] - origin[0]) * inv_cell - 0.5)
                .floor()
                .min((nx - 1) as f32) as isize;
            if x_end < x_start as isize {
                continue;
            }
            for ix in x_start..=(x_end as usize) {
                let idx = row_base + ix;
                mask[idx] = 1;
                nets[idx] = net;
                thick[idx] = cu_t;
                owners[idx] = Some(owner);
            }
        }
    }
}
