use crate::grid::SimGrid;
use pcb_core::{Probe, ProbeAggregation, ProbeScope};

/// Evaluates all enabled probes strictly inside their defined radius & layer scope.
///
/// - `ProbeScope::LayerDisk { copper_layer_idx }` never averages across layers.
/// - `ProbeScope::Sphere3D` captures all cells whose 3D center lies within `radius_mm`.
/// - When `radius_mm < cell_size_mm` (zero cell centers inside), performs bilinear/trilinear
///   sub-cell interpolation at the probe center so probes never silently return 0 or NaN.
///
/// Returns `Vec<(probe_id, value)>`.
pub fn evaluate_probes(
    grid: &SimGrid,
    field: &[f32],
    probes: &[Probe],
    copper_only: bool,
) -> Vec<(u32, f64)> {
    let mut results = Vec::with_capacity(probes.len());
    let cell_area_mm2 = (grid.cell_size_mm * grid.cell_size_mm) as f64;

    for probe in probes {
        if !probe.enabled {
            continue;
        }
        let [px, py, pz] = probe.position_mm;
        let r = probe.radius_mm.max(0.0);
        let r2 = r * r;

        let (layer_start, layer_end, check_z) = match probe.scope {
            ProbeScope::LayerDisk { copper_layer_idx } => {
                let l = copper_layer_idx.min(grid.num_layers.saturating_sub(1));
                (l, l, false)
            }
            ProbeScope::Sphere3D => (0, grid.num_layers.saturating_sub(1), true),
        };

        let ix0 = ((px - r - grid.origin_mm[0]) / grid.cell_size_mm)
            .floor()
            .max(0.0) as usize;
        let ix1 = ((px + r - grid.origin_mm[0]) / grid.cell_size_mm)
            .ceil()
            .min(grid.nx.saturating_sub(1) as f32) as usize;
        let iy0 = ((py - r - grid.origin_mm[1]) / grid.cell_size_mm)
            .floor()
            .max(0.0) as usize;
        let iy1 = ((py + r - grid.origin_mm[1]) / grid.cell_size_mm)
            .ceil()
            .min(grid.ny.saturating_sub(1) as f32) as usize;

        let mut samples: Vec<f64> = Vec::new();
        if ix0 <= ix1 && iy0 <= iy1 {
            for l in layer_start..=layer_end {
                let dz = if check_z {
                    grid.layer_z_mm[l] - pz
                } else {
                    0.0
                };
                if check_z && dz * dz > r2 {
                    continue;
                }
                for iy in iy0..=iy1 {
                    let cy = grid.origin_mm[1] + (iy as f32 + 0.5) * grid.cell_size_mm;
                    let dy = cy - py;
                    for ix in ix0..=ix1 {
                        let cx = grid.origin_mm[0] + (ix as f32 + 0.5) * grid.cell_size_mm;
                        let dx = cx - px;
                        if dx * dx + dy * dy + dz * dz <= r2 {
                            let idx = grid.idx(l, ix, iy);
                            if copper_only && grid.copper_mask[idx] == 0 {
                                continue;
                            }
                            let val = field[idx] as f64;
                            if val.is_finite() {
                                samples.push(val);
                            }
                        }
                    }
                }
            }
        }

        // Sub-cell interpolation fallback when radius is smaller than one grid pitch.
        let value = if samples.is_empty() {
            let target_layer = match probe.scope {
                ProbeScope::LayerDisk { copper_layer_idx } => {
                    copper_layer_idx.min(grid.num_layers.saturating_sub(1))
                }
                ProbeScope::Sphere3D => nearest_layer(grid, pz),
            };
            sample_bilinear(grid, field, target_layer, px, py)
        } else {
            match probe.aggregation {
                ProbeAggregation::PeakMax => samples.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ProbeAggregation::Min => samples.iter().copied().fold(f64::INFINITY, f64::min),
                ProbeAggregation::Mean => samples.iter().sum::<f64>() / samples.len() as f64,
                ProbeAggregation::Rms => {
                    (samples.iter().map(|v| v * v).sum::<f64>() / samples.len() as f64).sqrt()
                }
                ProbeAggregation::IntegralFlux => samples.iter().sum::<f64>() * cell_area_mm2,
            }
        };

        if value.is_finite() {
            results.push((probe.id, value));
        }
    }

    results
}

fn nearest_layer(grid: &SimGrid, pz: f32) -> usize {
    grid.layer_z_mm
        .iter()
        .enumerate()
        .min_by(|a, b| {
            (a.1 - pz)
                .abs()
                .partial_cmp(&(b.1 - pz).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn sample_bilinear(grid: &SimGrid, field: &[f32], layer: usize, px: f32, py: f32) -> f64 {
    let gx = ((px - grid.origin_mm[0]) / grid.cell_size_mm - 0.5)
        .clamp(0.0, (grid.nx.saturating_sub(1)) as f32);
    let gy = ((py - grid.origin_mm[1]) / grid.cell_size_mm - 0.5)
        .clamp(0.0, (grid.ny.saturating_sub(1)) as f32);
    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(grid.nx.saturating_sub(1));
    let y1 = (y0 + 1).min(grid.ny.saturating_sub(1));
    let fx = (gx - x0 as f32) as f64;
    let fy = (gy - y0 as f32) as f64;

    let v00 = field[grid.idx(layer, x0, y0)] as f64;
    let v10 = field[grid.idx(layer, x1, y0)] as f64;
    let v01 = field[grid.idx(layer, x0, y1)] as f64;
    let v11 = field[grid.idx(layer, x1, y1)] as f64;

    let v0 = v00 + (v10 - v00) * fx;
    let v1 = v01 + (v11 - v01) * fx;
    v0 + (v1 - v0) * fy
}
