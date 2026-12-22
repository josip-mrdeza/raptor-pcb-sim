//! Headless Rayon-parallel 2D PCB field heatmap PNG renderer with colorbar scale strip.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use pcb_core::{ColormapKind, FieldQuantity, sample_colormap};
use rayon::prelude::*;
use sim_engine::{IrDropResult, SimGrid, ThermalResult};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

pub struct RenderedHeatmap {
    pub out_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub layer_name: String,
    pub field: String,
    pub unit: String,
    pub min_val: f32,
    pub max_val: f32,
    pub png_base64: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn render_heatmap_png(
    grid: &SimGrid,
    thermal: Option<&ThermalResult>,
    ir: Option<&IrDropResult>,
    field: FieldQuantity,
    layer_idx: usize,
    colormap: ColormapKind,
    out_path: Option<&Path>,
    return_base64: bool,
) -> Result<RenderedHeatmap, String> {
    let layer = layer_idx.min(grid.num_layers.saturating_sub(1));
    let plane = grid.nx * grid.ny;
    let offset = layer * plane;
    if plane == 0 {
        return Err("SimGrid is empty".into());
    }

    let values: &[f32] = match field {
        FieldQuantity::TemperatureC => thermal
            .map(|t| t.final_temp_c.as_slice())
            .ok_or("No thermal result available; run run_coupled_electro_thermal first.")?,
        FieldQuantity::VoltageV => ir
            .map(|r| r.voltage_v.as_slice())
            .ok_or("No IR/electrical result available; run run_ir_drop or run_coupled_electro_thermal first.")?,
        FieldQuantity::VoltageDropMv => ir
            .map(|r| r.voltage_drop_mv.as_slice())
            .ok_or("No IR result available; run run_ir_drop or run_coupled_electro_thermal first.")?,
        FieldQuantity::CurrentA => ir
            .map(|r| r.current_a.as_slice())
            .ok_or("No IR result available; run run_ir_drop or run_coupled_electro_thermal first.")?,
        FieldQuantity::CurrentDensityAMm2 => ir
            .map(|r| r.current_density_a_mm2.as_slice())
            .ok_or("No IR result available; run run_ir_drop or run_coupled_electro_thermal first.")?,
        FieldQuantity::PowerDensityMwMm3 => ir
            .map(|r| r.power_density_mw_mm3.as_slice())
            .ok_or("No IR result available; run run_ir_drop or run_coupled_electro_thermal first.")?,
    };

    if values.len() < offset + plane {
        return Err("Field slice length mismatch with SimGrid dimensions".into());
    }

    let slice = &values[offset..offset + plane];
    let mask_slice = &grid.copper_mask[offset..offset + plane];
    let copper_only = field != FieldQuantity::TemperatureC;

    let (mut mn, mut mx) = slice
        .par_iter()
        .enumerate()
        .fold(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lmn, lmx), (i, &v)| {
                if copper_only && mask_slice[i] == 0 {
                    return (lmn, lmx);
                }
                if v.is_finite() {
                    (lmn.min(v), lmx.max(v))
                } else {
                    (lmn, lmx)
                }
            },
        )
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)),
        );
    if !mn.is_finite() || mx <= mn {
        mn = 0.0;
        mx = 1.0;
    }
    let inv_span = 1.0 / (mx - mn).max(1e-6);

    // Keep output PNG legible & compact for LLM vision context (cap board side around ~900px,
    // upscale tiny boards so small demo PCBs remain sharp).
    let max_dim = grid.nx.max(grid.ny);
    let scale_down = if max_dim > 900 {
        (max_dim as f32 / 900.0).ceil() as usize
    } else {
        1
    };
    let scale_up = if max_dim < 220 {
        (220 / max_dim.max(1)).clamp(1, 3)
    } else {
        1
    };

    let map_w = (grid.nx.div_ceil(scale_down)) * scale_up;
    let map_h = (grid.ny.div_ceil(scale_down)) * scale_up;
    let bar_gap = 12usize;
    let bar_w = 24usize;
    let pad = 16usize;
    let out_w = pad + map_w + bar_gap + bar_w + pad;
    let out_h = pad + map_h + pad;

    let mut rgba = vec![0u8; out_w * out_h * 4];
    // Dark slate background (#12121A)
    rgba.par_chunks_mut(4).for_each(|px| {
        px[0] = 18;
        px[1] = 18;
        px[2] = 26;
        px[3] = 255;
    });

    // Render board heatmap flipped vertically so world +Y is up.
    rgba.par_chunks_mut(out_w * 4)
        .enumerate()
        .for_each(|(oy, row)| {
            if oy < pad || oy >= pad + map_h {
                return;
            }
            let my = oy - pad;
            let gy_rev = (my / scale_up) * scale_down;
            let gy = grid.ny.saturating_sub(1).saturating_sub(gy_rev);
            let row_base = gy * grid.nx;

            for mx_i in 0..map_w {
                let gx = ((mx_i / scale_up) * scale_down).min(grid.nx - 1);
                let i = row_base + gx;
                let dst = (pad + mx_i) * 4;
                if copper_only && mask_slice[i] == 0 {
                    // Subtle board outline backdrop for non-copper areas
                    row[dst] = 30;
                    row[dst + 1] = 34;
                    row[dst + 2] = 44;
                    row[dst + 3] = 255;
                    continue;
                }
                let t = ((slice[i] - mn) * inv_span).clamp(0.0, 1.0);
                let col = sample_colormap(colormap, t);
                row[dst..dst + 4].copy_from_slice(&col);
            }

            // Right-hand colorbar (top = max, bottom = min)
            let t_bar = 1.0 - (my as f32 / (map_h.saturating_sub(1)).max(1) as f32);
            let bar_col = sample_colormap(colormap, t_bar);
            let bar_x0 = pad + map_w + bar_gap;
            for bx in 0..bar_w {
                let dst = (bar_x0 + bx) * 4;
                row[dst..dst + 4].copy_from_slice(&bar_col);
            }
        });

    let layer_name = grid
        .layer_names
        .get(layer)
        .cloned()
        .unwrap_or_else(|| format!("L{layer}"));

    let target_path = if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        p.to_path_buf()
    } else {
        let dir = std::env::temp_dir().join("raptor-mcp-heatmaps");
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create heatmap dir: {e}"))?;
        let safe_layer = layer_name.replace('.', "_");
        dir.join(format!(
            "heatmap_{}_{}.png",
            field.short_label().to_ascii_lowercase().replace([' ', 'Δ'], ""),
            safe_layer
        ))
    };

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, out_w as u32, out_h as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("PNG header error: {e}"))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| format!("PNG encode error: {e}"))?;
    }

    let file = File::create(&target_path)
        .map_err(|e| format!("failed to create '{}': {e}", target_path.display()))?;
    let mut bw = BufWriter::new(file);
    std::io::Write::write_all(&mut bw, &png_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", target_path.display()))?;
    std::io::Write::flush(&mut bw)
        .map_err(|e| format!("failed to flush '{}': {e}", target_path.display()))?;

    Ok(RenderedHeatmap {
        out_path: target_path,
        width: out_w as u32,
        height: out_h as u32,
        layer_name,
        field: field.label().to_string(),
        unit: field.unit().to_string(),
        min_val: mn,
        max_val: mx,
        png_base64: return_base64.then(|| BASE64.encode(&png_bytes)),
    })
}
