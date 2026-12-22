use crate::types::{LayerMesh, MeshData};
use pcb_core::{
    CancellationToken, CancelledError, ElementId, PadKind, PadShape, PcbProject, UiColorSchema,
};
use std::collections::BTreeMap;

pub type ElementBound = (ElementId, [f32; 3], [f32; 3]);

/// Extrudes FR-4 substrate, per-layer copper traces/arcs/pads/zones, and plated vias.
/// Returns `(layer_meshes, element_pick_bounds)`.
pub fn build_board_meshes(
    project: &PcbProject,
    colors: &UiColorSchema,
    cancel: &CancellationToken,
) -> Result<(Vec<LayerMesh>, Vec<ElementBound>), CancelledError> {
    cancel.check()?;
    let mut pick_bounds = Vec::new();
    let mut layer_meshes = Vec::new();

    let total_t = project.stackup.total_thickness_mm.max(0.4);
    let (board_min, board_max) = project.board_bounds_mm();

    // 1. Extruded FR-4 substrate slab via earcutr.
    let sub_color = colors.layer_color("Substrate").to_rgba_f32();
    let mut sub_mesh = MeshData::default();
    if project.outline.outer.len() >= 3 {
        let mut flat = Vec::with_capacity(project.outline.outer.len() * 2);
        for &[x, y] in &project.outline.outer {
            flat.push(x as f64);
            flat.push(y as f64);
        }
        let mut hole_indices = Vec::new();
        for hole in &project.outline.holes {
            if hole.len() >= 3 {
                hole_indices.push(flat.len() / 2);
                for &[x, y] in hole {
                    flat.push(x as f64);
                    flat.push(y as f64);
                }
            }
        }
        if let Ok(tris) = earcutr::earcut(&flat, &hole_indices, 2) {
            let z0 = 0.0f32;
            let z1 = total_t;
            let pt = |idx: usize| -> [f32; 2] { [flat[idx * 2] as f32, flat[idx * 2 + 1] as f32] };
            for t in tris.as_chunks::<3>().0 {
                let (p0, p1, p2) = (pt(t[0]), pt(t[1]), pt(t[2]));
                // Top (+Z)
                sub_mesh.push_tri([p0[0], p0[1], z1], [p1[0], p1[1], z1], [p2[0], p2[1], z1], sub_color);
                // Bottom (-Z)
                sub_mesh.push_tri([p0[0], p0[1], z0], [p2[0], p2[1], z0], [p1[0], p1[1], z0], sub_color);
            }
            // Side edge walls
            let edge_color = [
                sub_color[0] * 0.72,
                sub_color[1] * 0.72,
                sub_color[2] * 0.72,
                1.0,
            ];
            let n = project.outline.outer.len();
            for i in 0..n {
                let a = project.outline.outer[i];
                let b = project.outline.outer[(i + 1) % n];
                sub_mesh.push_quad(
                    [a[0], a[1], z0],
                    [b[0], b[1], z0],
                    [b[0], b[1], z1],
                    [a[0], a[1], z1],
                    edge_color,
                );
            }
        }
    }
    pick_bounds.push((
        ElementId::BoardSubstrate,
        [board_min[0], board_min[1], 0.0],
        [board_max[0], board_max[1], total_t],
    ));
    layer_meshes.push(LayerMesh {
        layer_name: "Substrate".to_string(),
        is_substrate: true,
        is_copper: false,
        mesh: sub_mesh,
    });

    // 2. Per-copper-layer meshes (visual thickness slightly lifted on outer surfaces to prevent Z-fighting).
    let mut cu_meshes: BTreeMap<String, MeshData> = BTreeMap::new();
    for l in project.stackup.copper_layers() {
        cu_meshes.insert(l.name.clone(), MeshData::default());
    }

    let z_span_for = |layer_name: &str| -> (f32, f32) {
        if let Some(layer) = project.stackup.copper_layer_by_name(layer_name) {
            if layer_name == "F.Cu" {
                (total_t + 0.004, total_t + layer.thickness_mm.max(0.045) + 0.004)
            } else if layer_name == "B.Cu" {
                (-(layer.thickness_mm.max(0.045) + 0.004), -0.004)
            } else {
                (
                    layer.z_bottom_mm.max(0.04),
                    layer.z_top_mm.min(total_t - 0.04).max(layer.z_bottom_mm + 0.03),
                )
            }
        } else {
            (total_t + 0.004, total_t + 0.049)
        }
    };

    // Copper zones
    cancel.check()?;
    for zone in &project.zones {
        if zone.is_keepout {
            continue;
        }
        let color = colors.layer_color(&zone.layer_name).to_rgba_f32();
        let zone_color = [color[0], color[1], color[2], 0.78];
        let (z0, z1) = z_span_for(&zone.layer_name);
        let mesh = cu_meshes.entry(zone.layer_name.clone()).or_default();
        let polys = if !zone.filled_polygons.is_empty() {
            &zone.filled_polygons
        } else if zone.outline.len() >= 3 {
            std::slice::from_ref(&zone.outline)
        } else {
            continue;
        };

        let mut mn = [f32::INFINITY; 2];
        let mut mx = [f32::NEG_INFINITY; 2];
        for poly in polys {
            let mut flat = Vec::with_capacity(poly.len() * 2);
            for &[x, y] in poly {
                mn[0] = mn[0].min(x);
                mn[1] = mn[1].min(y);
                mx[0] = mx[0].max(x);
                mx[1] = mx[1].max(y);
                flat.push(x as f64);
                flat.push(y as f64);
            }
            if let Ok(tris) = earcutr::earcut(&flat, &[], 2) {
                let pt = |i: usize| -> [f32; 2] { [flat[i * 2] as f32, flat[i * 2 + 1] as f32] };
                for t in tris.as_chunks::<3>().0 {
                    let (p0, p1, p2) = (pt(t[0]), pt(t[1]), pt(t[2]));
                    mesh.push_tri([p0[0], p0[1], z1], [p1[0], p1[1], z1], [p2[0], p2[1], z1], zone_color);
                    mesh.push_tri([p0[0], p0[1], z0], [p2[0], p2[1], z0], [p1[0], p1[1], z0], zone_color);
                }
            }
        }
        if mn[0].is_finite() {
            pick_bounds.push((
                ElementId::Zone(zone.id),
                [mn[0], mn[1], z0],
                [mx[0], mx[1], z1],
            ));
        }
    }

    // Trace segments
    cancel.check()?;
    for seg in &project.segments {
        let (z0, z1) = z_span_for(&seg.layer_name);
        let color = colors.layer_color(&seg.layer_name).to_rgba_f32();
        let mesh = cu_meshes.entry(seg.layer_name.clone()).or_default();
        push_trace_ribbon(mesh, seg.start_mm, seg.end_mm, seg.width_mm, z0, z1, color);

        let hw = seg.width_mm * 0.5 + 0.08;
        pick_bounds.push((
            ElementId::Segment(seg.id),
            [
                seg.start_mm[0].min(seg.end_mm[0]) - hw,
                seg.start_mm[1].min(seg.end_mm[1]) - hw,
                z0 - 0.05,
            ],
            [
                seg.start_mm[0].max(seg.end_mm[0]) + hw,
                seg.start_mm[1].max(seg.end_mm[1]) + hw,
                z1 + 0.05,
            ],
        ));
    }

    // Pads
    let pad_color = colors.layer_color("Pads").to_rgba_f32();
    for pad in &project.pads {
        if pad.kind == PadKind::NpThruHole {
            continue;
        }
        let target_layers: Vec<String> = if pad.layers.iter().any(|l| l == "*.Cu") || pad.kind == PadKind::ThruHole {
            project
                .stackup
                .copper_layers()
                .iter()
                .map(|l| l.name.clone())
                .collect()
        } else {
            pad.layers
                .iter()
                .filter(|l| l.ends_with(".Cu"))
                .cloned()
                .collect()
        };

        let mut p_z0 = f32::INFINITY;
        let mut p_z1 = f32::NEG_INFINITY;
        for lname in &target_layers {
            let (z0, z1) = z_span_for(lname);
            p_z0 = p_z0.min(z0);
            p_z1 = p_z1.max(z1);
            let mesh = cu_meshes.entry(lname.clone()).or_default();
            match pad.shape {
                PadShape::Circle | PadShape::Oval => {
                    let r = 0.5 * pad.size_mm[0].min(pad.size_mm[1]);
                    mesh.push_cylinder(pad.pos_mm[0], pad.pos_mm[1], z0, z1 + 0.01, r, 14, pad_color);
                }
                _ => {
                    let hx = pad.size_mm[0] * 0.5;
                    let hy = pad.size_mm[1] * 0.5;
                    mesh.push_box(
                        [pad.pos_mm[0] - hx, pad.pos_mm[1] - hy, z0],
                        [pad.pos_mm[0] + hx, pad.pos_mm[1] + hy, z1 + 0.01],
                        pad_color,
                    );
                }
            }
        }
        if p_z0.is_finite() {
            let hx = pad.size_mm[0] * 0.5;
            let hy = pad.size_mm[1] * 0.5;
            pick_bounds.push((
                ElementId::Pad(pad.id),
                [pad.pos_mm[0] - hx, pad.pos_mm[1] - hy, p_z0 - 0.02],
                [pad.pos_mm[0] + hx, pad.pos_mm[1] + hy, p_z1 + 0.05],
            ));
        }
    }

    // Vias (annular rings + vertical barrel spanning start..end layers)
    let mut via_mesh = MeshData::default();
    let via_color = [0.85, 0.72, 0.36, 1.0];
    for via in &project.vias {
        let z_a = z_span_for(&via.start_layer);
        let z_b = z_span_for(&via.end_layer);
        let z0 = z_a.0.min(z_b.0) - 0.015;
        let z1 = z_a.1.max(z_b.1) + 0.015;
        let r = via.size_mm * 0.5;
        via_mesh.push_cylinder(via.pos_mm[0], via.pos_mm[1], z0, z1, r, 12, via_color);
        pick_bounds.push((
            ElementId::Via(via.id),
            [via.pos_mm[0] - r - 0.1, via.pos_mm[1] - r - 0.1, z0],
            [via.pos_mm[0] + r + 0.1, via.pos_mm[1] + r + 0.1, z1],
        ));
    }

    for (name, mesh) in cu_meshes {
        layer_meshes.push(LayerMesh {
            layer_name: name,
            is_substrate: false,
            is_copper: true,
            mesh,
        });
    }
    if !via_mesh.is_empty() {
        layer_meshes.push(LayerMesh {
            layer_name: "Vias".to_string(),
            is_substrate: false,
            is_copper: true,
            mesh: via_mesh,
        });
    }

    Ok((layer_meshes, pick_bounds))
}

fn push_trace_ribbon(
    mesh: &mut MeshData,
    a: [f32; 2],
    b: [f32; 2],
    width: f32,
    z0: f32,
    z1: f32,
    color: [f32; 4],
) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = (dx * dx + dy * dy).sqrt();
    let r = (width * 0.5).max(0.05);
    if len < 1e-4 {
        mesh.push_cylinder(a[0], a[1], z0, z1, r, 8, color);
        return;
    }
    let nx = -dy / len * r;
    let ny = dx / len * r;

    let p0 = [a[0] + nx, a[1] + ny];
    let p1 = [b[0] + nx, b[1] + ny];
    let p2 = [b[0] - nx, b[1] - ny];
    let p3 = [a[0] - nx, a[1] - ny];

    // Top face
    mesh.push_quad(
        [p0[0], p0[1], z1],
        [p1[0], p1[1], z1],
        [p2[0], p2[1], z1],
        [p3[0], p3[1], z1],
        color,
    );
    // Bottom face
    mesh.push_quad(
        [p3[0], p3[1], z0],
        [p2[0], p2[1], z0],
        [p1[0], p1[1], z0],
        [p0[0], p0[1], z0],
        color,
    );
    // Side walls
    mesh.push_quad(
        [p0[0], p0[1], z0],
        [p1[0], p1[1], z0],
        [p1[0], p1[1], z1],
        [p0[0], p0[1], z1],
        color,
    );
    mesh.push_quad(
        [p2[0], p2[1], z0],
        [p3[0], p3[1], z0],
        [p3[0], p3[1], z1],
        [p2[0], p2[1], z1],
        color,
    );
    // End caps
    mesh.push_cylinder(a[0], a[1], z0, z1, r, 8, color);
    mesh.push_cylinder(b[0], b[1], z0, z1, r, 8, color);
}
