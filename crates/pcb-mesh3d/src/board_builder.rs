use crate::types::{LayerMesh, MeshData, polygon_signed_area};
use pcb_core::{
    CancellationToken, CancelledError, ElementId, PadKind, PadShape, PcbProject, UiColorSchema,
};
use std::collections::BTreeMap;

pub type ElementBound = (ElementId, [f32; 3], [f32; 3]);

/// Extrudes FR-4 substrate (with real mounting-hole cutouts), per-zone copper pours/planes,
/// per-layer copper traces/arcs/pads (strict outward Z-tiering & normals), and plated vias.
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

    // 1. Extruded FR-4 substrate slab via earcutr (including Edge.Cuts holes AND NPTH mounting holes).
    let sub_color = colors.layer_color("Substrate").to_rgba_f32();
    let hole_wall_color = [
        sub_color[0] * 0.55,
        sub_color[1] * 0.55,
        sub_color[2] * 0.55,
        1.0,
    ];
    let mut sub_mesh = MeshData::default();
    if project.outline.outer.len() >= 3 {
        let mut outer = project.outline.outer.clone();
        if polygon_signed_area(&outer) < 0.0 {
            outer.reverse();
        }
        let mut flat = Vec::with_capacity(outer.len() * 2);
        for &[x, y] in &outer {
            flat.push(x as f64);
            flat.push(y as f64);
        }
        let mut hole_indices = Vec::new();
        let mut all_holes: Vec<Vec<[f32; 2]>> = Vec::new();

        for hole in &project.outline.holes {
            if hole.len() >= 3 {
                let mut h = hole.clone();
                if polygon_signed_area(&h) > 0.0 {
                    h.reverse();
                }
                all_holes.push(h);
            }
        }
        // Add NPTH mounting hole cutouts
        let mut npth_bores: Vec<([f32; 2], f32)> = Vec::new();
        for pad in &project.pads {
            if pad.kind == PadKind::NpThruHole {
                let d = pad.drill_mm.unwrap_or_else(|| pad.size_mm[0].min(pad.size_mm[1]));
                let r = (d * 0.5).max(0.25);
                if pad.pos_mm[0] - r > board_min[0] + 0.05
                    && pad.pos_mm[0] + r < board_max[0] - 0.05
                    && pad.pos_mm[1] - r > board_min[1] + 0.05
                    && pad.pos_mm[1] + r < board_max[1] - 0.05
                {
                    let segs = 24usize;
                    let mut ring = Vec::with_capacity(segs);
                    for i in 0..segs {
                        // Clockwise for hole contour
                        let a = -(i as f32 / segs as f32) * std::f32::consts::TAU;
                        ring.push([pad.pos_mm[0] + r * a.cos(), pad.pos_mm[1] + r * a.sin()]);
                    }
                    all_holes.push(ring);
                    npth_bores.push((pad.pos_mm, r));
                }
            }
        }

        for hole in &all_holes {
            hole_indices.push(flat.len() / 2);
            for &[x, y] in hole {
                flat.push(x as f64);
                flat.push(y as f64);
            }
        }

        if let Ok(tris) = earcutr::earcut(&flat, &hole_indices, 2) {
            let z0 = 0.0f32;
            let z1 = total_t;
            let pt = |idx: usize| -> [f32; 2] { [flat[idx * 2] as f32, flat[idx * 2 + 1] as f32] };
            for t in tris.as_chunks::<3>().0 {
                let (p0, mut p1, mut p2) = (pt(t[0]), pt(t[1]), pt(t[2]));
                let area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
                if area2.abs() < 1e-10 {
                    continue;
                }
                if area2 < 0.0 {
                    std::mem::swap(&mut p1, &mut p2);
                }
                // Top (+Z)
                sub_mesh.push_tri_with_normal(
                    [p0[0], p0[1], z1],
                    [p1[0], p1[1], z1],
                    [p2[0], p2[1], z1],
                    [0.0, 0.0, 1.0],
                    sub_color,
                );
                // Bottom (-Z)
                sub_mesh.push_tri_with_normal(
                    [p0[0], p0[1], z0],
                    [p2[0], p2[1], z0],
                    [p1[0], p1[1], z0],
                    [0.0, 0.0, -1.0],
                    sub_color,
                );
            }
            // Side edge walls
            let edge_color = [
                sub_color[0] * 0.72,
                sub_color[1] * 0.72,
                sub_color[2] * 0.72,
                1.0,
            ];
            let n = outer.len();
            for i in 0..n {
                let a = outer[i];
                let b = outer[(i + 1) % n];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len = (dx * dx + dy * dy).sqrt();
                if len < 1e-6 {
                    continue;
                }
                let norm = [dy / len, -dx / len, 0.0];
                let base = sub_mesh.vertices.len() as u32;
                sub_mesh.vertices.push(crate::types::Vertex::new([a[0], a[1], z0], norm, edge_color));
                sub_mesh.vertices.push(crate::types::Vertex::new([b[0], b[1], z0], norm, edge_color));
                sub_mesh.vertices.push(crate::types::Vertex::new([b[0], b[1], z1], norm, edge_color));
                sub_mesh.vertices.push(crate::types::Vertex::new([a[0], a[1], z1], norm, edge_color));
                sub_mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            // Bore walls for mounting holes & cutouts
            for (pos, r) in npth_bores {
                sub_mesh.push_hole_wall(pos[0], pos[1], z0, z1, r, 24, hole_wall_color);
                // Subtle copper-free dark chamfer ring marker on top/bottom edges
                sub_mesh.push_annular_ring(pos[0], pos[1], z1, z1 + 0.008, r, r + 0.16, 24, [0.42, 0.45, 0.48, 1.0]);
                sub_mesh.push_annular_ring(pos[0], pos[1], z0 - 0.008, z0, r, r + 0.16, 24, [0.42, 0.45, 0.48, 1.0]);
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
        zone_id: None,
        net_id: None,
        mesh: sub_mesh,
    });

    // Strict outward Z-tiering (zero coplanar overlap between pours, traces, pads, vias, and components):
    //   Substrate: [0.0, total_t]
    //   Zones:     F.Cu [total_t + 0.005, total_t + 0.032],  B.Cu [-0.032, -0.005]
    //   Traces:    F.Cu [total_t + 0.005, total_t + 0.040 + stagger], B.Cu [-(0.040 + stagger), -0.005]
    //   Pads:      F.Cu [total_t + 0.005, total_t + 0.048],  B.Cu [-0.048, -0.005]
    //   Vias:      [z_min - 0.004, z_max + 0.004] (drill bore cap ±0.001)
    let zone_z_span_for = |layer_name: &str| -> (f32, f32) {
        if layer_name == "F.Cu" {
            (total_t + 0.005, total_t + 0.032)
        } else if layer_name == "B.Cu" {
            (-0.032, -0.005)
        } else if let Some(layer) = project.stackup.copper_layer_by_name(layer_name) {
            let z0 = layer.z_bottom_mm.max(0.04);
            let z1 = layer.z_top_mm.min(total_t - 0.04).max(z0 + 0.025);
            (z0, z1)
        } else {
            (total_t + 0.005, total_t + 0.032)
        }
    };

    let trace_z_span_for = |layer_name: &str, id: u32| -> (f32, f32) {
        let stagger = (id % 16) as f32 * 0.00025;
        if layer_name == "F.Cu" {
            (total_t + 0.005, total_t + 0.040 + stagger)
        } else if layer_name == "B.Cu" {
            (-(0.040 + stagger), -0.005)
        } else if let Some(layer) = project.stackup.copper_layer_by_name(layer_name) {
            let z0 = (layer.z_bottom_mm - 0.002).max(0.038);
            let z1 = (layer.z_top_mm + 0.002 + stagger).min(total_t - 0.038).max(z0 + 0.028);
            (z0, z1)
        } else {
            (total_t + 0.005, total_t + 0.040 + stagger)
        }
    };

    let pad_z_span_for = |layer_name: &str| -> (f32, f32) {
        if layer_name == "F.Cu" {
            (total_t + 0.005, total_t + 0.048)
        } else if layer_name == "B.Cu" {
            (-0.048, -0.005)
        } else if let Some(layer) = project.stackup.copper_layer_by_name(layer_name) {
            let z0 = (layer.z_bottom_mm - 0.004).max(0.036);
            let z1 = (layer.z_top_mm + 0.004).min(total_t - 0.036).max(z0 + 0.032);
            (z0, z1)
        } else {
            (total_t + 0.005, total_t + 0.048)
        }
    };

    // 2. Per-zone copper pours/planes (each emitted as its own toggleable LayerMesh).
    cancel.check()?;
    for zone in &project.zones {
        if zone.is_keepout {
            continue;
        }
        let color = colors.layer_color(&zone.layer_name).to_rgba_f32();
        // Opaque slightly darkened pour shade so traces clearly stand out over same-layer pours
        let zone_color = [color[0] * 0.80, color[1] * 0.80, color[2] * 0.80, 1.0];
        let (z0, z1) = zone_z_span_for(&zone.layer_name);
        let polys = if !zone.filled_polygons.is_empty() {
            &zone.filled_polygons
        } else if zone.outline.len() >= 3 {
            std::slice::from_ref(&zone.outline)
        } else {
            continue;
        };

        let mut zone_mesh = MeshData::default();
        let mut mn = [f32::INFINITY; 2];
        let mut mx = [f32::NEG_INFINITY; 2];
        for poly in polys {
            for &[x, y] in poly {
                mn[0] = mn[0].min(x);
                mn[1] = mn[1].min(y);
                mx[0] = mx[0].max(x);
                mx[1] = mx[1].max(y);
            }
            zone_mesh.push_extruded_polygon(poly, z0, z1, zone_color);
        }
        if mn[0].is_finite() {
            pick_bounds.push((
                ElementId::Zone(zone.id),
                [mn[0], mn[1], z0],
                [mx[0], mx[1], z1],
            ));
        }
        if !zone_mesh.is_empty() {
            layer_meshes.push(LayerMesh {
                layer_name: zone.layer_name.clone(),
                is_substrate: false,
                is_copper: true,
                zone_id: Some(zone.id),
                net_id: Some(zone.net_id),
                mesh: zone_mesh,
            });
        }
    }

    // 3. Per-(copper-layer, net_id) meshes for traces, arcs, and pads so any power rail/net
    // can be highlighted instantaneously in 3D without rebuilding geometry.
    let mut cu_meshes: BTreeMap<(String, u32), MeshData> = BTreeMap::new();

    // Trace segments (watertight stadium capsule, strictly outward normals, micro Z-stagger)
    cancel.check()?;
    for seg in &project.segments {
        let (z0, z1) = trace_z_span_for(&seg.layer_name, seg.id);
        let color = colors.layer_color(&seg.layer_name).to_rgba_f32();
        let mesh = cu_meshes
            .entry((seg.layer_name.clone(), seg.net_id))
            .or_default();
        push_trace_capsule(mesh, seg.start_mm, seg.end_mm, seg.width_mm, z0, z1, color);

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

    // Trace arcs (discretized into 16 sub-capsules)
    cancel.check()?;
    for arc in &project.arcs {
        let (z0, z1) = trace_z_span_for(&arc.layer_name, arc.id.wrapping_add(10_000));
        let color = colors.layer_color(&arc.layer_name).to_rgba_f32();
        let mesh = cu_meshes
            .entry((arc.layer_name.clone(), arc.net_id))
            .or_default();
        let pts = discretize_arc_3pt(arc.start_mm, arc.mid_mm, arc.end_mm, 16);
        let mut mn = [f32::INFINITY; 2];
        let mut mx = [f32::NEG_INFINITY; 2];
        for w in pts.windows(2) {
            push_trace_capsule(mesh, w[0], w[1], arc.width_mm, z0, z1, color);
            for p in w {
                mn[0] = mn[0].min(p[0]);
                mn[1] = mn[1].min(p[1]);
                mx[0] = mx[0].max(p[0]);
                mx[1] = mx[1].max(p[1]);
            }
        }
        let hw = arc.width_mm * 0.5 + 0.08;
        if mn[0].is_finite() {
            pick_bounds.push((
                ElementId::Arc(arc.id),
                [mn[0] - hw, mn[1] - hw, z0 - 0.05],
                [mx[0] + hw, mx[1] + hw, z1 + 0.05],
            ));
        }
    }

    // Pads (respect rotation_deg, RoundRect/Oval/Circle/Rect shapes, proper B.Cu outward Z)
    let pad_color = colors.layer_color("Pads").to_rgba_f32();
    let drill_color = [0.07, 0.07, 0.09, 1.0];
    for pad in &project.pads {
        if pad.kind == PadKind::NpThruHole {
            continue;
        }
        let target_layers: Vec<String> =
            if pad.layers.iter().any(|l| l == "*.Cu") || pad.kind == PadKind::ThruHole {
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
        let hx = pad.size_mm[0] * 0.5;
        let hy = pad.size_mm[1] * 0.5;
        for lname in &target_layers {
            let (z0, z1) = pad_z_span_for(lname);
            p_z0 = p_z0.min(z0);
            p_z1 = p_z1.max(z1);
            let mesh = cu_meshes.entry((lname.clone(), pad.net_id)).or_default();
            match pad.shape {
                PadShape::Circle => {
                    let r = hx.min(hy);
                    mesh.push_cylinder(pad.pos_mm[0], pad.pos_mm[1], z0, z1, r, 24, pad_color);
                }
                PadShape::Oval => {
                    let r = hx.min(hy);
                    mesh.push_rotated_rounded_rect(
                        pad.pos_mm[0],
                        pad.pos_mm[1],
                        hx,
                        hy,
                        r,
                        pad.rotation_deg,
                        z0,
                        z1,
                        pad_color,
                    );
                }
                PadShape::RoundRect => {
                    let r = (hx.min(hy) * 0.35).min(0.25);
                    mesh.push_rotated_rounded_rect(
                        pad.pos_mm[0],
                        pad.pos_mm[1],
                        hx,
                        hy,
                        r,
                        pad.rotation_deg,
                        z0,
                        z1,
                        pad_color,
                    );
                }
                _ => {
                    mesh.push_rotated_rounded_rect(
                        pad.pos_mm[0],
                        pad.pos_mm[1],
                        hx,
                        hy,
                        0.0,
                        pad.rotation_deg,
                        z0,
                        z1,
                        pad_color,
                    );
                }
            }
        }

        // Thru-hole plated barrel + dark drill bore caps
        if pad.kind == PadKind::ThruHole && p_z0.is_finite() {
            let drill_r = pad
                .drill_mm
                .map(|d| d * 0.5)
                .unwrap_or_else(|| hx.min(hy) * 0.5)
                .max(0.12);
            let outer_r = (drill_r + 0.08).min(hx.min(hy));
            let barrel_mesh = cu_meshes
                .entry(("F.Cu".to_string(), pad.net_id))
                .or_default();
            barrel_mesh.push_annular_ring(
                pad.pos_mm[0],
                pad.pos_mm[1],
                p_z0,
                p_z1,
                drill_r,
                outer_r.max(drill_r + 0.04),
                20,
                pad_color,
            );
            // Dark drill bore caps sitting strictly ±0.001 outside outer pad faces
            barrel_mesh.push_cylinder(
                pad.pos_mm[0],
                pad.pos_mm[1],
                p_z1 - 0.002,
                p_z1 + 0.001,
                drill_r,
                20,
                drill_color,
            );
            barrel_mesh.push_cylinder(
                pad.pos_mm[0],
                pad.pos_mm[1],
                p_z0 - 0.001,
                p_z0 + 0.002,
                drill_r,
                20,
                drill_color,
            );
        }

        if p_z0.is_finite() {
            let extent = hx.max(hy);
            pick_bounds.push((
                ElementId::Pad(pad.id),
                [pad.pos_mm[0] - extent, pad.pos_mm[1] - extent, p_z0 - 0.02],
                [pad.pos_mm[0] + extent, pad.pos_mm[1] + extent, p_z1 + 0.05],
            ));
        }
    }

    // 4. Vias grouped by net_id (24-segment annular copper barrel + dark drill bore caps at ±0.001)
    let mut via_meshes: BTreeMap<u32, MeshData> = BTreeMap::new();
    let via_color = [0.85, 0.72, 0.36, 1.0];
    for via in &project.vias {
        let z_a = trace_z_span_for(&via.start_layer, 0);
        let z_b = trace_z_span_for(&via.end_layer, 0);
        let z0 = z_a.0.min(z_b.0) - 0.004;
        let z1 = z_a.1.max(z_b.1) + 0.004;
        let r_out = (via.size_mm * 0.5).max(0.15);
        let r_in = (via.drill_mm * 0.5).clamp(0.06, r_out * 0.85);
        let via_mesh = via_meshes.entry(via.net_id).or_default();
        via_mesh.push_annular_ring(via.pos_mm[0], via.pos_mm[1], z0, z1, r_in, r_out, 24, via_color);
        via_mesh.push_cylinder(via.pos_mm[0], via.pos_mm[1], z1 - 0.002, z1 + 0.001, r_in, 20, drill_color);
        via_mesh.push_cylinder(via.pos_mm[0], via.pos_mm[1], z0 - 0.001, z0 + 0.002, r_in, 20, drill_color);
        pick_bounds.push((
            ElementId::Via(via.id),
            [via.pos_mm[0] - r_out - 0.1, via.pos_mm[1] - r_out - 0.1, z0],
            [via.pos_mm[0] + r_out + 0.1, via.pos_mm[1] + r_out + 0.1, z1],
        ));
    }

    for ((name, nid), mesh) in cu_meshes {
        if mesh.is_empty() {
            continue;
        }
        layer_meshes.push(LayerMesh {
            layer_name: name,
            is_substrate: false,
            is_copper: true,
            zone_id: None,
            net_id: (nid != 0).then_some(nid),
            mesh,
        });
    }
    for (nid, via_mesh) in via_meshes {
        if via_mesh.is_empty() {
            continue;
        }
        layer_meshes.push(LayerMesh {
            layer_name: "Vias".to_string(),
            is_substrate: false,
            is_copper: true,
            zone_id: None,
            net_id: (nid != 0).then_some(nid),
            mesh: via_mesh,
        });
    }

    Ok((layer_meshes, pick_bounds))
}

/// Extrudes a single watertight CCW stadium/capsule between `a` and `b` with strictly outward normals.
fn push_trace_capsule(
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
    let r = (width * 0.5).max(0.04);
    if len < 1e-4 {
        mesh.push_cylinder(a[0], a[1], z0, z1, r, 16, color);
        return;
    }

    let base_angle = dy.atan2(dx);
    let half_segs = 8usize;
    let mut poly = Vec::with_capacity((half_segs + 1) * 2);

    // Semicircle around `b` from base_angle - PI/2 to base_angle + PI/2 (CCW)
    for i in 0..=half_segs {
        let ang = base_angle - std::f32::consts::FRAC_PI_2
            + (i as f32 / half_segs as f32) * std::f32::consts::PI;
        poly.push([b[0] + r * ang.cos(), b[1] + r * ang.sin()]);
    }
    // Semicircle around `a` from base_angle + PI/2 to base_angle + 3*PI/2 (CCW)
    for i in 0..=half_segs {
        let ang = base_angle + std::f32::consts::FRAC_PI_2
            + (i as f32 / half_segs as f32) * std::f32::consts::PI;
        poly.push([a[0] + r * ang.cos(), a[1] + r * ang.sin()]);
    }

    mesh.push_extruded_polygon(&poly, z0, z1, color);
}

fn discretize_arc_3pt(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], steps: usize) -> Vec<[f32; 2]> {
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
