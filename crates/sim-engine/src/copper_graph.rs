//! Physical PCB copper topology extractor for distributed RLC MNA simulation.
//!
//! Decomposes each routed copper net into real physical RL branches from KiCad
//! `TraceSegment`s, `TraceArc`s, `Via`s, and `CopperZone` pours:
//! - Spatial endpoint snapping (`0.05 mm`)
//! - Mid-segment T-junction, pad, and via splitting
//! - Grover flat-conductor partial self-inductance & copper sheet resistance
//! - Copper zone spreading-resistance star hubs
//! - Unrouted island tie-ins so schematic connectivity is never silently broken
//! - Ground return-path copper branches (only GND anchor pads are node `0`)
//! - Exact degree-2 series-chain reduction preserving exact per-segment KCL current

use pcb_core::{CopperZone, ElementId, Pad, PadKind, PcbProject, TraceArc, TraceSegment, Via};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Copper electrical conductivity at 20 °C [S/m].
const SIGMA_CU: f64 = 5.8e7;
/// Spatial vertex snap tolerance [mm] for coincident copper endpoints.
const SNAP_MM: f32 = 0.05;
/// Default copper layer thickness [mm] when stackup omits a layer.
const DEFAULT_CU_THICK_MM: f64 = 0.035;

/// Single physical PCB copper element inside a (possibly series-reduced) `CopperBranch`.
#[derive(Debug, Clone)]
pub struct CopperMember {
    pub element_id: ElementId,
    /// Resistance of this individual segment/arc/via piece [Ω].
    pub r_ohm: f64,
    /// Cumulative resistance midpoint fraction in `[0, 1]` from `node_a` to `node_b` for `V(t)`.
    pub v_frac_mid: f64,
    /// `+1.0` if branch current (`node_a -> node_b`) flows from element start→end, `-1.0` if reversed.
    pub sign: f64,
}

/// Series-reduced RL copper branch between two pinned MNA nodes (`node_a -> node_b`).
#[derive(Debug, Clone)]
pub struct CopperBranch {
    pub net_id: u32,
    pub node_a: usize,
    pub node_b: usize,
    pub r_ohm: f64,
    pub l_h: f64,
    /// Non-empty for physical traces/arcs/vias; empty for zone spreading / PTH / virtual ties.
    pub members: Vec<CopperMember>,
    pub is_virtual: bool,
}

/// Complete distributed copper network across all PCB nets.
#[derive(Debug, Clone)]
pub struct CopperNetwork {
    /// Number of non-ground electrical nodes (`1..=num_nodes`); node `0` is `GND`.
    pub num_nodes: usize,
    pub node_to_net: Vec<u32>,
    pub net_primary_node: HashMap<u32, usize>,
    pub pad_to_node: HashMap<u32, usize>,
    pub branches: Vec<CopperBranch>,
}

struct LayerInfo {
    name_to_idx: HashMap<String, usize>,
    thickness_m: Vec<f64>,
    z_mm: Vec<f64>,
    count: usize,
}

impl LayerInfo {
    fn from_project(project: &PcbProject) -> Self {
        let cu_layers = project.stackup.copper_layers();
        let mut name_to_idx = HashMap::new();
        let mut thickness_m = Vec::new();
        let mut z_mm = Vec::new();
        if cu_layers.is_empty() {
            name_to_idx.insert("F.Cu".to_string(), 0);
            name_to_idx.insert("B.Cu".to_string(), 1);
            thickness_m.push(DEFAULT_CU_THICK_MM * 1e-3);
            thickness_m.push(DEFAULT_CU_THICK_MM * 1e-3);
            z_mm.push(1.6);
            z_mm.push(0.0);
        } else {
            for (i, l) in cu_layers.iter().enumerate() {
                name_to_idx.insert(l.name.clone(), i);
                let t_mm = if l.thickness_mm > 0.001 {
                    l.thickness_mm as f64
                } else {
                    DEFAULT_CU_THICK_MM
                };
                thickness_m.push(t_mm * 1e-3);
                z_mm.push(0.5 * (l.z_bottom_mm + l.z_top_mm) as f64);
            }
        }
        let count = thickness_m.len();
        Self {
            name_to_idx,
            thickness_m,
            z_mm,
            count,
        }
    }

    #[inline]
    fn idx(&self, name: &str) -> Option<usize> {
        self.name_to_idx.get(name).copied()
    }
}

#[derive(Clone)]
struct LocalEdge {
    u: usize,
    v: usize,
    r_ohm: f64,
    l_h: f64,
    element_id: Option<ElementId>,
    is_virtual: bool,
}

struct LocalVertex {
    layer: usize,
    pos: [f32; 2],
    pinned: bool,
    is_anchor: bool,
}

struct LocalNetResult {
    net_id: u32,
    is_ground: bool,
    num_local_nodes: usize,
    primary_local: usize,
    ground_locals: HashSet<usize>,
    pad_to_local: Vec<(u32, usize)>,
    branches: Vec<LocalBranch>,
}

struct LocalBranch {
    a: usize,
    b: usize,
    r_ohm: f64,
    l_h: f64,
    members: Vec<CopperMember>,
    is_virtual: bool,
}

/// Builds a physically grounded, series-reduced copper RL network in parallel across all nets.
pub fn build_copper_network(
    project: &PcbProject,
    ground_nets: &HashSet<u32>,
    gnd_anchor_pads: &HashSet<u32>,
) -> CopperNetwork {
    let layers = LayerInfo::from_project(project);

    let mut net_pads: HashMap<u32, Vec<&Pad>> = HashMap::new();
    let mut net_segs: HashMap<u32, Vec<&TraceSegment>> = HashMap::new();
    let mut net_arcs: HashMap<u32, Vec<&TraceArc>> = HashMap::new();
    let mut net_vias: HashMap<u32, Vec<&Via>> = HashMap::new();
    let mut net_zones: HashMap<u32, Vec<&CopperZone>> = HashMap::new();
    let mut all_nets_set: HashSet<u32> = HashSet::new();

    for p in &project.pads {
        if p.net_id != 0 {
            all_nets_set.insert(p.net_id);
            net_pads.entry(p.net_id).or_default().push(p);
        }
    }
    for s in &project.segments {
        if s.net_id != 0 {
            all_nets_set.insert(s.net_id);
            net_segs.entry(s.net_id).or_default().push(s);
        }
    }
    for a in &project.arcs {
        if a.net_id != 0 {
            all_nets_set.insert(a.net_id);
            net_arcs.entry(a.net_id).or_default().push(a);
        }
    }
    for v in &project.vias {
        if v.net_id != 0 {
            all_nets_set.insert(v.net_id);
            net_vias.entry(v.net_id).or_default().push(v);
        }
    }
    for z in &project.zones {
        if !z.is_keepout && z.net_id != 0 {
            all_nets_set.insert(z.net_id);
            net_zones.entry(z.net_id).or_default().push(z);
        }
    }

    let mut net_ids: Vec<u32> = all_nets_set.into_iter().collect();
    net_ids.sort_unstable();

    // Parallel per-net geometric copper graph extraction & series-chain reduction via Rayon.
    let local_results: Vec<LocalNetResult> = net_ids
        .par_iter()
        .map(|&net_id| {
            let pads = net_pads.get(&net_id).map(Vec::as_slice).unwrap_or(&[]);
            let segs = net_segs.get(&net_id).map(Vec::as_slice).unwrap_or(&[]);
            let arcs = net_arcs.get(&net_id).map(Vec::as_slice).unwrap_or(&[]);
            let vias = net_vias.get(&net_id).map(Vec::as_slice).unwrap_or(&[]);
            let zones = net_zones.get(&net_id).map(Vec::as_slice).unwrap_or(&[]);
            build_single_net(
                net_id,
                ground_nets.contains(&net_id),
                gnd_anchor_pads,
                &layers,
                pads,
                segs,
                arcs,
                vias,
                zones,
            )
        })
        .collect();

    // Deterministically stitch local graphs into global MNA node IDs (node 0 = GND).
    let mut node_to_net: Vec<u32> = vec![0];
    let mut net_primary_node: HashMap<u32, usize> = HashMap::new();
    let mut pad_to_node: HashMap<u32, usize> = HashMap::new();
    let mut branches: Vec<CopperBranch> = Vec::new();

    for res in local_results {
        let mut local_to_global = vec![0usize; res.num_local_nodes];
        for (l_idx, g_slot) in local_to_global.iter_mut().enumerate() {
            if res.is_ground && res.ground_locals.contains(&l_idx) {
                *g_slot = 0;
            } else {
                let g = node_to_net.len();
                node_to_net.push(res.net_id);
                *g_slot = g;
            }
        }

        let primary_g = if res.num_local_nodes > 0 {
            local_to_global[res.primary_local]
        } else {
            0
        };
        net_primary_node.insert(res.net_id, primary_g);

        for (pid, l_idx) in res.pad_to_local {
            pad_to_node.insert(pid, local_to_global[l_idx]);
        }

        for br in res.branches {
            let na = local_to_global[br.a];
            let nb = local_to_global[br.b];
            if na == nb {
                continue;
            }
            branches.push(CopperBranch {
                net_id: res.net_id,
                node_a: na,
                node_b: nb,
                r_ohm: br.r_ohm,
                l_h: br.l_h,
                members: br.members,
                is_virtual: br.is_virtual,
            });
        }
    }

    CopperNetwork {
        num_nodes: node_to_net.len().saturating_sub(1),
        node_to_net,
        net_primary_node,
        pad_to_node,
        branches,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_single_net(
    net_id: u32,
    is_ground: bool,
    gnd_anchor_pads: &HashSet<u32>,
    layers: &LayerInfo,
    pads: &[&Pad],
    segs: &[&TraceSegment],
    arcs: &[&TraceArc],
    vias: &[&Via],
    zones: &[&CopperZone],
) -> LocalNetResult {
    // Fast path for unrouted/synthetic nets (keeps analytical RLC unit tests 100% exact).
    if segs.is_empty() && arcs.is_empty() && vias.is_empty() && zones.is_empty() {
        let mut ground_locals = HashSet::new();
        if is_ground {
            ground_locals.insert(0);
        }
        return LocalNetResult {
            net_id,
            is_ground,
            num_local_nodes: 1,
            primary_local: 0,
            ground_locals,
            pad_to_local: pads.iter().map(|p| (p.id, 0)).collect(),
            branches: Vec::new(),
        };
    }

    let mut verts: Vec<LocalVertex> = Vec::new();
    let mut edges: Vec<LocalEdge> = Vec::new();
    let inv_snap = 1.0 / SNAP_MM;
    let mut spatial: HashMap<(usize, i32, i32), Vec<usize>> = HashMap::new();

    let cell_of = |p: [f32; 2]| -> (i32, i32) {
        ((p[0] * inv_snap).floor() as i32, (p[1] * inv_snap).floor() as i32)
    };

    let get_or_add = |layer: usize,
                      pos: [f32; 2],
                      pinned: bool,
                      is_anchor: bool,
                      verts: &mut Vec<LocalVertex>,
                      spatial: &mut HashMap<(usize, i32, i32), Vec<usize>>|
     -> usize {
        let (cx, cy) = cell_of(pos);
        let snap2 = SNAP_MM * SNAP_MM;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(bucket) = spatial.get(&(layer, cx + dx, cy + dy)) {
                    for &vid in bucket {
                        let vp = verts[vid].pos;
                        let ddx = vp[0] - pos[0];
                        let ddy = vp[1] - pos[1];
                        if ddx * ddx + ddy * ddy <= snap2 {
                            if pinned {
                                verts[vid].pinned = true;
                            }
                            if is_anchor {
                                verts[vid].is_anchor = true;
                            }
                            return vid;
                        }
                    }
                }
            }
        }
        let id = verts.len();
        verts.push(LocalVertex {
            layer,
            pos,
            pinned,
            is_anchor,
        });
        spatial.entry((layer, cx, cy)).or_default().push(id);
        id
    };

    // Step A: Add pad vertices (and PTH barrels for thru-hole pads).
    let mut pad_to_vert: Vec<(u32, usize)> = Vec::with_capacity(pads.len());
    let mut layer_entities: Vec<Vec<(usize, [f32; 2], f32)>> = vec![Vec::new(); layers.count];
    let mut has_explicit_anchor = false;
    let mut largest_pad: Option<(usize, f32)> = None;

    for &pad in pads {
        let pad_r = 0.5 * pad.size_mm[0].max(pad.size_mm[1]);
        let is_anc = is_ground && gnd_anchor_pads.contains(&pad.id);
        if is_anc {
            has_explicit_anchor = true;
        }

        let spanned_layers: Vec<usize> = if pad.kind == PadKind::ThruHole {
            (0..layers.count).collect()
        } else {
            let mut ls: Vec<usize> = pad
                .layers
                .iter()
                .filter_map(|ln| {
                    if ln == "*.Cu" {
                        Some(0)
                    } else {
                        layers.idx(ln)
                    }
                })
                .collect();
            ls.sort_unstable();
            ls.dedup();
            if ls.is_empty() { vec![0] } else { ls }
        };

        let mut prev_v: Option<(usize, usize)> = None;
        let mut primary_v: Option<usize> = None;
        for l_idx in spanned_layers {
            let v = get_or_add(l_idx, pad.pos_mm, true, is_anc, &mut verts, &mut spatial);
            if primary_v.is_none() {
                primary_v = Some(v);
            }
            layer_entities[l_idx].push((v, pad.pos_mm, pad_r));
            if let Some((pl, pv)) = prev_v
                && pv != v
            {
                let dz_m = ((layers.z_mm[pl] - layers.z_mm[l_idx]).abs() * 1e-3).max(0.1e-3);
                let r_drill_m = (pad.drill_mm.unwrap_or(0.8).max(0.2) * 0.5) as f64 * 1e-3;
                let t_plat_m = 0.025e-3_f64;
                let area_m2 = PI * ((r_drill_m + t_plat_m).powi(2) - r_drill_m.powi(2));
                let r_pth = (dz_m / (SIGMA_CU * area_m2)).clamp(2e-4, 0.05);
                edges.push(LocalEdge {
                    u: pv,
                    v,
                    r_ohm: r_pth,
                    l_h: 0.0,
                    element_id: None,
                    is_virtual: true,
                });
            }
            prev_v = Some((l_idx, v));
        }

        if let Some(pv) = primary_v {
            pad_to_vert.push((pad.id, pv));
            let area = pad.size_mm[0] * pad.size_mm[1];
            if largest_pad.is_none_or(|(_, a)| area > a) {
                largest_pad = Some((pv, area));
            }
        }
    }

    if is_ground
        && !has_explicit_anchor
        && let Some((pv, _)) = largest_pad
    {
        verts[pv].is_anchor = true;
    }

    // Step B: Add via vertices & plated barrel RL edges.
    for &via in vias {
        let l0 = layers.idx(&via.start_layer).unwrap_or(0);
        let l1 = layers.idx(&via.end_layer).unwrap_or(layers.count.saturating_sub(1));
        let (lo, hi) = (l0.min(l1), l0.max(l1));
        let via_r = 0.5 * via.size_mm.max(0.2);
        let r_drill_m = (via.drill_mm.max(0.1) * 0.5) as f64 * 1e-3;
        let t_plat_m = via.plating_thickness_mm.max(0.015) as f64 * 1e-3;
        let area_m2 = PI * ((r_drill_m + t_plat_m).powi(2) - r_drill_m.powi(2));

        let mut prev_v: Option<(usize, usize)> = None;
        for (l_idx, entities) in layer_entities.iter_mut().enumerate().take(hi + 1).skip(lo) {
            let v = get_or_add(l_idx, via.pos_mm, false, false, &mut verts, &mut spatial);
            entities.push((v, via.pos_mm, via_r));
            if let Some((pl, pv)) = prev_v
                && pv != v
            {
                let dz_m = ((layers.z_mm[pl] - layers.z_mm[l_idx]).abs() * 1e-3).max(0.1e-3);
                let r_via = (dz_m / (SIGMA_CU * area_m2)).clamp(2e-4, 2.0);
                let l_via =
                    (2e-7 * dz_m * (((4.0 * dz_m) / (2.0 * r_drill_m)).max(1.1).ln() + 1.0)).max(0.0);
                edges.push(LocalEdge {
                    u: pv,
                    v,
                    r_ohm: r_via,
                    l_h: l_via,
                    element_id: Some(ElementId::Via(via.id)),
                    is_virtual: false,
                });
            }
            prev_v = Some((l_idx, v));
        }
    }

    // Step C1: Register all segment & arc endpoints before mid-segment T-junction splitting.
    let mut seg_endpoints: Vec<(usize, usize, usize)> = Vec::with_capacity(segs.len());
    for &seg in segs {
        let l_idx = layers.idx(&seg.layer_name).unwrap_or(0);
        let u = get_or_add(l_idx, seg.start_mm, false, false, &mut verts, &mut spatial);
        let v = get_or_add(l_idx, seg.end_mm, false, false, &mut verts, &mut spatial);
        layer_entities[l_idx].push((u, seg.start_mm, seg.width_mm * 0.5));
        layer_entities[l_idx].push((v, seg.end_mm, seg.width_mm * 0.5));
        seg_endpoints.push((l_idx, u, v));
    }
    let mut arc_endpoints: Vec<(usize, usize, usize)> = Vec::with_capacity(arcs.len());
    for &arc in arcs {
        let l_idx = layers.idx(&arc.layer_name).unwrap_or(0);
        let u = get_or_add(l_idx, arc.start_mm, false, false, &mut verts, &mut spatial);
        let v = get_or_add(l_idx, arc.end_mm, false, false, &mut verts, &mut spatial);
        layer_entities[l_idx].push((u, arc.start_mm, arc.width_mm * 0.5));
        layer_entities[l_idx].push((v, arc.end_mm, arc.width_mm * 0.5));
        arc_endpoints.push((l_idx, u, v));
    }

    // Step C2: Build segment edges with mid-segment T-junction / pad / via splitting.
    for (si, &seg) in segs.iter().enumerate() {
        let (l_idx, u_start, v_end) = seg_endpoints[si];
        if u_start == v_end {
            continue;
        }
        let p0 = seg.start_mm;
        let p1 = seg.end_mm;
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len_mm = (dx * dx + dy * dy).sqrt();
        if len_mm < 1e-4 {
            continue;
        }
        let ab2 = dx * dx + dy * dy;
        let min_x = p0[0].min(p1[0]);
        let max_x = p0[0].max(p1[0]);
        let min_y = p0[1].min(p1[1]);
        let max_y = p0[1].max(p1[1]);
        let half_w = seg.width_mm.max(0.05) * 0.5;

        let mut splits: Vec<(f32, usize)> = Vec::new();
        for &(ev, ep, er) in &layer_entities[l_idx] {
            if ev == u_start || ev == v_end {
                continue;
            }
            let tol = half_w + er + 0.05;
            if ep[0] < min_x - tol || ep[0] > max_x + tol || ep[1] < min_y - tol || ep[1] > max_y + tol {
                continue;
            }
            let t = ((ep[0] - p0[0]) * dx + (ep[1] - p0[1]) * dy) / ab2;
            if t <= 0.01 || t >= 0.99 {
                continue;
            }
            let qx = p0[0] + t * dx;
            let qy = p0[1] + t * dy;
            let d2 = (ep[0] - qx).powi(2) + (ep[1] - qy).powi(2);
            if d2 <= tol * tol {
                splits.push((t, ev));
            }
        }
        splits.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Deduplicate splits landing on the same vertex or within dt < 0.01.
        let mut chain: Vec<(f32, usize)> = Vec::with_capacity(splits.len() + 2);
        chain.push((0.0, u_start));
        for (t, ev) in splits {
            if chain.last().is_some_and(|&(pt, pv)| pv == ev || (t - pt) < 0.01) {
                continue;
            }
            chain.push((t, ev));
        }
        chain.push((1.0, v_end));

        let t_cu_m = layers.thickness_m[l_idx];
        let w_m = seg.width_mm.max(0.05) as f64 * 1e-3;
        for pair in chain.windows(2) {
            let (t0, a) = pair[0];
            let (t1, b) = pair[1];
            if a == b {
                continue;
            }
            let sub_len_m = (len_mm * (t1 - t0)) as f64 * 1e-3;
            let (r_ohm, l_h) = trace_rl(sub_len_m, w_m, t_cu_m);
            edges.push(LocalEdge {
                u: a,
                v: b,
                r_ohm,
                l_h,
                element_id: Some(ElementId::Segment(seg.id)),
                is_virtual: false,
            });
        }
    }

    // Step C3: Build TraceArc edges.
    for (ai, &arc) in arcs.iter().enumerate() {
        let (l_idx, u, v) = arc_endpoints[ai];
        if u == v {
            continue;
        }
        let len_mm = arc_length_mm(arc.start_mm, arc.mid_mm, arc.end_mm);
        let t_cu_m = layers.thickness_m[l_idx];
        let w_m = arc.width_mm.max(0.05) as f64 * 1e-3;
        let (r_ohm, l_h) = trace_rl(len_mm as f64 * 1e-3, w_m, t_cu_m);
        edges.push(LocalEdge {
            u,
            v,
            r_ohm,
            l_h,
            element_id: Some(ElementId::Arc(arc.id)),
            is_virtual: false,
        });
    }

    // Step D: Connect copper zones via sheet-spreading resistance star hubs.
    for &zone in zones {
        let Some(l_idx) = layers.idx(&zone.layer_name) else {
            continue;
        };
        let polys: &[Vec<[f32; 2]>] = if !zone.filled_polygons.is_empty() {
            &zone.filled_polygons
        } else if zone.outline.len() >= 3 {
            std::slice::from_ref(&zone.outline)
        } else {
            continue;
        };

        let mut attached: Vec<usize> = Vec::new();
        for (vid, vtx) in verts.iter().enumerate() {
            if vtx.layer != l_idx {
                continue;
            }
            if polys.iter().any(|poly| point_in_poly_f32(vtx.pos[0], vtx.pos[1], poly)) {
                attached.push(vid);
            }
        }
        if attached.len() < 2 {
            continue;
        }
        let (mut cx, mut cy) = (0.0f64, 0.0f64);
        for &vid in &attached {
            cx += verts[vid].pos[0] as f64;
            cy += verts[vid].pos[1] as f64;
        }
        cx /= attached.len() as f64;
        cy /= attached.len() as f64;
        let hub_id = verts.len();
        verts.push(LocalVertex {
            layer: l_idx,
            pos: [cx as f32, cy as f32],
            pinned: true,
            is_anchor: false,
        });
        let r_sheet = 1.0 / (SIGMA_CU * layers.thickness_m[l_idx]);
        for &vid in &attached {
            let d_mm = ((verts[vid].pos[0] as f64 - cx).hypot(verts[vid].pos[1] as f64 - cy)).max(0.25);
            let r_eff_mm = 0.5f64;
            let r_spread = (r_sheet * ((d_mm / r_eff_mm).max(2.0).ln() / (2.0 * PI))).clamp(5e-4, 0.5);
            edges.push(LocalEdge {
                u: vid,
                v: hub_id,
                r_ohm: r_spread,
                l_h: 0.0,
                element_id: None,
                is_virtual: true,
            });
        }
    }

    let n_verts = verts.len();
    if n_verts == 0 {
        return LocalNetResult {
            net_id,
            is_ground,
            num_local_nodes: 1,
            primary_local: 0,
            ground_locals: if is_ground { [0].into_iter().collect() } else { HashSet::new() },
            pad_to_local: pads.iter().map(|p| (p.id, 0)).collect(),
            branches: Vec::new(),
        };
    }

    // Step E: Tie disconnected same-net islands together via virtual 1 mΩ bridges.
    let mut parent: Vec<usize> = (0..n_verts).collect();
    let find = |mut x: usize, parent: &mut [usize]| -> usize {
        let mut r = x;
        while parent[r] != r {
            r = parent[r];
        }
        while parent[x] != r {
            let p = parent[x];
            parent[x] = r;
            x = p;
        }
        r
    };
    for e in &edges {
        let ra = find(e.u, &mut parent);
        let rb = find(e.v, &mut parent);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut comp_members: HashMap<usize, Vec<usize>> = HashMap::new();
    for v in 0..n_verts {
        let r = find(v, &mut parent);
        comp_members.entry(r).or_default().push(v);
    }
    if comp_members.len() > 1 {
        let mut comps: Vec<Vec<usize>> = comp_members.into_values().collect();
        comps.sort_by_key(|m| {
            let has_anc = m.iter().any(|&v| verts[v].is_anchor);
            let n_pin = m.iter().filter(|&&v| verts[v].pinned).count();
            (std::cmp::Reverse(has_anc as u8), std::cmp::Reverse(n_pin), std::cmp::Reverse(m.len()))
        });
        let main_comp = &comps[0];
        for other in &comps[1..] {
            let mut best = (other[0], main_comp[0], f32::INFINITY);
            for &uo in other.iter().take(32) {
                let po = verts[uo].pos;
                for &um in main_comp.iter().take(64) {
                    let pm = verts[um].pos;
                    let d2 = (po[0] - pm[0]).powi(2) + (po[1] - pm[1]).powi(2);
                    if d2 < best.2 {
                        best = (uo, um, d2);
                    }
                }
            }
            edges.push(LocalEdge {
                u: best.0,
                v: best.1,
                r_ohm: 1e-3,
                l_h: 0.0,
                element_id: None,
                is_virtual: true,
            });
        }
    }

    // Step F: Exact degree-2 series-chain reduction between pinned vertices.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    for (ei, e) in edges.iter().enumerate() {
        adj[e.u].push(ei);
        adj[e.v].push(ei);
    }
    for (v, vtx) in verts.iter_mut().enumerate() {
        if vtx.is_anchor || adj[v].len() != 2 {
            vtx.pinned = true;
        } else {
            let e0 = &edges[adj[v][0]];
            let e1 = &edges[adj[v][1]];
            if e0.is_virtual != e1.is_virtual {
                vtx.pinned = true;
            }
        }
    }

    let mut vert_to_local: Vec<Option<usize>> = vec![None; n_verts];
    let mut num_local_nodes = 0usize;
    let mut alloc_local = |v: usize| -> usize {
        if let Some(l) = vert_to_local[v] {
            return l;
        }
        let l = num_local_nodes;
        num_local_nodes += 1;
        vert_to_local[v] = Some(l);
        l
    };

    let mut ground_locals = HashSet::new();
    for (v, vtx) in verts.iter().enumerate() {
        if vtx.pinned {
            let l = alloc_local(v);
            if is_ground && vtx.is_anchor {
                ground_locals.insert(l);
            }
        }
    }

    let mut visited = vec![false; edges.len()];
    let mut branches = Vec::new();

    // Walk maximal chains starting from every pinned vertex.
    for start_v in 0..n_verts {
        if !verts[start_v].pinned {
            continue;
        }
        for &first_ei in &adj[start_v] {
            if visited[first_ei] {
                continue;
            }
            let mut chain_edges: Vec<(usize, f64)> = Vec::new();
            let mut cur_v = start_v;
            let mut cur_ei = first_ei;
            loop {
                visited[cur_ei] = true;
                let e = &edges[cur_ei];
                let (next_v, sign) = if e.u == cur_v {
                    (e.v, 1.0)
                } else {
                    (e.u, -1.0)
                };
                chain_edges.push((cur_ei, sign));
                cur_v = next_v;
                if verts[cur_v].pinned {
                    break;
                }
                let next_opt = adj[cur_v].iter().copied().find(|&ei| !visited[ei]);
                let Some(ne) = next_opt else {
                    break;
                };
                cur_ei = ne;
            }

            let la = alloc_local(start_v);
            let lb = alloc_local(cur_v);
            if la == lb {
                continue;
            }
            let r_tot: f64 = chain_edges.iter().map(|&(ei, _)| edges[ei].r_ohm).sum();
            let l_tot: f64 = chain_edges.iter().map(|&(ei, _)| edges[ei].l_h).sum();
            let is_virtual = edges[first_ei].is_virtual;
            let mut cum_r = 0.0f64;
            let mut members = Vec::new();
            let r_denom = r_tot.max(1e-12);
            for (ei, sign) in chain_edges {
                let e = &edges[ei];
                if let Some(eid) = e.element_id {
                    members.push(CopperMember {
                        element_id: eid,
                        r_ohm: e.r_ohm,
                        v_frac_mid: ((cum_r + 0.5 * e.r_ohm) / r_denom).clamp(0.0, 1.0),
                        sign,
                    });
                }
                cum_r += e.r_ohm;
            }
            branches.push(LocalBranch {
                a: la,
                b: lb,
                r_ohm: r_tot.max(1e-4),
                l_h: l_tot.max(0.0),
                members,
                is_virtual,
            });
        }
    }

    // Handle any isolated pure cycles with no pinned vertex by pinning one vertex.
    for ei in 0..edges.len() {
        if visited[ei] {
            continue;
        }
        let anchor_v = edges[ei].u;
        verts[anchor_v].pinned = true;
        let la = alloc_local(anchor_v);
        let mut chain_edges = Vec::new();
        let mut cur_v = anchor_v;
        let mut cur_ei = ei;
        loop {
            visited[cur_ei] = true;
            let e = &edges[cur_ei];
            let (next_v, sign) = if e.u == cur_v { (e.v, 1.0) } else { (e.u, -1.0) };
            chain_edges.push((cur_ei, sign));
            cur_v = next_v;
            if cur_v == anchor_v || verts[cur_v].pinned {
                break;
            }
            let Some(ne) = adj[cur_v].iter().copied().find(|&x| !visited[x]) else {
                break;
            };
            cur_ei = ne;
        }
        let lb = alloc_local(cur_v);
        if la != lb {
            let r_tot: f64 = chain_edges.iter().map(|&(x, _)| edges[x].r_ohm).sum();
            let l_tot: f64 = chain_edges.iter().map(|&(x, _)| edges[x].l_h).sum();
            let mut cum_r = 0.0;
            let r_denom = r_tot.max(1e-12);
            let mut members = Vec::new();
            for (x, sign) in chain_edges {
                let e = &edges[x];
                if let Some(eid) = e.element_id {
                    members.push(CopperMember {
                        element_id: eid,
                        r_ohm: e.r_ohm,
                        v_frac_mid: ((cum_r + 0.5 * e.r_ohm) / r_denom).clamp(0.0, 1.0),
                        sign,
                    });
                }
                cum_r += e.r_ohm;
            }
            branches.push(LocalBranch {
                a: la,
                b: lb,
                r_ohm: r_tot.max(1e-4),
                l_h: l_tot.max(0.0),
                members,
                is_virtual: edges[ei].is_virtual,
            });
        }
    }

    if num_local_nodes == 0 {
        num_local_nodes = 1;
    }

    let primary_local = ground_locals
        .iter()
        .next()
        .copied()
        .or_else(|| pad_to_vert.first().and_then(|&(_, v)| vert_to_local[v]))
        .unwrap_or(0);

    let pad_to_local: Vec<(u32, usize)> = pad_to_vert
        .into_iter()
        .map(|(pid, v)| (pid, vert_to_local[v].unwrap_or(primary_local)))
        .collect();

    LocalNetResult {
        net_id,
        is_ground,
        num_local_nodes,
        primary_local,
        ground_locals,
        pad_to_local,
        branches,
    }
}

/// Computes PCB trace `(R [Ω], L [H])` using copper conductivity and Grover flat-conductor formula.
#[inline]
fn trace_rl(len_m: f64, width_m: f64, cu_thick_m: f64) -> (f64, f64) {
    let l = len_m.max(1e-5);
    let w = width_m.max(5e-5);
    let t = cu_thick_m.max(5e-6);
    let r = (l / (SIGMA_CU * w * t)).clamp(1e-4, 1e3);
    let ind = (2e-7 * l * (((2.0 * l) / (w + t)).max(1.0).ln() + 0.5)).max(0.0);
    (r, ind)
}

fn arc_length_mm(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) -> f32 {
    let d = 2.0 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
    if d.abs() < 1e-6 {
        return (p0[0] - p1[0]).hypot(p0[1] - p1[1]) + (p1[0] - p2[0]).hypot(p1[1] - p2[1]);
    }
    let p0_sq = p0[0] * p0[0] + p0[1] * p0[1];
    let p1_sq = p1[0] * p1[0] + p1[1] * p1[1];
    let p2_sq = p2[0] * p2[0] + p2[1] * p2[1];
    let cx = (p0_sq * (p1[1] - p2[1]) + p1_sq * (p2[1] - p0[1]) + p2_sq * (p0[1] - p1[1])) / d;
    let cy = (p0_sq * (p2[0] - p1[0]) + p1_sq * (p0[0] - p2[0]) + p2_sq * (p1[0] - p0[0])) / d;
    let r = (p0[0] - cx).hypot(p0[1] - cy);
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
        tau - span_ccw
    };
    (r * sweep.abs()).max(1e-3)
}

fn point_in_poly_f32(x: f32, y: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect =
            ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}
