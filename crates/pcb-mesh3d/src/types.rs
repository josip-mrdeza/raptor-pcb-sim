use crate::picking::BvhPicker;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use pcb_core::{ElementId, ModelSource};

/// GPU-ready interleaved vertex used across board substrate, copper layers, and 3D packages.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

impl Vertex {
    pub const fn new(pos: [f32; 3], normal: [f32; 3], color: [f32; 4]) -> Self {
        Self { pos, normal, color }
    }
}

/// Indexed triangle mesh in local coordinates (mm, Z-up).
#[derive(Debug, Clone, Default)]
pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty() || self.vertices.is_empty()
    }

    pub fn push_tri(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], color: [f32; 4]) {
        let va = Vec3::from_array(a);
        let vb = Vec3::from_array(b);
        let vc = Vec3::from_array(c);
        let n = (vb - va).cross(vc - va).normalize_or_zero().to_array();
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex::new(a, n, color));
        self.vertices.push(Vertex::new(b, n, color));
        self.vertices.push(Vertex::new(c, n, color));
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    pub fn push_quad(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        d: [f32; 3],
        color: [f32; 4],
    ) {
        let va = Vec3::from_array(a);
        let vb = Vec3::from_array(b);
        let vc = Vec3::from_array(c);
        let n = (vb - va).cross(vc - va).normalize_or_zero().to_array();
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex::new(a, n, color));
        self.vertices.push(Vertex::new(b, n, color));
        self.vertices.push(Vertex::new(c, n, color));
        self.vertices.push(Vertex::new(d, n, color));
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Appends an axis-aligned box spanning `[min_x..max_x, min_y..max_y, min_z..max_z]`.
    pub fn push_box(&mut self, min: [f32; 3], max: [f32; 3], color: [f32; 4]) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        // +Z top
        self.push_quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], color);
        // -Z bottom
        self.push_quad([x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0], color);
        // +Y
        self.push_quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], color);
        // -Y
        self.push_quad([x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y0, z0], color);
        // +X
        self.push_quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], color);
        // -X
        self.push_quad([x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], color);
    }

    /// Appends a vertical cylinder along Z centered at `(cx, cy)` from `z0` to `z1`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_cylinder(
        &mut self,
        cx: f32,
        cy: f32,
        z0: f32,
        z1: f32,
        radius: f32,
        segments: usize,
        color: [f32; 4],
    ) {
        let segs = segments.max(6);
        let top_center = self.vertices.len() as u32;
        self.vertices.push(Vertex::new([cx, cy, z1], [0.0, 0.0, 1.0], color));
        let bot_center = self.vertices.len() as u32;
        self.vertices.push(Vertex::new([cx, cy, z0], [0.0, 0.0, -1.0], color));

        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = [cx + radius * c0, cy + radius * s0];
            let p1 = [cx + radius * c1, cy + radius * s1];

            // Top cap
            let t0 = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p0[0], p0[1], z1], [0.0, 0.0, 1.0], color));
            let t1 = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p1[0], p1[1], z1], [0.0, 0.0, 1.0], color));
            self.indices.extend_from_slice(&[top_center, t0, t1]);

            // Bottom cap
            let b0 = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p0[0], p0[1], z0], [0.0, 0.0, -1.0], color));
            let b1 = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p1[0], p1[1], z0], [0.0, 0.0, -1.0], color));
            self.indices.extend_from_slice(&[bot_center, b1, b0]);

            // Side quad with smooth radial normals
            let n0 = [c0, s0, 0.0];
            let n1 = [c1, s1, 0.0];
            let sb = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p0[0], p0[1], z0], n0, color));
            self.vertices.push(Vertex::new([p1[0], p1[1], z0], n1, color));
            self.vertices.push(Vertex::new([p1[0], p1[1], z1], n1, color));
            self.vertices.push(Vertex::new([p0[0], p0[1], z1], n0, color));
            self.indices
                .extend_from_slice(&[sb, sb + 1, sb + 2, sb, sb + 2, sb + 3]);
        }
    }

    /// Appends a closed CCW 2D polygon extruded between `z0` and `z1` with strictly outward normals.
    pub fn push_extruded_polygon(
        &mut self,
        poly: &[[f32; 2]],
        z0: f32,
        z1: f32,
        color: [f32; 4],
    ) {
        if poly.len() < 3 {
            return;
        }
        let mut ccw: Vec<[f32; 2]> = poly.to_vec();
        if polygon_signed_area(&ccw) < 0.0 {
            ccw.reverse();
        }
        let mut flat = Vec::with_capacity(ccw.len() * 2);
        for &[x, y] in &ccw {
            flat.push(x as f64);
            flat.push(y as f64);
        }
        if let Ok(tris) = earcutr::earcut(&flat, &[], 2) {
            let pt = |i: usize| -> [f32; 2] { ccw[i] };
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
                self.push_tri_with_normal(
                    [p0[0], p0[1], z1],
                    [p1[0], p1[1], z1],
                    [p2[0], p2[1], z1],
                    [0.0, 0.0, 1.0],
                    color,
                );
                // Bottom (-Z)
                self.push_tri_with_normal(
                    [p0[0], p0[1], z0],
                    [p2[0], p2[1], z0],
                    [p1[0], p1[1], z0],
                    [0.0, 0.0, -1.0],
                    color,
                );
            }
        }
        // Outward side walls
        let n = ccw.len();
        for i in 0..n {
            let a = ccw[i];
            let b = ccw[(i + 1) % n];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-6 {
                continue;
            }
            let norm = [dy / len, -dx / len, 0.0];
            let base = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([a[0], a[1], z0], norm, color));
            self.vertices.push(Vertex::new([b[0], b[1], z0], norm, color));
            self.vertices.push(Vertex::new([b[0], b[1], z1], norm, color));
            self.vertices.push(Vertex::new([a[0], a[1], z1], norm, color));
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    pub fn push_tri_with_normal(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        c: [f32; 3],
        normal: [f32; 3],
        color: [f32; 4],
    ) {
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex::new(a, normal, color));
        self.vertices.push(Vertex::new(b, normal, color));
        self.vertices.push(Vertex::new(c, normal, color));
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    /// Appends a vertical annular ring along Z centered at `(cx, cy)` from `z0` to `z1`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_annular_ring(
        &mut self,
        cx: f32,
        cy: f32,
        z0: f32,
        z1: f32,
        inner_r: f32,
        outer_r: f32,
        segments: usize,
        color: [f32; 4],
    ) {
        let r_in = inner_r.max(0.0);
        let r_out = outer_r.max(r_in + 1e-4);
        if r_in <= 1e-4 {
            self.push_cylinder(cx, cy, z0, z1, r_out, segments, color);
            return;
        }
        let segs = segments.max(12);
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();

            let i0 = [cx + r_in * c0, cy + r_in * s0];
            let i1 = [cx + r_in * c1, cy + r_in * s1];
            let o0 = [cx + r_out * c0, cy + r_out * s0];
            let o1 = [cx + r_out * c1, cy + r_out * s1];

            // Top (+Z)
            let tb = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([i0[0], i0[1], z1], [0.0, 0.0, 1.0], color));
            self.vertices.push(Vertex::new([o0[0], o0[1], z1], [0.0, 0.0, 1.0], color));
            self.vertices.push(Vertex::new([o1[0], o1[1], z1], [0.0, 0.0, 1.0], color));
            self.vertices.push(Vertex::new([i1[0], i1[1], z1], [0.0, 0.0, 1.0], color));
            self.indices
                .extend_from_slice(&[tb, tb + 1, tb + 2, tb, tb + 2, tb + 3]);

            // Bottom (-Z)
            let bb = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([i0[0], i0[1], z0], [0.0, 0.0, -1.0], color));
            self.vertices.push(Vertex::new([i1[0], i1[1], z0], [0.0, 0.0, -1.0], color));
            self.vertices.push(Vertex::new([o1[0], o1[1], z0], [0.0, 0.0, -1.0], color));
            self.vertices.push(Vertex::new([o0[0], o0[1], z0], [0.0, 0.0, -1.0], color));
            self.indices
                .extend_from_slice(&[bb, bb + 1, bb + 2, bb, bb + 2, bb + 3]);

            // Outer wall
            let ob = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([o0[0], o0[1], z0], [c0, s0, 0.0], color));
            self.vertices.push(Vertex::new([o1[0], o1[1], z0], [c1, s1, 0.0], color));
            self.vertices.push(Vertex::new([o1[0], o1[1], z1], [c1, s1, 0.0], color));
            self.vertices.push(Vertex::new([o0[0], o0[1], z1], [c0, s0, 0.0], color));
            self.indices
                .extend_from_slice(&[ob, ob + 1, ob + 2, ob, ob + 2, ob + 3]);

            // Inner wall (inward radial normals)
            let ib = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([i1[0], i1[1], z0], [-c1, -s1, 0.0], color));
            self.vertices.push(Vertex::new([i0[0], i0[1], z0], [-c0, -s0, 0.0], color));
            self.vertices.push(Vertex::new([i0[0], i0[1], z1], [-c0, -s0, 0.0], color));
            self.vertices.push(Vertex::new([i1[0], i1[1], z1], [-c1, -s1, 0.0], color));
            self.indices
                .extend_from_slice(&[ib, ib + 1, ib + 2, ib, ib + 2, ib + 3]);
        }
    }

    /// Appends inward-facing cylindrical bore wall lining a drilled hole.
    #[allow(clippy::too_many_arguments)]
    pub fn push_hole_wall(
        &mut self,
        cx: f32,
        cy: f32,
        z0: f32,
        z1: f32,
        radius: f32,
        segments: usize,
        color: [f32; 4],
    ) {
        let segs = segments.max(12);
        for i in 0..segs {
            let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = [cx + radius * c0, cy + radius * s0];
            let p1 = [cx + radius * c1, cy + radius * s1];
            let b = self.vertices.len() as u32;
            self.vertices.push(Vertex::new([p1[0], p1[1], z0], [-c1, -s1, 0.0], color));
            self.vertices.push(Vertex::new([p0[0], p0[1], z0], [-c0, -s0, 0.0], color));
            self.vertices.push(Vertex::new([p0[0], p0[1], z1], [-c0, -s0, 0.0], color));
            self.vertices.push(Vertex::new([p1[0], p1[1], z1], [-c1, -s1, 0.0], color));
            self.indices
                .extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
    }

    /// Appends a rounded rectangle extruded from `z0` to `z1`, rotated CCW by `rot_deg`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_rotated_rounded_rect(
        &mut self,
        cx: f32,
        cy: f32,
        hx: f32,
        hy: f32,
        corner_r: f32,
        rot_deg: f32,
        z0: f32,
        z1: f32,
        color: [f32; 4],
    ) {
        let r = corner_r.clamp(0.0, hx.min(hy));
        let (sr, cr) = rot_deg.to_radians().sin_cos();
        let xform = |lx: f32, ly: f32| -> [f32; 2] {
            [cx + lx * cr - ly * sr, cy + lx * sr + ly * cr]
        };

        let mut poly = Vec::new();
        if r < 1e-3 {
            poly.push(xform(-hx, -hy));
            poly.push(xform(hx, -hy));
            poly.push(xform(hx, hy));
            poly.push(xform(-hx, hy));
        } else {
            let corners = [
                (hx - r, -hy + r, -std::f32::consts::FRAC_PI_2),
                (hx - r, hy - r, 0.0),
                (-hx + r, hy - r, std::f32::consts::FRAC_PI_2),
                (-hx + r, -hy + r, std::f32::consts::PI),
            ];
            let steps = 4usize;
            for (ox, oy, a_start) in corners {
                for s in 0..=steps {
                    let a = a_start + (s as f32 / steps as f32) * std::f32::consts::FRAC_PI_2;
                    poly.push(xform(ox + r * a.cos(), oy + r * a.sin()));
                }
            }
        }
        self.push_extruded_polygon(&poly, z0, z1, color);
    }

    pub fn append(&mut self, other: &MeshData) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    pub fn local_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for k in 0..3 {
                mn[k] = mn[k].min(v.pos[k]);
                mx[k] = mx[k].max(v.pos[k]);
            }
        }
        if !mn[0].is_finite() {
            ([0.0; 3], [0.0; 3])
        } else {
            (mn, mx)
        }
    }
}

pub(crate) fn polygon_signed_area(poly: &[[f32; 2]]) -> f32 {
    let mut sum = 0.0;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Static geometry belonging to one PCB layer (substrate, copper, soldermask, silkscreen)
/// or an individual copper pour/plane (`zone_id = Some(id)`).
#[derive(Debug, Clone)]
pub struct LayerMesh {
    pub layer_name: String,
    pub is_substrate: bool,
    pub is_copper: bool,
    pub zone_id: Option<u32>,
    pub net_id: Option<u32>,
    pub mesh: MeshData,
}

/// Instanced 3D component placement referencing a deduplicated mesh in `AssembledScene::meshes`.
#[derive(Debug, Clone)]
pub struct ModelInstance {
    pub mesh_idx: usize,
    pub transform: Mat4,
    pub element_id: ElementId,
    pub tint: [f32; 4],
    pub layer_name: String,
    pub net_id: u32,
    pub source: ModelSource,
}

/// Complete 3D assembled PCB ready for GPU upload and interactive ray picking.
#[derive(Debug, Clone, Default)]
pub struct AssembledScene {
    pub layer_meshes: Vec<LayerMesh>,
    /// Deduplicated component / feature meshes referenced by `instances`.
    pub component_meshes: Vec<MeshData>,
    pub instances: Vec<ModelInstance>,
    /// Per-element meshes for crisp selection highlight rendering (`ElementId` -> highlight boxes).
    pub element_bounds: Vec<(ElementId, [f32; 3], [f32; 3])>,
    pub picker: BvhPicker,
    pub board_min_mm: [f32; 2],
    pub board_max_mm: [f32; 2],
    pub board_thickness_mm: f32,
}

impl AssembledScene {
    /// Writes each footprint's resolved `ModelSource` (`Embedded`, `ExternalFile`, `ProceduralIpc`,
    /// `Placeholder`) back onto `project.footprints` so Explorer badges match actual loaded geometry.
    pub fn sync_footprint_sources(&self, project: &mut pcb_core::PcbProject) {
        for inst in &self.instances {
            if let ElementId::Footprint(fid) = inst.element_id
                && let Some(fp) = project.footprints.iter_mut().find(|f| f.id == fid)
            {
                fp.model_source = inst.source;
            }
        }
    }
}
