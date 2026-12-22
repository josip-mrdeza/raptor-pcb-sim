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

/// Static geometry belonging to one PCB layer (substrate, copper, soldermask, silkscreen).
#[derive(Debug, Clone)]
pub struct LayerMesh {
    pub layer_name: String,
    pub is_substrate: bool,
    pub is_copper: bool,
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
