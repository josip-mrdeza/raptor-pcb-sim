use crate::boundary::BoundaryConditions;
use crate::color::HexColor;
use crate::materials::MaterialId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

/// Right-handed Z-up coordinate system in millimeters:
/// - `x_world = x_kicad`
/// - `y_world = -y_kicad`
/// - `z = 0.0` at board bottom surface, `z = stackup.total_thickness_mm` at top surface.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PcbProject {
    pub name: String,
    pub source_pcb_path: Option<PathBuf>,
    pub source_sch_path: Option<PathBuf>,
    pub kicad_version: u32,
    pub generator: String,
    pub generator_version: String,
    pub stackup: Stackup,
    pub outline: BoardOutline,
    pub nets: Vec<Net>,
    pub footprints: Vec<Footprint>,
    pub pads: Vec<Pad>,
    pub segments: Vec<TraceSegment>,
    pub arcs: Vec<TraceArc>,
    pub vias: Vec<Via>,
    pub zones: Vec<CopperZone>,
    pub embedded_assets: HashMap<String, EmbeddedAsset>,
    pub boundary_conditions: BoundaryConditions,
    pub warnings: Vec<String>,
}

impl PcbProject {
    /// Returns board bounding box `(min_xy, max_xy)` in world mm.
    pub fn board_bounds_mm(&self) -> ([f32; 2], [f32; 2]) {
        if !self.outline.outer.is_empty() {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for &[x, y] in &self.outline.outer {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            return ([min_x, min_y], [max_x, max_y]);
        }
        // Fallback from segments/pads/footprints
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for seg in &self.segments {
            for p in [seg.start_mm, seg.end_mm] {
                min_x = min_x.min(p[0] - seg.width_mm);
                min_y = min_y.min(p[1] - seg.width_mm);
                max_x = max_x.max(p[0] + seg.width_mm);
                max_y = max_y.max(p[1] + seg.width_mm);
            }
        }
        for fp in &self.footprints {
            min_x = min_x.min(fp.pos_mm[0] - 2.0);
            min_y = min_y.min(fp.pos_mm[1] - 2.0);
            max_x = max_x.max(fp.pos_mm[0] + 2.0);
            max_y = max_y.max(fp.pos_mm[1] + 2.0);
        }
        if min_x.is_finite() {
            ([min_x, min_y], [max_x, max_y])
        } else {
            ([0.0, 0.0], [60.0, 40.0])
        }
    }

    pub fn board_center_mm(&self) -> [f32; 3] {
        let (min_xy, max_xy) = self.board_bounds_mm();
        [
            0.5 * (min_xy[0] + max_xy[0]),
            0.5 * (min_xy[1] + max_xy[1]),
            0.5 * self.stackup.total_thickness_mm,
        ]
    }

    pub fn net_name(&self, net_id: u32) -> &str {
        self.nets
            .iter()
            .find(|n| n.id == net_id)
            .map(|n| n.name.as_str())
            .unwrap_or("")
    }

    pub fn footprint_by_ref(&self, reference: &str) -> Option<&Footprint> {
        self.footprints.iter().find(|f| f.reference == reference)
    }

    pub fn footprint_by_ref_mut(&mut self, reference: &str) -> Option<&mut Footprint> {
        self.footprints
            .iter_mut()
            .find(|f| f.reference == reference)
    }

    pub fn copper_layer_count(&self) -> usize {
        self.stackup.copper_layers().len()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stackup {
    pub layers: Vec<StackupLayer>,
    pub total_thickness_mm: f32,
}

impl Stackup {
    pub fn copper_layers(&self) -> Vec<&StackupLayer> {
        self.layers
            .iter()
            .filter(|l| l.kind == LayerKind::Copper)
            .collect()
    }

    pub fn copper_layer_by_name(&self, name: &str) -> Option<&StackupLayer> {
        self.layers
            .iter()
            .find(|l| l.kind == LayerKind::Copper && l.name == name)
    }

    /// Maps a copper layer name (`F.Cu`, `In1.Cu`, `B.Cu`, ...) to its 0-based copper index
    /// ordered top-to-bottom (`0 = F.Cu`).
    pub fn copper_index(&self, name: &str) -> Option<usize> {
        self.copper_layers().iter().position(|l| l.name == name)
    }

    pub fn recompute_z_positions(&mut self) {
        // KiCad stackup lists layers top-to-bottom; assign z from top down, then shift so bottom = 0.
        let total: f32 = self.layers.iter().map(|l| l.thickness_mm).sum();
        let mut cursor = total;
        for layer in &mut self.layers {
            layer.z_top_mm = cursor;
            cursor -= layer.thickness_mm;
            layer.z_bottom_mm = cursor;
        }
        self.total_thickness_mm = total.max(0.1);
    }

    pub fn z_mid_for_copper(&self, name: &str) -> f32 {
        self.copper_layer_by_name(name)
            .map(|l| 0.5 * (l.z_bottom_mm + l.z_top_mm))
            .unwrap_or(self.total_thickness_mm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    Copper,
    Dielectric,
    SolderMask,
    Silkscreen,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackupLayer {
    pub id: u32,
    pub name: String,
    pub kind: LayerKind,
    pub thickness_mm: f32,
    pub z_bottom_mm: f32,
    pub z_top_mm: f32,
    pub material_id: MaterialId,
    pub color: HexColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NetClassHint {
    Ground,
    Power,
    #[default]
    Signal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Net {
    pub id: u32,
    pub name: String,
    pub hint: NetClassHint,
}

impl Net {
    pub fn classify_name(name: &str) -> NetClassHint {
        let up = name.trim().to_ascii_uppercase();
        if up.is_empty() {
            return NetClassHint::Signal;
        }
        if up == "GND"
            || up == "AGND"
            || up == "DGND"
            || up == "PGND"
            || up == "VSS"
            || up == "0V"
            || up.ends_with("_GND")
            || up.starts_with("GND_")
        {
            return NetClassHint::Ground;
        }
        if up.starts_with('+')
            || up == "VCC"
            || up == "VDD"
            || up == "VBUS"
            || up == "VBAT"
            || up == "VIN"
            || up == "VOUT"
            || up.starts_with("PWR")
            || up.ends_with("V") && up.chars().any(|c| c.is_ascii_digit())
            || up.contains("3V3")
            || up.contains("5V")
            || up.contains("12V")
            || up.contains("24V")
        {
            return NetClassHint::Power;
        }
        NetClassHint::Signal
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoardOutline {
    /// Closed outer polygon in world mm (CCW).
    pub outer: Vec<[f32; 2]>,
    /// Closed interior cutout polygons in world mm.
    pub holes: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelSource {
    Embedded,
    ExternalFile,
    ProceduralIpc,
    Placeholder,
}

impl ModelSource {
    pub fn badge(self) -> &'static str {
        match self {
            ModelSource::Embedded => "Embedded",
            ModelSource::ExternalFile => "KiCad 3D",
            ModelSource::ProceduralIpc => "IPC-3D",
            ModelSource::Placeholder => "Proxy",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRef {
    pub path: String,
    pub offset_mm: [f32; 3],
    pub scale: [f32; 3],
    pub rotate_deg: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Footprint {
    pub id: u32,
    pub uuid: String,
    pub reference: String,
    pub value: String,
    pub library_id: String,
    /// `"F.Cu"` (top) or `"B.Cu"` (bottom).
    pub layer_name: String,
    pub pos_mm: [f32; 2],
    pub rotation_deg: f32,
    pub pad_ids: Vec<u32>,
    /// Courtyard bounding box in local footprint frame `([min_x, min_y], [max_x, max_y])` in mm.
    pub courtyard_local_mm: Option<([f32; 2], [f32; 2])>,
    pub model_refs: Vec<ModelRef>,
    pub properties: BTreeMap<String, String>,
    /// Thermal power dissipation injected into board beneath this component [W].
    pub power_dissipation_w: f32,
    pub dnp: bool,
    pub model_source: ModelSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadKind {
    Smd,
    ThruHole,
    NpThruHole,
    Connect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadShape {
    Rect,
    RoundRect,
    Circle,
    Oval,
    Polygon,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pad {
    pub id: u32,
    pub footprint_id: u32,
    pub number: String,
    pub kind: PadKind,
    pub shape: PadShape,
    /// Board-space position in world mm.
    pub pos_mm: [f32; 2],
    pub size_mm: [f32; 2],
    pub drill_mm: Option<f32>,
    pub rotation_deg: f32,
    pub layers: Vec<String>,
    pub net_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSegment {
    pub id: u32,
    pub uuid: String,
    pub start_mm: [f32; 2],
    pub end_mm: [f32; 2],
    pub width_mm: f32,
    pub layer_name: String,
    pub net_id: u32,
}

impl TraceSegment {
    pub fn length_mm(&self) -> f32 {
        let dx = self.end_mm[0] - self.start_mm[0];
        let dy = self.end_mm[1] - self.start_mm[1];
        (dx * dx + dy * dy).sqrt()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceArc {
    pub id: u32,
    pub uuid: String,
    pub start_mm: [f32; 2],
    pub mid_mm: [f32; 2],
    pub end_mm: [f32; 2],
    pub width_mm: f32,
    pub layer_name: String,
    pub net_id: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Via {
    pub id: u32,
    pub uuid: String,
    pub pos_mm: [f32; 2],
    pub size_mm: f32,
    pub drill_mm: f32,
    pub start_layer: String,
    pub end_layer: String,
    pub net_id: u32,
    pub plating_thickness_mm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopperZone {
    pub id: u32,
    pub uuid: String,
    pub net_id: u32,
    pub net_name: String,
    pub layer_name: String,
    pub is_keepout: bool,
    pub outline: Vec<[f32; 2]>,
    /// Cached filled polygons extracted from KiCad `(filled_polygon ...)` blocks.
    pub filled_polygons: Vec<Vec<[f32; 2]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddedAsset {
    pub name: String,
    pub asset_type: String,
    pub bytes: Vec<u8>,
    pub checksum_ok: bool,
}
