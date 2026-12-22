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

/// High-level power-rail highlight categories for quick 3D viewport rail inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PowerLabelCategory {
    Gnd,
    V3v3,
    V5v,
    V12v,
    OtherPower,
}

impl PowerLabelCategory {
    pub const ALL: &'static [PowerLabelCategory] = &[
        PowerLabelCategory::Gnd,
        PowerLabelCategory::V3v3,
        PowerLabelCategory::V5v,
        PowerLabelCategory::V12v,
        PowerLabelCategory::OtherPower,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PowerLabelCategory::Gnd => "GND",
            PowerLabelCategory::V3v3 => "3V3",
            PowerLabelCategory::V5v => "5V",
            PowerLabelCategory::V12v => "12V",
            PowerLabelCategory::OtherPower => "Other",
        }
    }

    pub fn color_rgba(self) -> [f32; 4] {
        match self {
            PowerLabelCategory::Gnd => [0.22, 0.74, 0.97, 1.0],        // Cyan-Blue #38BDF8
            PowerLabelCategory::V3v3 => [0.20, 0.83, 0.60, 1.0],       // Emerald #34D399
            PowerLabelCategory::V5v => [0.98, 0.75, 0.14, 1.0],        // Amber-Gold #FBBF24
            PowerLabelCategory::V12v => [0.98, 0.44, 0.52, 1.0],       // Coral-Red #FB7185
            PowerLabelCategory::OtherPower => [0.75, 0.52, 0.99, 1.0], // Violet #C084FC
        }
    }

    pub fn color_rgb_u8(self) -> [u8; 3] {
        let c = self.color_rgba();
        [
            (c[0] * 255.0).round() as u8,
            (c[1] * 255.0).round() as u8,
            (c[2] * 255.0).round() as u8,
        ]
    }
}

/// Classifies a net into a `PowerLabelCategory` (`GND`, `3V3`, `5V`, `12V`, `Other`),
/// returning `None` for non-power signal nets.
pub fn classify_power_label(
    net_name: &str,
    hint: NetClassHint,
    voltage_override: Option<f32>,
) -> Option<PowerLabelCategory> {
    if hint == NetClassHint::Ground {
        return Some(PowerLabelCategory::Gnd);
    }
    if hint != NetClassHint::Power && voltage_override.is_none() {
        return None;
    }
    let v = voltage_override.or_else(|| guess_rail_voltage(net_name));
    match v {
        Some(v) if v.abs() < 0.05 => Some(PowerLabelCategory::Gnd),
        Some(v) if (v - 3.3).abs() <= 0.35 => Some(PowerLabelCategory::V3v3),
        Some(v) if (v - 5.0).abs() <= 0.55 => Some(PowerLabelCategory::V5v),
        Some(v) if (v - 12.0).abs() <= 1.5 => Some(PowerLabelCategory::V12v),
        _ => Some(PowerLabelCategory::OtherPower),
    }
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
        // Strip leading KiCad sheet path (e.g. "/Power/GND" -> "GND")
        let base = up.rsplit('/').next().unwrap_or(&up);

        // Exact ground/reference matches
        if matches!(
            base,
            "GND"
                | "AGND"
                | "DGND"
                | "PGND"
                | "SGND"
                | "CGND"
                | "FGND"
                | "EGND"
                | "MGND"
                | "EARTH"
                | "CHASSIS"
                | "VSS"
                | "VSSA"
                | "VSSD"
                | "AVSS"
                | "DVSS"
                | "COM"
                | "COMMON"
                | "0V"
                | "RTN"
                | "RETURN"
                | "GNDREF"
                | "BAT-"
                | "VIN-"
                | "VOUT-"
                | "VBAT-"
        ) {
            return NetClassHint::Ground;
        }

        // Token-based ground detection
        let tokens: Vec<&str> = base
            .split(['_', '-', '/', '.', ' '])
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.iter().any(|t| {
            matches!(
                *t,
                "GND" | "AGND" | "DGND" | "PGND" | "SGND" | "CGND" | "FGND" | "VSS" | "VSSA"
                    | "VSSD" | "AVSS" | "DVSS" | "EARTH" | "CHASSIS" | "GNDREF" | "RTN" | "RETURN"
                    | "0V"
            ) || t.ends_with("GND")
                || t.starts_with("GND")
        }) {
            return NetClassHint::Ground;
        }

        // Power / voltage rail detection
        if base.starts_with('+')
            || matches!(
                base,
                "VCC" | "VDD" | "VDDA" | "VDDD" | "VDDIO" | "AVDD" | "DVDD" | "VEE" | "VBUS"
                    | "VBAT" | "VIN" | "VOUT" | "VREG" | "VREF" | "VMOT" | "VPWR" | "VSYS" | "VBATT"
            )
            || base.starts_with("PWR")
            || base.starts_with("VCC")
            || base.starts_with("VDD")
            || base.starts_with("VBUS")
            || base.starts_with("VBAT")
            || guess_rail_voltage(name).is_some()
        {
            return NetClassHint::Power;
        }
        NetClassHint::Signal
    }
}

/// Attempts to parse a nominal DC rail voltage [V] from a KiCad net name.
/// Supports ground (`0.0 V`), `+3V3`, `-12V`, `1V25`, `0V85`, `3.3V`, `24V`, `P3V3`, `N5V`,
/// and common rail names (`VBUS`, `VCC`, `VDD`, `VBAT`, `VIN`, `VOUT`, `VEE`).
pub fn guess_rail_voltage(name: &str) -> Option<f32> {
    let raw = name.trim().to_ascii_uppercase();
    let base = raw.rsplit('/').next().unwrap_or(&raw);
    if base.is_empty() {
        return None;
    }

    // Check explicit ground names first -> 0.0 V
    if matches!(
        base,
        "GND" | "AGND" | "DGND" | "PGND" | "SGND" | "CGND" | "FGND" | "EARTH" | "CHASSIS" | "VSS"
            | "VSSA" | "VSSD" | "AVSS" | "DVSS" | "COM" | "0V" | "RTN" | "RETURN" | "GNDREF"
            | "BAT-" | "VIN-" | "VOUT-"
    ) || base.ends_with("_GND")
        || base.starts_with("GND_")
    {
        return Some(0.0);
    }

    // Scan tokens for voltage literals like `+3V3`, `-12V`, `1V25`, `0V85`, `3.3V`, `P3V3`, `N5V`
    for tok in base
        .split(['_', '/', ' '])
        .filter(|t| !t.is_empty())
    {
        if let Some(v) = parse_voltage_token(tok) {
            return Some(v);
        }
    }

    match base {
        "VBUS" => Some(5.0),
        "VCC" | "VDD" | "VDDA" | "VDDD" | "VDDIO" | "AVDD" | "DVDD" => Some(3.3),
        "VBAT" | "VBATT" => Some(3.7),
        "VIN" => Some(12.0),
        "VOUT" => Some(5.0),
        "VEE" => Some(-5.0),
        _ => None,
    }
}

fn parse_voltage_token(tok: &str) -> Option<f32> {
    let (sign, s) = if let Some(rest) = tok.strip_prefix('+') {
        (1.0f32, rest)
    } else if let Some(rest) = tok.strip_prefix('-') {
        (-1.0f32, rest)
    } else if let Some(rest) = tok.strip_prefix('P')
        && rest.starts_with(|c: char| c.is_ascii_digit())
    {
        (1.0f32, rest)
    } else if let Some(rest) = tok.strip_prefix('N')
        && rest.starts_with(|c: char| c.is_ascii_digit())
    {
        (-1.0f32, rest)
    } else {
        (1.0f32, tok)
    };

    // Pattern 1: `<int>V<frac>` (e.g. `3V3`, `1V25`, `0V85`, `5V0`)
    if let Some((a, b)) = s.split_once('V')
        && !a.is_empty()
        && a.bytes().all(|c| c.is_ascii_digit())
    {
        if b.is_empty() {
            let v: f32 = a.parse().ok()?;
            if (0.0..=1000.0).contains(&v) {
                return Some(sign * v);
            }
        } else if b.bytes().all(|c| c.is_ascii_digit()) && b.len() <= 3 {
            let v: f32 = format!("{a}.{b}").parse().ok()?;
            if (0.0..=1000.0).contains(&v) {
                return Some(sign * v);
            }
        }
    }

    // Pattern 2: `<float>V` (e.g. `3.3V`, `24V`, `12.0V`)
    if let Some(num) = s.strip_suffix('V')
        && !num.is_empty()
        && num.bytes().all(|c| c.is_ascii_digit() || c == b'.')
    {
        let v: f32 = num.parse().ok()?;
        if (0.0..=1000.0).contains(&v) {
            return Some(sign * v);
        }
    }

    None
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalPin {
    pub pin_number: String,
    pub pad_ids: Vec<u32>,
    pub net_id: u32,
    pub pad_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Footprint {
    pub id: u32,
    pub uuid: String,
    pub reference: String,
    pub value: String,
    pub library_id: String,
    /// Optional schematic symbol `lib_id` (e.g., `Device:L`, `Device:C_Polarized`) merged from `.kicad_sch`.
    #[serde(default)]
    pub symbol_lib_id: Option<String>,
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

impl Footprint {
    /// Returns `true` when this footprint is a connector, terminal block, pin header, USB/barrel
    /// jack, or similar external power/signal interface where sources and loads can be attached.
    pub fn is_connector(&self) -> bool {
        let lib = self.library_id.to_ascii_lowercase();
        let ref_pfx: String = self
            .reference
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect::<String>()
            .to_ascii_uppercase();
        if lib.contains("mountinghole") || ref_pfx == "H" || ref_pfx == "MH" {
            return false;
        }
        if matches!(
            ref_pfx.as_str(),
            "J" | "P" | "CN" | "CON" | "CONN" | "TB" | "HDR" | "USB" | "X"
        ) {
            return true;
        }
        let val = self.value.to_ascii_lowercase();
        [
            "connector",
            "terminalblock",
            "pinheader",
            "pinsocket",
            "barreljack",
            "usb",
            "jst",
            "molex",
            "phoenix",
            "header",
            "jack",
            "xt30",
            "xt60",
            "xt90",
        ]
        .iter()
        .any(|kw| lib.contains(kw) || val.contains(kw))
    }

    /// Groups physical pads belonging to this footprint by `pad.number` so duplicate pads
    /// (e.g., multi-pad drain/source/GND pins `5, 5, 5`) merge into a single logical pin.
    /// Sorted naturally (numeric pins ascending first, then alphanumeric lexicographically).
    pub fn logical_pins(&self, pads: &[Pad]) -> Vec<LogicalPin> {
        let mut grouped: BTreeMap<String, LogicalPin> = BTreeMap::new();
        for pad in pads {
            if pad.footprint_id != self.id || pad.kind == PadKind::NpThruHole {
                continue;
            }
            let trimmed = pad.number.trim();
            let key = if trimmed.is_empty() {
                format!("Pad#{}", pad.id)
            } else {
                trimmed.to_string()
            };
            let entry = grouped.entry(key.clone()).or_insert_with(|| LogicalPin {
                pin_number: key,
                pad_ids: Vec::new(),
                net_id: pad.net_id,
                pad_count: 0,
            });
            entry.pad_ids.push(pad.id);
            entry.pad_count += 1;
            if entry.net_id == 0 && pad.net_id != 0 {
                entry.net_id = pad.net_id;
            }
        }
        let mut pins: Vec<LogicalPin> = grouped.into_values().collect();
        pins.sort_by(|a, b| match (a.pin_number.parse::<u32>(), b.pin_number.parse::<u32>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb).then_with(|| a.pin_number.cmp(&b.pin_number)),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => a.pin_number.cmp(&b.pin_number),
        });
        pins
    }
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

impl CopperZone {
    /// Returns the total copper area [mm²] using `filled_polygons` when available, else `outline`.
    pub fn area_mm2(&self) -> f32 {
        let polys = if !self.filled_polygons.is_empty() {
            &self.filled_polygons
        } else if self.outline.len() >= 3 {
            std::slice::from_ref(&self.outline)
        } else {
            return 0.0;
        };
        polys.iter().map(|p| poly_abs_area(p)).sum()
    }

    /// Returns the centroid of the zone's bounding box in world mm.
    pub fn center_mm(&self) -> [f32; 2] {
        let polys = if !self.filled_polygons.is_empty() {
            &self.filled_polygons
        } else if self.outline.len() >= 3 {
            std::slice::from_ref(&self.outline)
        } else {
            return [0.0, 0.0];
        };
        let mut mn = [f32::INFINITY; 2];
        let mut mx = [f32::NEG_INFINITY; 2];
        for p in polys {
            for &[x, y] in p {
                mn[0] = mn[0].min(x);
                mn[1] = mn[1].min(y);
                mx[0] = mx[0].max(x);
                mx[1] = mx[1].max(y);
            }
        }
        if mn[0].is_finite() {
            [0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1])]
        } else {
            [0.0, 0.0]
        }
    }
}

fn poly_abs_area(poly: &[[f32; 2]]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    (0.5 * sum).abs()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddedAsset {
    pub name: String,
    pub asset_type: String,
    pub bytes: Vec<u8>,
    pub checksum_ok: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_net_classification_and_voltage_guessing() {
        for gnd in ["GND", "AGND", "DGND", "PGND", "VSS", "0V", "PWR_GND", "GND_ISO", "/Sheet/GND", "BAT-", "RTN"] {
            assert_eq!(Net::classify_name(gnd), NetClassHint::Ground, "expected Ground for {gnd}");
            assert_eq!(guess_rail_voltage(gnd), Some(0.0), "expected 0.0V for {gnd}");
        }

        assert_eq!(Net::classify_name("+3V3"), NetClassHint::Power);
        assert_eq!(guess_rail_voltage("+3V3"), Some(3.3));
        assert_eq!(Net::classify_name("-12V"), NetClassHint::Power);
        assert_eq!(guess_rail_voltage("-12V"), Some(-12.0));
        assert_eq!(guess_rail_voltage("1V25"), Some(1.25));
        assert_eq!(guess_rail_voltage("0V85"), Some(0.85));
        assert_eq!(guess_rail_voltage("+24V"), Some(24.0));
        assert_eq!(guess_rail_voltage("VBUS"), Some(5.0));
        assert_eq!(guess_rail_voltage("3.3V"), Some(3.3));
        assert_eq!(guess_rail_voltage("N5V"), Some(-5.0));
        assert_eq!(guess_rail_voltage("P3V3"), Some(3.3));

        for sig in ["SW", "GATE_H", "FB", "LED_A", "SPI_CLK", "SDA", ""] {
            assert_eq!(Net::classify_name(sig), NetClassHint::Signal, "expected Signal for {sig}");
        }
    }

    #[test]
    fn test_footprint_is_connector_and_zone_area() {
        let mk = |r: &str, lib: &str, val: &str| Footprint {
            id: 1,
            uuid: String::new(),
            reference: r.into(),
            value: val.into(),
            library_id: lib.into(),
            symbol_lib_id: None,
            layer_name: "F.Cu".into(),
            pos_mm: [0.0, 0.0],
            rotation_deg: 0.0,
            pad_ids: Vec::new(),
            courtyard_local_mm: None,
            model_refs: Vec::new(),
            properties: BTreeMap::new(),
            power_dissipation_w: 0.0,
            dnp: false,
            model_source: ModelSource::ProceduralIpc,
        };
        assert!(mk("J1", "TerminalBlock_Phoenix:MKDS_1x02", "VIN").is_connector());
        assert!(mk("P2", "Connector_PinHeader:1x04", "HDR").is_connector());
        assert!(mk("CN1", "Connector_USB:USB_C", "USB").is_connector());
        assert!(!mk("H1", "MountingHole:MountingHole_3.2mm_M3", "M3").is_connector());
        assert!(!mk("Q1", "Package_TO_SOT_SMD:TO-252-2", "MOSFET").is_connector());
        assert!(!mk("R1", "Resistor_SMD:R_0805", "10k").is_connector());

        let z = CopperZone {
            id: 1,
            uuid: String::new(),
            net_id: 1,
            net_name: "GND".into(),
            layer_name: "In1.Cu".into(),
            is_keepout: false,
            outline: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]],
            filled_polygons: Vec::new(),
        };
        assert!((z.area_mm2() - 50.0).abs() < 1e-3);
        assert_eq!(z.center_mm(), [5.0, 2.5]);
    }

    #[test]
    fn test_classify_power_label_categories() {
        assert_eq!(
            classify_power_label("GND", NetClassHint::Ground, None),
            Some(PowerLabelCategory::Gnd)
        );
        assert_eq!(
            classify_power_label("/Power/AGND", NetClassHint::Ground, None),
            Some(PowerLabelCategory::Gnd)
        );
        assert_eq!(
            classify_power_label("+3V3", NetClassHint::Power, None),
            Some(PowerLabelCategory::V3v3)
        );
        assert_eq!(
            classify_power_label("VDD_3.3V", NetClassHint::Power, None),
            Some(PowerLabelCategory::V3v3)
        );
        assert_eq!(
            classify_power_label("+5V", NetClassHint::Power, None),
            Some(PowerLabelCategory::V5v)
        );
        assert_eq!(
            classify_power_label("VBUS", NetClassHint::Power, None),
            Some(PowerLabelCategory::V5v)
        );
        assert_eq!(
            classify_power_label("+12V", NetClassHint::Power, None),
            Some(PowerLabelCategory::V12v)
        );
        assert_eq!(
            classify_power_label("+VIN_30V", NetClassHint::Power, None),
            Some(PowerLabelCategory::OtherPower)
        );
        assert_eq!(
            classify_power_label("+BATT", NetClassHint::Power, Some(16.8)),
            Some(PowerLabelCategory::OtherPower)
        );
        assert_eq!(classify_power_label("SPI_CLK", NetClassHint::Signal, None), None);
    }

    #[test]
    fn test_logical_pins_deduplicates_duplicate_pin_numbers() {
        let fp = Footprint {
            id: 7,
            uuid: String::new(),
            reference: "Q1".into(),
            value: "NMOS".into(),
            library_id: "Package_SO:PowerPAK".into(),
            symbol_lib_id: Some("Transistor_FET:Q_NMOS".into()),
            layer_name: "F.Cu".into(),
            pos_mm: [0.0, 0.0],
            rotation_deg: 0.0,
            pad_ids: vec![1, 2, 3, 4, 5, 6, 7],
            courtyard_local_mm: None,
            model_refs: Vec::new(),
            properties: BTreeMap::new(),
            power_dissipation_w: 0.0,
            dnp: false,
            model_source: ModelSource::ProceduralIpc,
        };
        let mk_pad = |id: u32, num: &str, net_id: u32| Pad {
            id,
            footprint_id: 7,
            number: num.into(),
            kind: PadKind::Smd,
            shape: PadShape::Rect,
            pos_mm: [0.0, 0.0],
            size_mm: [1.0, 1.0],
            drill_mm: None,
            rotation_deg: 0.0,
            layers: vec!["F.Cu".into()],
            net_id,
        };
        let pads = vec![
            mk_pad(1, "1", 1),
            mk_pad(2, "10", 2),
            mk_pad(3, "2", 1),
            mk_pad(4, "5", 0),
            mk_pad(5, "5", 3),
            mk_pad(6, "5", 3),
            mk_pad(7, "EP", 1),
        ];
        let pins = fp.logical_pins(&pads);
        let nums: Vec<&str> = pins.iter().map(|p| p.pin_number.as_str()).collect();
        assert_eq!(nums, vec!["1", "2", "5", "10", "EP"]);
        assert_eq!(pins[2].pad_count, 3);
        assert_eq!(pins[2].pad_ids, vec![4, 5, 6]);
        assert_eq!(pins[2].net_id, 3);
    }
}
