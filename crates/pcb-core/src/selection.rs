use serde::{Deserialize, Serialize};

/// Canonical identifier for any selectable object inside the 3D viewport or hierarchy tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ElementId {
    Footprint(u32),
    Pad(u32),
    Segment(u32),
    Arc(u32),
    Via(u32),
    Zone(u32),
    BoardSubstrate,
    Probe(u32),
}

impl ElementId {
    pub fn category_label(self) -> &'static str {
        match self {
            ElementId::Footprint(_) => "Component",
            ElementId::Pad(_) => "Pad",
            ElementId::Segment(_) => "Trace",
            ElementId::Arc(_) => "Trace Arc",
            ElementId::Via(_) => "Via",
            ElementId::Zone(_) => "Copper Zone",
            ElementId::BoardSubstrate => "Board Substrate",
            ElementId::Probe(_) => "Probe",
        }
    }
}

/// Live simulated telemetry attached to a PCB element after or during a solve.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ElementMetrics {
    pub voltage_v: Option<f32>,
    pub voltage_drop_mv: Option<f32>,
    pub current_a: Option<f32>,
    #[serde(default)]
    pub peak_current_a: Option<f32>,
    pub current_density_a_mm2: Option<f32>,
    pub temp_c: Option<f32>,
    pub power_loss_mw: Option<f32>,
}
