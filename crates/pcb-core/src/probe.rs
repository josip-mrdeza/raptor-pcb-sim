use crate::color::HexColor;
use crate::selection::ElementId;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Spatial capture volume for a probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProbeScope {
    /// Captures strictly inside a 2D disk on one copper layer (avoids cross-layer averaging).
    LayerDisk { copper_layer_idx: usize },
    /// Captures inside a 3D spherical volume across stackup layers.
    Sphere3D,
}

impl ProbeScope {
    pub fn label(&self) -> String {
        match self {
            ProbeScope::LayerDisk { copper_layer_idx } => format!("Layer {copper_layer_idx} Disk"),
            ProbeScope::Sphere3D => "3D Sphere".to_string(),
        }
    }
}

/// Reduction applied to all grid samples inside a probe's radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ProbeAggregation {
    #[default]
    PeakMax,
    Mean,
    Min,
    Rms,
    IntegralFlux,
}

impl ProbeAggregation {
    pub const ALL: &'static [ProbeAggregation] = &[
        ProbeAggregation::PeakMax,
        ProbeAggregation::Mean,
        ProbeAggregation::Min,
        ProbeAggregation::Rms,
        ProbeAggregation::IntegralFlux,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ProbeAggregation::PeakMax => "Peak Max",
            ProbeAggregation::Mean => "Mean",
            ProbeAggregation::Min => "Min",
            ProbeAggregation::Rms => "RMS",
            ProbeAggregation::IntegralFlux => "Integral / Flux",
        }
    }
}

/// Physical field quantities plottable on heatmaps and probe time-series graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub enum FieldQuantity {
    #[default]
    TemperatureC,
    VoltageV,
    VoltageDropMv,
    CurrentA,
    CurrentDensityAMm2,
    PowerDensityMwMm3,
}

impl FieldQuantity {
    pub const ALL: &'static [FieldQuantity] = &[
        FieldQuantity::TemperatureC,
        FieldQuantity::VoltageV,
        FieldQuantity::VoltageDropMv,
        FieldQuantity::CurrentA,
        FieldQuantity::CurrentDensityAMm2,
        FieldQuantity::PowerDensityMwMm3,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FieldQuantity::TemperatureC => "Temperature",
            FieldQuantity::VoltageV => "Voltage",
            FieldQuantity::VoltageDropMv => "Voltage Drop",
            FieldQuantity::CurrentA => "Current",
            FieldQuantity::CurrentDensityAMm2 => "Current Density",
            FieldQuantity::PowerDensityMwMm3 => "Power Density",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            FieldQuantity::TemperatureC => "Temp",
            FieldQuantity::VoltageV => "Voltage",
            FieldQuantity::VoltageDropMv => "ΔV Drop",
            FieldQuantity::CurrentA => "Current",
            FieldQuantity::CurrentDensityAMm2 => "J Density",
            FieldQuantity::PowerDensityMwMm3 => "Power",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            FieldQuantity::TemperatureC => "°C",
            FieldQuantity::VoltageV => "V",
            FieldQuantity::VoltageDropMv => "mV",
            FieldQuantity::CurrentA => "A",
            FieldQuantity::CurrentDensityAMm2 => "A/mm²",
            FieldQuantity::PowerDensityMwMm3 => "mW/mm³",
        }
    }
}

/// User-placed spatial measurement probe whose color is synchronized with its graph curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Probe {
    pub id: u32,
    pub name: String,
    pub enabled: bool,
    /// Center position in world mm `[x, y, z]`.
    pub position_mm: [f32; 3],
    /// Strict capture radius in mm.
    pub radius_mm: f32,
    pub scope: ProbeScope,
    pub aggregation: ProbeAggregation,
    pub color: HexColor,
}

/// Multi-probe, multi-quantity time-series storage.
#[derive(Debug, Clone, Default)]
pub struct TimeSeriesBuffer {
    /// Key: `(probe_id, quantity)` -> sequence of `(time_s, value)`.
    pub series: BTreeMap<(u32, FieldQuantity), Vec<(f64, f64)>>,
}

impl TimeSeriesBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.series.clear();
    }

    pub fn push(&mut self, probe_id: u32, qty: FieldQuantity, time_s: f64, value: f64) {
        if !value.is_finite() {
            return;
        }
        self.series
            .entry((probe_id, qty))
            .or_default()
            .push((time_s, value));
    }

    pub fn get(&self, probe_id: u32, qty: FieldQuantity) -> &[(f64, f64)] {
        self.series
            .get(&(probe_id, qty))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn latest_value(&self, probe_id: u32, qty: FieldQuantity) -> Option<f64> {
        self.get(probe_id, qty).last().map(|&(_, v)| v)
    }

    pub fn remove_probe(&mut self, probe_id: u32) {
        self.series.retain(|&(pid, _), _| pid != probe_id);
    }
}

/// Largest-Triangle-Three-Buckets (LTTB) downsampler preserving curve endpoints and peaks.
pub fn downsample_lttb(data: &[(f64, f64)], threshold: usize) -> Vec<(f64, f64)> {
    let n = data.len();
    if threshold >= n || threshold < 3 {
        return data.to_vec();
    }

    let mut out = Vec::with_capacity(threshold);
    out.push(data[0]);

    let bucket_size = (n - 2) as f64 / (threshold - 2) as f64;
    let mut a_idx = 0usize;

    for i in 0..(threshold - 2) {
        let range_start = ((i as f64 + 1.0) * bucket_size).floor() as usize + 1;
        let range_end = (((i as f64 + 2.0) * bucket_size).floor() as usize + 1).min(n);

        let mut avg_x = 0.0;
        let mut avg_y = 0.0;
        let avg_len = (range_end - range_start).max(1) as f64;
        for &(x, y) in &data[range_start..range_end] {
            avg_x += x;
            avg_y += y;
        }
        avg_x /= avg_len;
        avg_y /= avg_len;

        let bucket_start = (i as f64 * bucket_size).floor() as usize + 1;
        let bucket_end = (((i as f64 + 1.0) * bucket_size).floor() as usize + 1).min(n - 1);

        let (ax, ay) = data[a_idx];
        let mut max_area = -1.0;
        let mut next_idx = bucket_start;

        for (j, &(bx, by)) in data[bucket_start..bucket_end].iter().enumerate() {
            let area = ((ax - avg_x) * (by - ay) - (ax - bx) * (avg_y - ay)).abs();
            if area > max_area {
                max_area = area;
                next_idx = bucket_start + j;
            }
        }

        out.push(data[next_idx]);
        a_idx = next_idx;
    }

    out.push(data[n - 1]);
    out
}

/// Exports recorded probe time-series as RFC-4180 CSV.
pub fn export_csv(buffer: &TimeSeriesBuffer, probes: &[Probe]) -> String {
    let mut out = String::new();
    out.push_str("probe_id,probe_name,quantity,unit,time_s,value\n");
    for probe in probes {
        for &qty in FieldQuantity::ALL {
            let pts = buffer.get(probe.id, qty);
            if pts.is_empty() {
                continue;
            }
            let escaped_name = if probe.name.contains(',') || probe.name.contains('"') {
                format!("\"{}\"", probe.name.replace('"', "\"\""))
            } else {
                probe.name.clone()
            };
            for &(t, v) in pts {
                let _ = writeln!(
                    out,
                    "{},{},{},{},{:.6},{:.6}",
                    probe.id,
                    escaped_name,
                    qty.label(),
                    qty.unit(),
                    t,
                    v
                );
            }
        }
    }
    out
}

/// Time-series waveform for a single deduplicated logical pin on a component footprint.
/// Multiple physical pads sharing the same `pin_number` are merged (`pad_count > 1`, current summed).
#[derive(Debug, Clone, Default)]
pub struct PinWaveform {
    pub footprint_id: u32,
    pub reference: String,
    pub pin_number: String,
    pub net_id: u32,
    pub net_name: String,
    pub pad_count: usize,
    pub voltage_v: Vec<(f64, f64)>,
    pub current_a: Vec<(f64, f64)>,
    pub power_w: Vec<(f64, f64)>,
}

/// Time-series waveforms associated with a PCB element (footprint, trace, arc, via, or zone).
#[derive(Debug, Clone, Default)]
pub struct ElementWaveform {
    pub voltage_v: Vec<(f64, f64)>,
    pub current_a: Vec<(f64, f64)>,
    pub power_w: Vec<(f64, f64)>,
    pub temp_c: Vec<(f64, f64)>,
}

/// Complete transient MNA + electro-thermal waveform store keyed by logical pin and element ID.
#[derive(Debug, Clone, Default)]
pub struct CircuitTimeSeries {
    /// Keyed by `(footprint_id, pin_number)` — guarantees duplicate pads map to a single graph.
    pub pins: BTreeMap<(u32, String), PinWaveform>,
    /// Keyed by `ElementId` for footprints (total P/T), segments/arcs (KCL I/V/T), vias, and zones.
    pub elements: BTreeMap<ElementId, ElementWaveform>,
    /// Suggested electrical transient end time [s] for quick-zooming RLC curves.
    pub electrical_transient_end_s: f64,
    /// Diagnostic summary of extracted circuit components (`R/L/C/D/Q/sources`).
    pub circuit_summary: String,
}

impl CircuitTimeSeries {
    pub fn clear(&mut self) {
        self.pins.clear();
        self.elements.clear();
        self.electrical_transient_end_s = 0.0;
        self.circuit_summary.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.pins.is_empty() && self.elements.is_empty()
    }

    /// Returns all deduplicated logical pin waveforms for `footprint_id`, naturally sorted.
    pub fn pins_for_footprint(&self, footprint_id: u32) -> Vec<&PinWaveform> {
        let mut out: Vec<&PinWaveform> = self
            .pins
            .values()
            .filter(|pw| pw.footprint_id == footprint_id)
            .collect();
        out.sort_by(|a, b| match (a.pin_number.parse::<u32>(), b.pin_number.parse::<u32>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb).then_with(|| a.pin_number.cmp(&b.pin_number)),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => a.pin_number.cmp(&b.pin_number),
        });
        out
    }

    pub fn pin(&self, footprint_id: u32, pin_number: &str) -> Option<&PinWaveform> {
        self.pins.get(&(footprint_id, pin_number.trim().to_string()))
    }
}

/// Exports deduplicated pin waveforms as RFC-4180 CSV.
pub fn export_pin_csv(pins: &[&PinWaveform]) -> String {
    let mut out = String::new();
    out.push_str("reference,pin,net,pad_count,time_s,voltage_v,current_a,power_w\n");
    for pw in pins {
        let n = pw
            .voltage_v
            .len()
            .max(pw.current_a.len())
            .max(pw.power_w.len());
        let net_esc = if pw.net_name.contains(',') || pw.net_name.contains('"') {
            format!("\"{}\"", pw.net_name.replace('"', "\"\""))
        } else {
            pw.net_name.clone()
        };
        for i in 0..n {
            let t = pw
                .voltage_v
                .get(i)
                .or_else(|| pw.current_a.get(i))
                .or_else(|| pw.power_w.get(i))
                .map(|&(t, _)| t)
                .unwrap_or(0.0);
            let v = pw.voltage_v.get(i).map(|&(_, y)| y).unwrap_or(0.0);
            let c = pw.current_a.get(i).map(|&(_, y)| y).unwrap_or(0.0);
            let p = pw.power_w.get(i).map(|&(_, y)| y).unwrap_or(0.0);
            let _ = writeln!(
                out,
                "{},{},{},{},{:.9e},{:.6e},{:.6e},{:.6e}",
                pw.reference, pw.pin_number, net_esc, pw.pad_count, t, v, c, p
            );
        }
    }
    out
}
