use crate::color::HexColor;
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
