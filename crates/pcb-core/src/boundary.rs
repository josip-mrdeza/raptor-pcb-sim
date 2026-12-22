use crate::model::{NetClassHint, PcbProject};
use serde::{Deserialize, Serialize};

/// Time-varying electrical excitation waveform.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum LoadWaveform {
    #[default]
    Constant,
    Step {
        t_on_s: f32,
    },
    Pulse {
        period_s: f32,
        duty: f32,
    },
}

impl LoadWaveform {
    pub fn factor_at(&self, t_s: f32) -> f32 {
        match *self {
            LoadWaveform::Constant => 1.0,
            LoadWaveform::Step { t_on_s } => {
                if t_s >= t_on_s {
                    1.0
                } else {
                    0.0
                }
            }
            LoadWaveform::Pulse { period_s, duty } => {
                let p = period_s.max(1e-6);
                let phase = (t_s / p).fract();
                if phase < duty.clamp(0.0, 1.0) {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoltageSource {
    pub name: String,
    pub net_id: u32,
    /// Optional specific pad anchor; if `None`, applies to first power pad/entry on that net.
    pub pad_id: Option<u32>,
    pub voltage_v: f32,
    pub series_resistance_ohm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurrentLoad {
    pub name: String,
    pub net_id: u32,
    pub pad_id: Option<u32>,
    /// Positive value sinks current out of the net (amps).
    pub current_a: f32,
    pub waveform: LoadWaveform,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalEnvironment {
    pub ambient_c: f32,
    /// Top surface convective heat transfer coefficient [W/(m²·K)].
    pub h_top_w_m2k: f32,
    /// Bottom surface convective heat transfer coefficient [W/(m²·K)].
    pub h_bottom_w_m2k: f32,
    /// Effective surface radiation emissivity [0..1].
    pub emissivity: f32,
    /// Optional forced airflow velocity [m/s] (enhances h_top/h_bottom).
    pub forced_airflow_ms: f32,
    /// Total transient simulation duration [s].
    pub duration_s: f32,
    /// Enables periodic 2-way electro-thermal resistance updates `σ(T)`.
    pub enable_electro_thermal_coupling: bool,
    /// Interval between coupled IR re-solves [s].
    pub coupling_interval_s: f32,
}

impl Default for ThermalEnvironment {
    fn default() -> Self {
        Self {
            ambient_c: 25.0,
            h_top_w_m2k: 12.0,
            h_bottom_w_m2k: 8.0,
            emissivity: 0.85,
            forced_airflow_ms: 0.0,
            duration_s: 30.0,
            enable_electro_thermal_coupling: true,
            coupling_interval_s: 5.0,
        }
    }
}

impl ThermalEnvironment {
    /// Effective top heat transfer coefficient including forced-air correlation.
    pub fn effective_h_top(&self) -> f64 {
        let v = self.forced_airflow_ms.max(0.0) as f64;
        self.h_top_w_m2k as f64 + 6.0 * v.powf(0.8)
    }

    /// Effective bottom heat transfer coefficient including forced-air correlation.
    pub fn effective_h_bottom(&self) -> f64 {
        let v = self.forced_airflow_ms.max(0.0) as f64;
        self.h_bottom_w_m2k as f64 + 4.0 * v.powf(0.8)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoundaryConditions {
    pub voltage_sources: Vec<VoltageSource>,
    pub current_loads: Vec<CurrentLoad>,
    pub thermal_env: ThermalEnvironment,
}

impl BoundaryConditions {
    /// Infers editable default voltage sources and current loads from net names
    /// so freshly imported KiCad boards can simulate immediately.
    pub fn auto_infer_defaults(project: &PcbProject) -> Self {
        let mut voltage_sources = Vec::new();
        let mut current_loads = Vec::new();

        for net in &project.nets {
            match net.hint {
                NetClassHint::Ground => {
                    let anchor_pad = project
                        .pads
                        .iter()
                        .find(|p| p.net_id == net.id)
                        .map(|p| p.id);
                    voltage_sources.push(VoltageSource {
                        name: format!("GND ({})", net.name),
                        net_id: net.id,
                        pad_id: anchor_pad,
                        voltage_v: 0.0,
                        series_resistance_ohm: 0.0,
                    });
                }
                NetClassHint::Power => {
                    let guessed_v = guess_rail_voltage(&net.name).unwrap_or(5.0);
                    let net_pads: Vec<_> = project
                        .pads
                        .iter()
                        .filter(|p| p.net_id == net.id)
                        .collect();
                    // Prefer connector pad (J*) as source entry, otherwise first pad.
                    let source_pad = net_pads
                        .iter()
                        .find(|p| {
                            project
                                .footprints
                                .iter()
                                .find(|f| f.id == p.footprint_id)
                                .is_some_and(|f| f.reference.starts_with('J'))
                        })
                        .or_else(|| net_pads.first())
                        .map(|p| p.id);

                    voltage_sources.push(VoltageSource {
                        name: format!("{} Rail", net.name),
                        net_id: net.id,
                        pad_id: source_pad,
                        voltage_v: guessed_v,
                        series_resistance_ohm: 0.0,
                    });

                    // Place a default load on the farthest pad on the same net if >= 2 pads exist.
                    if net_pads.len() >= 2
                        && let Some(src_id) = source_pad
                        && let Some(src_pad) = net_pads.iter().find(|p| p.id == src_id)
                        && let Some(far_pad) = net_pads.iter().filter(|p| p.id != src_id).max_by(
                            |a, b| {
                                let da = (a.pos_mm[0] - src_pad.pos_mm[0]).powi(2)
                                    + (a.pos_mm[1] - src_pad.pos_mm[1]).powi(2);
                                let db = (b.pos_mm[0] - src_pad.pos_mm[0]).powi(2)
                                    + (b.pos_mm[1] - src_pad.pos_mm[1]).powi(2);
                                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                            },
                        )
                    {
                        current_loads.push(CurrentLoad {
                            name: format!("{} Load", net.name),
                            net_id: net.id,
                            pad_id: Some(far_pad.id),
                            current_a: if guessed_v >= 12.0 { 2.0 } else { 3.5 },
                            waveform: LoadWaveform::Constant,
                        });
                    }
                }
                NetClassHint::Signal => {}
            }
        }

        Self {
            voltage_sources,
            current_loads,
            thermal_env: ThermalEnvironment::default(),
        }
    }
}

fn guess_rail_voltage(name: &str) -> Option<f32> {
    let up = name.to_ascii_uppercase();
    if up.contains("24V") {
        Some(24.0)
    } else if up.contains("12V") {
        Some(12.0)
    } else if up.contains("5V") {
        Some(5.0)
    } else if up.contains("3V3") || up.contains("3.3V") {
        Some(3.3)
    } else if up.contains("1V8") || up.contains("1.8V") {
        Some(1.8)
    } else if up.contains("VBUS") {
        Some(5.0)
    } else {
        None
    }
}
