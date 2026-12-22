use crate::model::{NetClassHint, Pad, PadKind, PcbProject, guess_rail_voltage};
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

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

    pub fn label(&self) -> &'static str {
        match self {
            LoadWaveform::Constant => "Constant",
            LoadWaveform::Step { .. } => "Step",
            LoadWaveform::Pulse { .. } => "Pulse",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoltageSource {
    pub name: String,
    pub net_id: u32,
    /// Optional owning footprint (e.g. connector J1).
    #[serde(default)]
    pub footprint_id: Option<u32>,
    /// Optional specific pad anchor; if `None`, applies to first power pad/entry on that net.
    pub pad_id: Option<u32>,
    pub voltage_v: f32,
    pub series_resistance_ohm: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurrentLoad {
    pub name: String,
    pub net_id: u32,
    #[serde(default)]
    pub footprint_id: Option<u32>,
    pub pad_id: Option<u32>,
    /// Optional return pad (e.g. connector GND pin) so return current flows through ground pours.
    #[serde(default)]
    pub return_pad_id: Option<u32>,
    /// `false` = Sink/Load (pulls current out of net), `true` = Source (injects current into net).
    #[serde(default)]
    pub is_source: bool,
    /// Magnitude of current [A].
    pub current_a: f32,
    pub waveform: LoadWaveform,
    #[serde(default = "default_true")]
    pub enabled: bool,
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
    /// Infers editable default voltage sources and current loads from net names, routed copper,
    /// and input/output connectors so freshly imported KiCad boards simulate immediately with
    /// physically connected current loops and ground return paths.
    pub fn auto_infer_defaults(project: &PcbProject) -> Self {
        let mut voltage_sources = Vec::new();
        let mut current_loads = Vec::new();

        let is_conn_pad = |footprint_id: u32| -> bool {
            project
                .footprints
                .iter()
                .find(|f| f.id == footprint_id)
                .is_some_and(|f| f.is_connector())
        };

        let is_output_connector = |footprint_id: u32| -> bool {
            project
                .footprints
                .iter()
                .find(|f| f.id == footprint_id)
                .is_some_and(|f| {
                    if !f.is_connector() {
                        return false;
                    }
                    let val = f.value.to_ascii_uppercase();
                    val.contains("OUT") || val.contains("LOAD")
                })
        };

        let find_return_gnd_pad = |footprint_id: u32, exclude_pad_id: u32| -> Option<u32> {
            project
                .pads
                .iter()
                .find(|p| {
                    p.footprint_id == footprint_id
                        && p.id != exclude_pad_id
                        && pad_is_routed(project, p)
                        && project
                            .nets
                            .iter()
                            .find(|n| n.id == p.net_id)
                            .is_some_and(|n| n.hint == NetClassHint::Ground)
                })
                .map(|p| p.id)
        };

        for net in &project.nets {
            match net.hint {
                NetClassHint::Ground => {
                    let all_net_pads: Vec<_> = project
                        .pads
                        .iter()
                        .filter(|p| p.net_id == net.id)
                        .collect();
                    let routed: Vec<_> = all_net_pads
                        .iter()
                        .copied()
                        .filter(|p| pad_is_routed(project, p))
                        .collect();
                    let pool = if routed.is_empty() {
                        &all_net_pads
                    } else {
                        &routed
                    };
                    // Prefer a routed connector GND pin as the 0.0 V return anchor.
                    let anchor_pad = pool
                        .iter()
                        .find(|p| is_conn_pad(p.footprint_id))
                        .or_else(|| pool.first())
                        .copied();
                    voltage_sources.push(VoltageSource {
                        name: format!("GND ({})", net.name),
                        net_id: net.id,
                        footprint_id: anchor_pad.map(|p| p.footprint_id),
                        pad_id: anchor_pad.map(|p| p.id),
                        voltage_v: 0.0,
                        series_resistance_ohm: 0.0,
                        enabled: true,
                    });
                }
                NetClassHint::Power => {
                    let guessed_v = guess_rail_voltage(&net.name).unwrap_or(5.0);
                    let all_net_pads: Vec<_> = project
                        .pads
                        .iter()
                        .filter(|p| p.net_id == net.id)
                        .collect();
                    let routed: Vec<_> = all_net_pads
                        .iter()
                        .copied()
                        .filter(|p| pad_is_routed(project, p))
                        .collect();
                    let pool = if routed.is_empty() {
                        &all_net_pads
                    } else {
                        &routed
                    };

                    let output_conn_pad = pool
                        .iter()
                        .find(|p| is_output_connector(p.footprint_id))
                        .copied();
                    let has_other_non_conn = output_conn_pad.is_some_and(|op| {
                        pool.iter()
                            .any(|p| p.id != op.id && !is_conn_pad(p.footprint_id))
                    });

                    let (source_pad, load_pad) = if let Some(out_pad) = output_conn_pad
                        && has_other_non_conn
                    {
                        // Output/load connector draws current from the farthest routed regulator/stage pad.
                        let src = pool
                            .iter()
                            .filter(|p| p.id != out_pad.id && !is_conn_pad(p.footprint_id))
                            .max_by(|a, b| {
                                let da = dist2(a.pos_mm, out_pad.pos_mm);
                                let db = dist2(b.pos_mm, out_pad.pos_mm);
                                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .copied();
                        (src, Some(out_pad))
                    } else {
                        let src = pool
                            .iter()
                            .find(|p| is_conn_pad(p.footprint_id))
                            .or_else(|| pool.first())
                            .copied();
                        let far = src.and_then(|src_pad| {
                            pool.iter()
                                .filter(|p| p.id != src_pad.id)
                                .max_by(|a, b| {
                                    let ca = is_conn_pad(a.footprint_id) as u8;
                                    let cb = is_conn_pad(b.footprint_id) as u8;
                                    let da = dist2(a.pos_mm, src_pad.pos_mm);
                                    let db = dist2(b.pos_mm, src_pad.pos_mm);
                                    ca.cmp(&cb).then_with(|| {
                                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                                    })
                                })
                                .copied()
                        });
                        (src, far)
                    };

                    voltage_sources.push(VoltageSource {
                        name: format!("{} Rail", net.name),
                        net_id: net.id,
                        footprint_id: source_pad.map(|p| p.footprint_id),
                        pad_id: source_pad.map(|p| p.id),
                        voltage_v: guessed_v,
                        series_resistance_ohm: 0.0,
                        enabled: true,
                    });

                    if let Some(ld_pad) = load_pad {
                        let return_pad_id = find_return_gnd_pad(ld_pad.footprint_id, ld_pad.id);
                        current_loads.push(CurrentLoad {
                            name: format!("{} Load", net.name),
                            net_id: net.id,
                            footprint_id: Some(ld_pad.footprint_id),
                            pad_id: Some(ld_pad.id),
                            return_pad_id,
                            is_source: false,
                            current_a: if guessed_v.abs() >= 12.0 { 2.0 } else { 3.5 },
                            waveform: LoadWaveform::Constant,
                            enabled: true,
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

/// Returns `true` when `pad` is physically touched by at least one same-net routed trace segment,
/// arc, via, or copper zone fill on a shared copper layer.
pub fn pad_is_routed(project: &PcbProject, pad: &Pad) -> bool {
    if pad.net_id == 0 {
        return false;
    }
    let pad_radius = 0.5 * pad.size_mm[0].max(pad.size_mm[1]);
    let pad_on_layer = |lname: &str| -> bool {
        pad.kind == PadKind::ThruHole || pad.layers.iter().any(|l| l == "*.Cu" || l == lname)
    };

    for seg in &project.segments {
        if seg.net_id == pad.net_id && pad_on_layer(&seg.layer_name) {
            let tol = pad_radius + seg.width_mm * 0.5 + 0.35;
            if point_to_segment_dist2(pad.pos_mm, seg.start_mm, seg.end_mm) <= tol * tol {
                return true;
            }
        }
    }

    for arc in &project.arcs {
        if arc.net_id == pad.net_id && pad_on_layer(&arc.layer_name) {
            let tol = pad_radius + arc.width_mm * 0.5 + 0.35;
            let tol2 = tol * tol;
            if dist2(pad.pos_mm, arc.start_mm) <= tol2
                || dist2(pad.pos_mm, arc.mid_mm) <= tol2
                || dist2(pad.pos_mm, arc.end_mm) <= tol2
            {
                return true;
            }
        }
    }

    for via in &project.vias {
        if via.net_id == pad.net_id {
            let tol = pad_radius + via.size_mm * 0.5 + 0.35;
            if dist2(pad.pos_mm, via.pos_mm) <= tol * tol {
                return true;
            }
        }
    }

    for zone in &project.zones {
        if zone.is_keepout || zone.net_id != pad.net_id || !pad_on_layer(&zone.layer_name) {
            continue;
        }
        let polys = if !zone.filled_polygons.is_empty() {
            &zone.filled_polygons
        } else if zone.outline.len() >= 3 {
            std::slice::from_ref(&zone.outline)
        } else {
            continue;
        };
        if polys
            .iter()
            .any(|poly| point_in_poly(pad.pos_mm[0], pad.pos_mm[1], poly))
        {
            return true;
        }
    }

    false
}

fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

fn point_to_segment_dist2(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let ab2 = abx * abx + aby * aby;
    let t = if ab2 > 1e-8 {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let qx = a[0] + t * abx;
    let qy = a[1] + t * aby;
    let dx = p[0] - qx;
    let dy = p[1] - qy;
    dx * dx + dy * dy
}

fn point_in_poly(x: f32, y: f32, poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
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
