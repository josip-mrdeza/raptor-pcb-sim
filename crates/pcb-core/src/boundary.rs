use crate::model::{NetClassHint, Pad, PadKind, PcbProject, guess_rail_voltage};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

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
    Ramp {
        t_rise_s: f32,
    },
    Sine {
        freq_hz: f32,
        offset: f32,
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
                let phase = (t_s / p).rem_euclid(1.0);
                if phase < duty.clamp(0.0, 1.0) {
                    1.0
                } else {
                    0.0
                }
            }
            LoadWaveform::Ramp { t_rise_s } => {
                let tr = t_rise_s.max(1e-9);
                (t_s / tr).clamp(0.0, 1.0)
            }
            LoadWaveform::Sine { freq_hz, offset } => {
                offset + (std::f32::consts::TAU * freq_hz * t_s).sin()
            }
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            LoadWaveform::Constant => "Constant",
            LoadWaveform::Step { .. } => "Step",
            LoadWaveform::Pulse { .. } => "Pulse",
            LoadWaveform::Ramp { .. } => "Ramp",
            LoadWaveform::Sine { .. } => "Sine",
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
    #[serde(default)]
    pub waveform: LoadWaveform,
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

        let is_power_input_connector = |footprint_id: u32| -> bool {
            project
                .footprints
                .iter()
                .find(|f| f.id == footprint_id)
                .is_some_and(|f| {
                    if !f.is_connector() {
                        return false;
                    }
                    let val = f.value.to_ascii_uppercase();
                    val.contains("DC_IN")
                        || val.contains("VIN")
                        || val.contains("PWR_IN")
                        || val.contains("SUPPLY")
                        || val.contains("INPUT")
                })
        };

        let pad_area_mm2 = |p: &Pad| -> f32 { p.size_mm[0] * p.size_mm[1] };

        let is_power_stage_pad = |p: &Pad| -> bool {
            let area = pad_area_mm2(p);
            if area >= 1.8 {
                return true;
            }
            project
                .footprints
                .iter()
                .find(|f| f.id == p.footprint_id)
                .is_some_and(|f| {
                    let r = f.reference.to_ascii_uppercase();
                    f.is_connector()
                        || r.starts_with('Q')
                        || r.starts_with('L')
                        || r.starts_with('F')
                        || r.starts_with('U')
                })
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
                    val.contains("OUT")
                        || val.contains("LOAD")
                        || val.contains("BATT")
                        || val.contains("PACK")
                })
        };

        // Precompute context-aware rail voltages from sibling nets (e.g. +VIN_30V -> +VIN_PROT/+VIN_FUSED,
        // and multi-cell BMS nets CELL1..CELLn + +BATT -> (n+1) * 4.2 V for +BATT/+BUCK_OUT/+BUCK_SENSED).
        let explicit_vin_v: Option<f32> = project.nets.iter().find_map(|n| {
            let base = n.name.trim().to_ascii_uppercase();
            let base = base.rsplit('/').next().unwrap_or(&base);
            if base.contains("VIN") {
                guess_rail_voltage(&n.name)
            } else {
                None
            }
        });
        let max_cell_index: u32 = project
            .nets
            .iter()
            .filter_map(|n| {
                let base = n.name.trim().to_ascii_uppercase();
                let base = base.rsplit('/').next().unwrap_or(&base);
                base.strip_prefix("CELL").and_then(|s| s.parse::<u32>().ok())
            })
            .max()
            .unwrap_or(0);
        let inferred_batt_v: Option<f32> = if max_cell_index >= 1 {
            // CELL1..CELL3 + +BATT = 4S Li-Ion (4 * 4.2 V = 16.8 V full charge).
            Some((max_cell_index + 1) as f32 * 4.2)
        } else {
            None
        };

        let infer_rail_voltage = |net_name: &str| -> f32 {
            if let Some(v) = guess_rail_voltage(net_name) {
                return v;
            }
            let up = net_name.trim().to_ascii_uppercase();
            let base = up.rsplit('/').next().unwrap_or(&up);
            if base.contains("VIN")
                && let Some(v) = explicit_vin_v
            {
                return v;
            }
            if (base.contains("BATT") || base.contains("BAT") || base.contains("BUCK"))
                && let Some(v) = inferred_batt_v
            {
                return v;
            }
            5.0
        };

        // Estimate realistic default load current from rail copper capacity (zones / trace widths)
        // and rail role so narrow 0.25 mm logic/driver rails (+3V3, +12V_DRV) aren't overloaded.
        let infer_rail_load_a = |net_id: u32, net_name: &str, v_rail: f32| -> f32 {
            let up = net_name.trim().to_ascii_uppercase();
            let base = up.rsplit('/').next().unwrap_or(&up);
            if base.contains("DRV") || base.contains("REF") || base.contains("BIAS") {
                return 0.1;
            }
            let has_power_zone = project
                .zones
                .iter()
                .any(|z| !z.is_keepout && z.net_id == net_id && !z.filled_polygons.is_empty());
            let max_trace_w = project
                .segments
                .iter()
                .filter(|s| s.net_id == net_id)
                .map(|s| s.width_mm)
                .fold(0.0f32, f32::max);
            if base.contains("3V3") || base.contains("3.3V") || base.contains("1V8") {
                return if max_trace_w >= 0.8 { 1.5 } else { 0.25 };
            }
            if has_power_zone || max_trace_w >= 1.0 {
                if v_rail.abs() >= 12.0 { 2.0 } else { 3.5 }
            } else {
                0.5
            }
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

        // Precompute ground nets and nets pulled to ground via a 2-pin resistor (used to identify
        // passively-biased reverse-polarity PMOS gates such as Q1/Q2 without collapsing MCU switches).
        let ground_net_ids: HashSet<u32> = project
            .nets
            .iter()
            .filter(|n| n.hint == NetClassHint::Ground)
            .map(|n| n.id)
            .collect();
        let mut resistor_to_gnd_nets: HashSet<u32> = HashSet::new();
        for fp in &project.footprints {
            if fp.dnp {
                continue;
            }
            let pfx: String = fp
                .reference
                .chars()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect::<String>()
                .to_ascii_uppercase();
            if pfx != "R" {
                continue;
            }
            let lpins = fp.logical_pins(&project.pads);
            if lpins.len() == 2 {
                let (na, nb) = (lpins[0].net_id, lpins[1].net_id);
                if ground_net_ids.contains(&na) && nb != 0 && !ground_net_ids.contains(&nb) {
                    resistor_to_gnd_nets.insert(nb);
                } else if ground_net_ids.contains(&nb) && na != 0 && !ground_net_ids.contains(&na) {
                    resistor_to_gnd_nets.insert(na);
                }
            }
        }

        // Group passively connected Power nets (Fuse, low-Ohm R/Kelvin shunt <= 10 Ohm,
        // Power-to-Power Inductor/Ferrite, or passively-biased series Power<->Power pass MOSFET)
        // so downstream rails don't receive redundant stiff ideal VoltageSources.
        let power_net_ids: HashSet<u32> = project
            .nets
            .iter()
            .filter(|n| n.hint == NetClassHint::Power)
            .map(|n| n.id)
            .collect();
        let mut uf_parent: HashMap<u32, u32> = power_net_ids.iter().map(|&id| (id, id)).collect();
        let uf_find = |mut x: u32, parent: &mut HashMap<u32, u32>| -> u32 {
            let mut root = x;
            while let Some(&p) = parent.get(&root) {
                if p == root {
                    break;
                }
                root = p;
            }
            while let Some(&p) = parent.get(&x) {
                if p == root {
                    break;
                }
                parent.insert(x, root);
                x = p;
            }
            root
        };
        let mut uf_union = |a: u32, b: u32| {
            let ra = uf_find(a, &mut uf_parent);
            let rb = uf_find(b, &mut uf_parent);
            if ra != rb {
                uf_parent.insert(rb, ra);
            }
        };

        for fp in &project.footprints {
            if fp.dnp {
                continue;
            }
            let pfx: String = fp
                .reference
                .chars()
                .take_while(|c| c.is_ascii_alphabetic())
                .collect::<String>()
                .to_ascii_uppercase();
            let sym = fp.symbol_lib_id.as_deref().unwrap_or("").to_ascii_lowercase();
            let val_low = fp.value.to_ascii_lowercase();

            // Bridge passively-biased series Power<->Power pass MOSFETs (e.g. reverse-polarity
            // protection PMOS Q1/Q2 whose gate pulls to GND via resistor R1), while keeping
            // active MCU-controlled switches (e.g. Q7/Q8) independent.
            if pfx == "Q"
                || sym.contains("transistor_fet")
                || sym.contains("pmos")
                || sym.contains("nmos")
            {
                let lpins = fp.logical_pins(&project.pads);
                let mut p_nets: Vec<u32> = Vec::new();
                let mut gate_pulled_to_gnd = false;
                for lp in &lpins {
                    if power_net_ids.contains(&lp.net_id) {
                        if !p_nets.contains(&lp.net_id) {
                            p_nets.push(lp.net_id);
                        }
                    } else if resistor_to_gnd_nets.contains(&lp.net_id) {
                        gate_pulled_to_gnd = true;
                    }
                }
                let forced_on = fp
                    .properties
                    .get("Sim.State")
                    .or_else(|| fp.properties.get("sim.state"))
                    .is_some_and(|s| matches!(s.trim().to_ascii_uppercase().as_str(), "ON" | "CLOSED" | "1"));
                let is_pmos = sym.contains("pmos")
                    || val_low.contains("pmos")
                    || val_low.contains("p-ch")
                    || val_low.contains("ao3401")
                    || val_low.contains("aon6411");
                if p_nets.len() == 2 && (forced_on || (is_pmos && gate_pulled_to_gnd)) {
                    uf_union(p_nets[0], p_nets[1]);
                }
                continue;
            }

            let is_fuse = pfx == "F" || sym.contains(":fuse") || sym.contains("polyfuse");
            let is_ind_fb = pfx == "L"
                || pfx == "FB"
                || sym == "device:l"
                || sym.starts_with("device:l_")
                || sym.contains("ferrite");
            let is_low_r = (pfx == "R" || sym == "device:r" || sym.starts_with("device:r_"))
                && parse_low_ohm_value(&fp.value)
                    .or_else(|| {
                        fp.properties
                            .get("R")
                            .or_else(|| fp.properties.get("Resistance"))
                            .and_then(|s| parse_low_ohm_value(s))
                    })
                    .is_some_and(|r| r <= 10.0);
            if !(is_fuse || is_ind_fb || is_low_r) {
                continue;
            }
            let lpins = fp.logical_pins(&project.pads);
            let pair = if lpins.len() == 4 && is_low_r {
                // 4-terminal Kelvin shunt: main current path spans pin 1 <-> pin 4.
                Some((lpins[0].net_id, lpins[3].net_id))
            } else if lpins.len() >= 2 {
                Some((lpins[0].net_id, lpins[1].net_id))
            } else {
                None
            };
            if let Some((na, nb)) = pair
                && na != nb
                && power_net_ids.contains(&na)
                && power_net_ids.contains(&nb)
            {
                uf_union(na, nb);
            }
        }

        // Elect one primary feed net AND one terminal load net per passively connected power cluster.
        let mut clusters: HashMap<u32, Vec<u32>> = HashMap::new();
        for &nid in &power_net_ids {
            let root = uf_find(nid, &mut uf_parent);
            clusters.entry(root).or_default().push(nid);
        }
        let mut primary_power_nets: HashSet<u32> = HashSet::new();
        let mut load_power_nets: HashSet<u32> = HashSet::new();
        for members in clusters.values() {
            if members.len() == 1 {
                primary_power_nets.insert(members[0]);
                load_power_nets.insert(members[0]);
                continue;
            }
            let best_src = members.iter().copied().max_by_key(|&nid| {
                let nname = project.net_name(nid).to_ascii_uppercase();
                let base = nname.rsplit('/').next().unwrap_or(&nname);
                let net_pads: Vec<&Pad> = project.pads.iter().filter(|p| p.net_id == nid).collect();
                let has_pwr_in_conn = net_pads
                    .iter()
                    .any(|p| pad_is_routed(project, p) && is_power_input_connector(p.footprint_id));
                let has_non_out_conn = net_pads.iter().any(|p| {
                    pad_is_routed(project, p)
                        && is_conn_pad(p.footprint_id)
                        && !is_output_connector(p.footprint_id)
                });
                let has_ind_or_reg = net_pads.iter().any(|p| {
                    project
                        .footprints
                        .iter()
                        .find(|f| f.id == p.footprint_id)
                        .is_some_and(|f| {
                            let r = f.reference.to_ascii_uppercase();
                            r.starts_with('L') || r.starts_with('U')
                        })
                });
                let is_downstream_name = base.contains("SENSED")
                    || base.contains("FUSED")
                    || base.contains("FILT")
                    || base.contains("POST");
                let is_primary_name = base.contains("OUT") || base.contains("PROT") || base.contains("VIN");
                let max_area_key = net_pads
                    .iter()
                    .filter(|p| pad_is_routed(project, p))
                    .map(|p| (pad_area_mm2(p) * 100.0) as i64)
                    .max()
                    .unwrap_or(0);
                (
                    has_pwr_in_conn as u8,
                    has_non_out_conn as u8,
                    (!is_downstream_name) as u8,
                    has_ind_or_reg as u8,
                    is_primary_name as u8,
                    max_area_key,
                    std::cmp::Reverse(nid),
                )
            });
            if let Some(pid) = best_src {
                primary_power_nets.insert(pid);
            }
            let best_load = members.iter().copied().max_by_key(|&nid| {
                let nname = project.net_name(nid).to_ascii_uppercase();
                let base = nname.rsplit('/').next().unwrap_or(&nname);
                let net_pads: Vec<&Pad> = project.pads.iter().filter(|p| p.net_id == nid).collect();
                let has_out_conn = net_pads
                    .iter()
                    .any(|p| pad_is_routed(project, p) && is_output_connector(p.footprint_id));
                let is_downstream_name = base.contains("SENSED")
                    || base.contains("FUSED")
                    || base.contains("FILT")
                    || base.contains("POST");
                let not_primary = best_src != Some(nid);
                let max_area_key = net_pads
                    .iter()
                    .filter(|p| pad_is_routed(project, p))
                    .map(|p| (pad_area_mm2(p) * 100.0) as i64)
                    .max()
                    .unwrap_or(0);
                (
                    has_out_conn as u8,
                    is_downstream_name as u8,
                    not_primary as u8,
                    max_area_key,
                    std::cmp::Reverse(nid),
                )
            });
            if let Some(lid) = best_load {
                load_power_nets.insert(lid);
            }
        }

        let infer_default_source_r_ohm = |net_id: u32, net_name: &str| -> f32 {
            let up = net_name.trim().to_ascii_uppercase();
            let base = up.rsplit('/').next().unwrap_or(&up);
            if base.contains("3V3")
                || base.contains("3.3V")
                || base.contains("1V8")
                || base.contains("5V")
                || base.contains("DRV")
                || base.contains("REF")
                || base.contains("BIAS")
            {
                return 0.10;
            }
            let has_power_zone = project
                .zones
                .iter()
                .any(|z| !z.is_keepout && z.net_id == net_id && !z.filled_polygons.is_empty());
            let max_trace_w = project
                .segments
                .iter()
                .filter(|s| s.net_id == net_id)
                .map(|s| s.width_mm)
                .fold(0.0f32, f32::max);
            if !has_power_zone && max_trace_w < 0.8 {
                0.10
            } else {
                0.05
            }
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
                    // Prefer a routed power-input connector GND pin (or largest connector GND pad) as the 0.0 V return anchor.
                    let anchor_pad = pool
                        .iter()
                        .filter(|p| is_power_input_connector(p.footprint_id))
                        .max_by(|a, b| {
                            pad_area_mm2(a)
                                .partial_cmp(&pad_area_mm2(b))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .or_else(|| {
                            pool.iter()
                                .filter(|p| is_conn_pad(p.footprint_id))
                                .max_by(|a, b| {
                                    pad_area_mm2(a)
                                        .partial_cmp(&pad_area_mm2(b))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                        })
                        .or_else(|| pool.first())
                        .copied();
                    voltage_sources.push(VoltageSource {
                        name: format!("GND ({})", net.name),
                        net_id: net.id,
                        footprint_id: anchor_pad.map(|p| p.footprint_id),
                        pad_id: anchor_pad.map(|p| p.id),
                        voltage_v: 0.0,
                        series_resistance_ohm: 0.0,
                        waveform: LoadWaveform::Constant,
                        enabled: true,
                    });
                }
                NetClassHint::Power => {
                    let guessed_v = infer_rail_voltage(&net.name);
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

                    // On power rails, prefer power-stage pads (connectors, MOSFETs, inductors, fuses,
                    // ICs, shunts >= 1.8 mm²) over tiny 0402/0603 bias/sense passives so multi-amp loads
                    // aren't routed through 0.25 mm signal taps.
                    let power_pool: Vec<_> = pool
                        .iter()
                        .copied()
                        .filter(|p| is_power_stage_pad(p))
                        .collect();
                    let active_pool: &[&Pad] = if power_pool.len() >= 2 {
                        &power_pool
                    } else {
                        pool
                    };

                    let output_conn_pad = active_pool
                        .iter()
                        .filter(|p| is_output_connector(p.footprint_id))
                        .max_by(|a, b| {
                            pad_area_mm2(a)
                                .partial_cmp(&pad_area_mm2(b))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .copied();
                    let has_other_non_conn = output_conn_pad.is_some_and(|op| {
                        active_pool
                            .iter()
                            .any(|p| p.id != op.id && !is_conn_pad(p.footprint_id))
                    });

                    let (source_pad, load_pad) = if let Some(out_pad) = output_conn_pad
                        && has_other_non_conn
                    {
                        // Output/load connector draws current from the farthest routed power-stage pad.
                        let src = active_pool
                            .iter()
                            .filter(|p| p.id != out_pad.id && !is_conn_pad(p.footprint_id))
                            .max_by(|a, b| {
                                let aa = pad_area_mm2(a);
                                let ab = pad_area_mm2(b);
                                let da = dist2(a.pos_mm, out_pad.pos_mm);
                                let db = dist2(b.pos_mm, out_pad.pos_mm);
                                (aa >= 1.8)
                                    .cmp(&(ab >= 1.8))
                                    .then_with(|| {
                                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                                    })
                            })
                            .copied();
                        (src, Some(out_pad))
                    } else {
                        let src = active_pool
                            .iter()
                            .filter(|p| is_conn_pad(p.footprint_id))
                            .max_by(|a, b| {
                                pad_area_mm2(a)
                                    .partial_cmp(&pad_area_mm2(b))
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .or_else(|| {
                                active_pool.iter().max_by(|a, b| {
                                    pad_area_mm2(a)
                                        .partial_cmp(&pad_area_mm2(b))
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                })
                            })
                            .copied();
                        let far = src.and_then(|src_pad| {
                            active_pool
                                .iter()
                                .filter(|p| {
                                    p.id != src_pad.id && p.footprint_id != src_pad.footprint_id
                                })
                                .max_by(|a, b| {
                                    let ca = is_conn_pad(a.footprint_id) as u8;
                                    let cb = is_conn_pad(b.footprint_id) as u8;
                                    let pa = (pad_area_mm2(a) >= 1.8) as u8;
                                    let pb = (pad_area_mm2(b) >= 1.8) as u8;
                                    let da = dist2(a.pos_mm, src_pad.pos_mm);
                                    let db = dist2(b.pos_mm, src_pad.pos_mm);
                                    ca.cmp(&cb).then_with(|| pa.cmp(&pb)).then_with(|| {
                                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                                    })
                                })
                                .or_else(|| {
                                    active_pool.iter().find(|p| p.id != src_pad.id)
                                })
                                .copied()
                        });
                        (src, far)
                    };

                    if primary_power_nets.contains(&net.id) {
                        voltage_sources.push(VoltageSource {
                            name: format!("{} Rail", net.name),
                            net_id: net.id,
                            footprint_id: source_pad.map(|p| p.footprint_id),
                            pad_id: source_pad.map(|p| p.id),
                            voltage_v: guessed_v,
                            series_resistance_ohm: infer_default_source_r_ohm(net.id, &net.name),
                            waveform: LoadWaveform::Constant,
                            enabled: true,
                        });
                    }

                    if load_power_nets.contains(&net.id)
                        && let Some(ld_pad) = load_pad
                    {
                        let return_pad_id = find_return_gnd_pad(ld_pad.footprint_id, ld_pad.id);
                        current_loads.push(CurrentLoad {
                            name: format!("{} Load", net.name),
                            net_id: net.id,
                            footprint_id: Some(ld_pad.footprint_id),
                            pad_id: Some(ld_pad.id),
                            return_pad_id,
                            is_source: false,
                            current_a: infer_rail_load_a(net.id, &net.name, guessed_v),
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

fn parse_low_ohm_value(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().replace('Ω', "R").replace(',', ".");
    for tok in cleaned.split(['_', '/', ' ', '@', '(', ')', ';']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let tu = t.to_ascii_uppercase();
        if tu.ends_with('%') || tu.ends_with('W') || tu.ends_with('V') || tu.ends_with('A') {
            continue;
        }
        let chars: Vec<char> = t.chars().collect();
        if chars.is_empty() || !chars[0].is_ascii_digit() {
            continue;
        }
        let mut i = 0usize;
        let mut num = String::new();
        let mut seen_dot = false;
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_digit() {
                num.push(c);
                i += 1;
            } else if c == '.' && !seen_dot {
                seen_dot = true;
                num.push(c);
                i += 1;
            } else {
                break;
            }
        }
        let Ok(base) = num.parse::<f64>() else {
            continue;
        };
        if i >= chars.len() {
            return Some(base);
        }
        let c1 = chars[i];
        let rest: String = chars[i + 1..].iter().collect();
        let frac: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        let tail = &rest[frac.len()..];
        if (c1 == 'R' || c1 == 'r') && (tail.is_empty() || tail.eq_ignore_ascii_case("ohm")) {
            if !seen_dot && !frac.is_empty() {
                if let Ok(v) = format!("{num}.{frac}").parse::<f64>() {
                    return Some(v);
                }
            } else if frac.is_empty() {
                return Some(base);
            }
        } else if c1 == 'm'
            && (tail.is_empty()
                || tail.eq_ignore_ascii_case("R")
                || tail.eq_ignore_ascii_case("ohm"))
        {
            if !seen_dot && !frac.is_empty() {
                if let Ok(v) = format!("{num}.{frac}").parse::<f64>() {
                    return Some(v * 1e-3);
                }
            } else if frac.is_empty() {
                return Some(base * 1e-3);
            }
        } else if (c1 == 'k' || c1 == 'K' || c1 == 'M')
            && (tail.is_empty() || tail.eq_ignore_ascii_case("R") || tail.eq_ignore_ascii_case("ohm"))
        {
            // Clearly > 10 Ω
            return None;
        }
    }
    None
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
