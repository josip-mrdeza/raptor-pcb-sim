//! Extracts a deduplicated RLC + semiconductor + source circuit netlist from a KiCad `PcbProject`,
//! including an engineering SI value parser supporting RKM notation, tolerances, and voltage ratings.

use crate::copper_graph::{CopperBranch, build_copper_network};
use pcb_core::{Footprint, LoadWaveform, NetClassHint, PcbProject};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiUnitKind {
    Ohms,
    Farads,
    Henries,
    Volts,
}

/// Parses real-world KiCad engineering values (including IEC RKM notation, Unicode `µ`/`μ`/`Ω`,
/// and trailing ratings like `4k7`, `10mR_1%`, `0.1uF_50V`, `470uF_10V`, `2.2µF`, `22pF`,
/// `10uH_8A`, `600R@100MHz`, `0R`, `1M`, `SMBJ33A`, `5V1`).
pub fn parse_si_value(raw: &str, kind: SiUnitKind) -> Option<f64> {
    let cleaned = raw
        .trim()
        .replace(['µ', 'μ'], "u")
        .replace('Ω', "R")
        .replace(',', ".");
    if cleaned.is_empty() {
        return None;
    }

    // Handle TVS / Zener shorthand tokens like `SMBJ33A`, `SMAJ15CA`, `BZX84C5V1`, `BZT52C15`, `MMSZ5231B`.
    if kind == SiUnitKind::Volts {
        let up = cleaned.to_ascii_uppercase();
        for pfx in [
            "SMBJ", "SMAJ", "SMCJ", "P6KE", "1.5KE", "BZX84C", "BZX55C", "BZX384C", "BZX384B",
            "BZT52C", "BZT52B", "MMSZ", "MMBZ", "SZMMBZ", "SMAZ", "SMBZ", "1N47", "1N52",
            "PESD", "TPD",
        ] {
            if let Some(rest) = up.strip_prefix(pfx) {
                let digits: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'V')
                    .collect();
                if let Some(v) = parse_single_si_token(&digits, SiUnitKind::Volts) {
                    return Some(v);
                }
            }
        }
    }

    // Split into candidate tokens on common separators (`_`, `/`, space, `@`, `(`, `)`, `;`).
    for tok in cleaned.split(['_', '/', ' ', '@', '(', ')', ';']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        // Skip obvious voltage/current/power/tolerance ratings when searching for R/C/L.
        let tup = t.to_ascii_uppercase();
        if matches!(kind, SiUnitKind::Ohms | SiUnitKind::Farads | SiUnitKind::Henries)
            && (tup.ends_with('%')
                || tup.ends_with("PPM")
                || tup.ends_with('W')
                || tup.ends_with("MW")
                || (tup.ends_with('V') && !tup.contains('R'))
                || (tup.ends_with('A') && !tup.contains('R'))
                || tup.ends_with("HZ")
                || tup.ends_with("MHZ")
                || tup.ends_with("KHZ"))
        {
            continue;
        }
        if let Some(val) = parse_single_si_token(t, kind) {
            return Some(val);
        }
    }
    None
}

fn si_prefix_scale(ch: char, kind: SiUnitKind) -> Option<f64> {
    match ch {
        'p' | 'P' => Some(1e-12),
        'n' | 'N' => Some(1e-9),
        'u' | 'U' => Some(1e-6),
        'm' => Some(1e-3),
        'M' => match kind {
            SiUnitKind::Ohms => Some(1e6),
            SiUnitKind::Farads | SiUnitKind::Henries => Some(1e-3),
            SiUnitKind::Volts => Some(1e-3),
        },
        'k' | 'K' => Some(1e3),
        'G' | 'g' => Some(1e9),
        _ => None,
    }
}

fn parse_single_si_token(tok: &str, kind: SiUnitKind) -> Option<f64> {
    let unit_chars: &[char] = match kind {
        SiUnitKind::Ohms => &['R', 'r'],
        SiUnitKind::Farads => &['F', 'f'],
        SiUnitKind::Henries => &['H', 'h'],
        SiUnitKind::Volts => &['V', 'v'],
    };

    let bytes: Vec<char> = tok.chars().collect();
    if bytes.is_empty() || !bytes[0].is_ascii_digit() {
        return None;
    }

    // Consume leading digits and optional decimal point.
    let mut i = 0usize;
    let mut num_str = String::new();
    let mut seen_dot = false;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_digit() {
            num_str.push(c);
            i += 1;
        } else if c == '.' && !seen_dot {
            seen_dot = true;
            num_str.push(c);
            i += 1;
        } else {
            break;
        }
    }
    let base: f64 = num_str.parse().ok()?;
    if !base.is_finite() {
        return None;
    }

    if i >= bytes.len() {
        // Bare number (e.g. `100`, `4700`). Return only if positive.
        return (base > 0.0).then_some(base);
    }

    let c1 = bytes[i];
    // Handle IEC RKM notation: `4k7`, `10R5`, `4u7`, `2n2`, `5V1`, `0R01`
    let after_c1: String = bytes[i + 1..].iter().collect();
    let frac_digits: String = after_c1
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let rest_after_frac = &after_c1[frac_digits.len()..];

    let has_valid_tail = |tail: &str| -> bool {
        if tail.is_empty() {
            return true;
        }
        let tu = tail.to_ascii_uppercase();
        if tu.starts_with('%') {
            return true;
        }
        if tu == "OHM" || tu == "OHMS" {
            return kind == SiUnitKind::Ohms;
        }
        let mut tc = tail.chars();
        if let Some(u) = tc.next()
            && unit_chars.contains(&u)
        {
            return tc.next().is_none();
        }
        // Special case: `MEG` for megaohms
        if kind == SiUnitKind::Ohms && tu == "MEG" {
            return true;
        }
        // Handle `mR`, `mOhm`, `kOhm` where `c1` is prefix and tail is unit
        false
    };

    // Case 1: `c1` is the unit letter itself (e.g., `10R`, `4R7`, `5V1`, `22F`).
    if unit_chars.contains(&c1) && (kind != SiUnitKind::Ohms || !seen_dot || frac_digits.is_empty())
    {
        if !seen_dot && !frac_digits.is_empty() {
            let val: f64 = format!("{num_str}.{frac_digits}").parse().ok()?;
            if rest_after_frac.is_empty() {
                return Some(val);
            }
        } else if after_c1.is_empty()
            || (kind == SiUnitKind::Ohms && after_c1.eq_ignore_ascii_case("ohm"))
            || (kind == SiUnitKind::Volts && after_c1.eq_ignore_ascii_case("DC"))
        {
            return Some(base);
        }
    }

    // Case 2: `MEG` prefix for Ohms (e.g. `1MEG`, `2.2meg`).
    if kind == SiUnitKind::Ohms && bytes[i..].iter().collect::<String>().to_ascii_uppercase().starts_with("MEG") {
        return Some(base * 1e6);
    }

    // Case 3: `c1` is an SI prefix (`p`, `n`, `u`, `m`, `M`, `k`, `K`, `G`).
    if let Some(scale) = si_prefix_scale(c1, kind) {
        if !seen_dot && !frac_digits.is_empty() && has_valid_tail(rest_after_frac) {
            let val: f64 = format!("{num_str}.{frac_digits}").parse().ok()?;
            return Some(val * scale);
        }
        if frac_digits.is_empty() && has_valid_tail(&after_c1) {
            return Some(base * scale);
        }
        // Special handling for `mR` / `mOhm` / `uF` / `uH` / `kR` / `MOhm` already handled by `has_valid_tail`.
        // Also allow trailing `C`/`A` on TVS/Zener like `5V1` or `100nX7R`.
        if frac_digits.is_empty()
            && after_c1.len() == 1
            && unit_chars.contains(&after_c1.chars().next().unwrap_or(' '))
        {
            return Some(base * scale);
        }
    }

    // Case 4: `c1` is `m` or `M` in `mOHM` / `MOHM`
    if kind == SiUnitKind::Ohms && (c1 == 'm' || c1 == 'M') && after_c1.eq_ignore_ascii_case("OHM") {
        let scale = if c1 == 'm' { 1e-3 } else { 1e6 };
        return Some(base * scale);
    }

    None
}

/// Terminal pin metadata connecting a logical component pin to an MNA node and physical pads.
#[derive(Debug, Clone)]
pub struct ComponentPin {
    pub pin_number: String,
    pub net_id: u32,
    pub net_name: String,
    pub node: usize, // 0 = GND
    pub pad_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum ExtractedKind {
    Resistor {
        r_ohm: f64,
    },
    Capacitor {
        c_f: f64,
        esr_ohm: f64,
    },
    Inductor {
        l_h: f64,
        dcr_ohm: f64,
    },
    Fuse {
        r_ohm: f64,
    },
    Diode {
        is_a: f64,
        n_ideality: f64,
        r_series: f64,
        v_br: Option<f64>,
        bidirectional: bool,
    },
    MultiDiode {
        is_a: f64,
        n_ideality: f64,
        r_series: f64,
        common_pin_idx: usize,
        common_is_cathode: bool,
    },
    Mosfet {
        is_pmos: bool,
        gate_pin_idx: usize,
        drain_pin_idx: usize,
        source_pin_idx: usize,
        rds_on: f64,
        v_th: f64,
        force_state: Option<bool>, // Some(true) = forced ON, Some(false) = forced OFF
    },
}

#[derive(Debug, Clone)]
pub struct ExtractedComponent {
    pub footprint_id: u32,
    pub reference: String,
    pub value: String,
    pub kind: ExtractedKind,
    /// For 2-terminal parts: `pins[0]` is pin A (anode / +), `pins[1]` is pin B (cathode / -).
    /// For MOSFETs: `pins[gate_pin_idx]`, `pins[drain_pin_idx]`, `pins[source_pin_idx]`.
    pub pins: Vec<ComponentPin>,
}

#[derive(Debug, Clone)]
pub struct ExtractedVSource {
    pub name: String,
    pub footprint_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub net_id: u32,
    pub node: usize,
    pub voltage_v: f64,
    pub series_r_ohm: f64,
    pub waveform: LoadWaveform,
}

#[derive(Debug, Clone)]
pub struct ExtractedCurrentLoad {
    pub name: String,
    pub footprint_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub net_id: u32,
    pub node_pos: usize,
    pub node_ret: usize,
    pub is_source: bool,
    pub current_a: f64,
    pub waveform: LoadWaveform,
}

#[derive(Debug, Clone)]
pub struct ExtractedCircuit {
    /// Number of non-ground electrical nodes (`1..=num_nodes`); node `0` is `GND`.
    pub num_nodes: usize,
    pub net_to_node: HashMap<u32, usize>,
    pub node_to_net: Vec<u32>,
    /// Physical pad ID -> global MNA node index (0 = GND anchor).
    pub pad_to_node: HashMap<u32, usize>,
    /// Series-reduced physical copper RL branches (traces, arcs, vias, zone spread, virtual ties).
    pub copper_branches: Vec<CopperBranch>,
    pub components: Vec<ExtractedComponent>,
    pub v_sources: Vec<ExtractedVSource>,
    pub c_loads: Vec<ExtractedCurrentLoad>,
    /// All deduplicated logical pins per footprint for waveform recording (including ICs/connectors).
    pub tracked_pins: HashMap<u32, (String, Vec<ComponentPin>)>,
    pub summary: String,
    pub warnings: Vec<String>,
}

fn ref_prefix(reference: &str) -> String {
    reference
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase()
}

fn lookup_prop_si(fp: &Footprint, keys: &[&str], kind: SiUnitKind) -> Option<f64> {
    for k in keys {
        for (pk, pv) in &fp.properties {
            if pk.eq_ignore_ascii_case(k)
                && let Some(v) = parse_si_value(pv, kind)
            {
                return Some(v);
            }
        }
    }
    None
}

struct DiodeClassInfo {
    is_led: bool,
    is_schottky: bool,
    is_tvs: bool,
    bidirectional: bool,
    bom_mismatch_warning: bool,
    v_br: Option<f64>,
    pin_map: HashMap<String, String>,
}

fn parse_sim_pin_map(fp: &Footprint) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(raw) = fp.properties.get("Sim.PinMap") else {
        return map;
    };
    for pair in raw.split(',') {
        if let Some((num, name)) = pair.split_once('=') {
            let n = num.trim();
            let nm = name.trim();
            if !n.is_empty() && !nm.is_empty() {
                map.insert(n.to_string(), nm.to_string());
            }
        }
    }
    map
}

fn classify_diode_footprint(fp: &Footprint, sym: &str, val: &str, val_low: &str) -> DiodeClassInfo {
    let sym_desc = fp
        .properties
        .get("Sim.SymbolDesc")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let pin_map = parse_sim_pin_map(fp);

    let is_led = sym.contains("led") || val_low.contains("led") || sym_desc.contains("led");
    let is_schottky = sym.contains("schottky")
        || sym_desc.contains("schottky")
        || val_low.contains("ss3")
        || val_low.contains("ss5")
        || val_low.contains("ss1")
        || val_low.contains("bat54")
        || val_low.contains("mbr")
        || val_low.contains("b5819")
        || val_low.contains("1n58");
    let is_tvs = val_low.contains("smbj")
        || val_low.contains("smaj")
        || val_low.contains("smcj")
        || val_low.contains("p6ke")
        || val_low.contains("tvs")
        || sym.contains("tvs")
        || sym_desc.contains("transient-voltage-suppression")
        || sym_desc.contains("tvs");
    let is_zener = is_tvs
        || sym.contains("zener")
        || sym_desc.contains("zener")
        || val_low.contains("bzx")
        || val_low.contains("bzt52")
        || val_low.contains("mmbz")
        || val_low.contains("mmsz")
        || val_low.contains("smaz")
        || val_low.contains("smbz")
        || val_low.contains("1n47")
        || val_low.contains("zener");

    let sym_has_a1_a2 = pin_map.values().any(|v| v.eq_ignore_ascii_case("A1"))
        && pin_map.values().any(|v| v.eq_ignore_ascii_case("A2"))
        && !pin_map.values().any(|v| v.eq_ignore_ascii_case("K"));
    let sym_says_bidir =
        sym_desc.contains("bidirectional") || sym.contains("bidirectional") || sym_has_a1_a2;
    let val_says_bidir = val_low.contains("ca") || val_low.contains("bidir");
    let val_says_unidir = is_tvs
        && !val_says_bidir
        && val_low.ends_with('a')
        && val_low
            .chars()
            .rev()
            .nth(1)
            .is_some_and(|c| c.is_ascii_digit());
    let bidirectional = is_tvs && (val_says_bidir || sym_says_bidir);
    let bom_mismatch_warning = is_tvs && sym_says_bidir && val_says_unidir;

    let v_br = if is_zener {
        lookup_prop_si(fp, &["Vbr", "Vz"], SiUnitKind::Volts)
            .or_else(|| parse_si_value(val, SiUnitKind::Volts))
            .map(|v| v.clamp(2.0, 200.0))
    } else {
        None
    };

    DiodeClassInfo {
        is_led,
        is_schottky,
        is_tvs,
        bidirectional,
        bom_mismatch_warning,
        v_br,
        pin_map,
    }
}

/// Returns a concise human-readable electrical model badge for the Inspector UI (O(1) per footprint).
pub fn describe_footprint_electrical_model(project: &PcbProject, fp: &Footprint) -> Option<String> {
    if fp.dnp {
        return None;
    }
    let lpins = fp.logical_pins(&project.pads);
    if lpins.len() < 2 {
        return None;
    }
    let sym = fp.symbol_lib_id.as_deref().unwrap_or("").to_ascii_lowercase();
    let lib = fp.library_id.to_ascii_lowercase();
    let val = fp.value.as_str();
    let val_low = val.to_ascii_lowercase();
    let pfx = ref_prefix(&fp.reference);

    if pfx == "Q" || sym.contains("transistor_fet") || sym.contains("nmos") || sym.contains("pmos") {
        let is_pmos = sym.contains("pmos")
            || val_low.contains("pmos")
            || val_low.contains("p-ch")
            || val_low.contains("ao3401")
            || val_low.contains("aon6411");
        let rds_on = lookup_prop_si(fp, &["Rds_on", "Rdson", "Ron"], SiUnitKind::Ohms)
            .unwrap_or(0.020)
            .clamp(1e-3, 100.0);
        let force_state = fp
            .properties
            .get("Sim.State")
            .or_else(|| fp.properties.get("sim.state"))
            .and_then(|s| match s.trim().to_ascii_uppercase().as_str() {
                "ON" | "CLOSED" | "1" => Some(true),
                "OFF" | "OPEN" | "0" => Some(false),
                _ => None,
            });
        let kind = if is_pmos { "PMOS" } else { "NMOS" };
        let st = match force_state {
            Some(true) => " [forced ON]",
            Some(false) => " [forced OFF]",
            None => " [gate-ctrl + body diode]",
        };
        return Some(format!("{kind} (Rds(on) {}{st})", fmt_si(rds_on, "Ω")));
    }
    if pfx == "F" || sym.contains(":fuse") || sym.contains("polyfuse") {
        let r_ohm = lookup_prop_si(fp, &["R", "DCR", "ESR"], SiUnitKind::Ohms)
            .unwrap_or(0.015)
            .clamp(1e-3, 5.0);
        return Some(format!("Fuse (R {})", fmt_si(r_ohm, "Ω")));
    }
    if pfx == "R"
        || pfx == "TH"
        || sym == "device:r"
        || sym.starts_with("device:r_")
        || sym.contains("thermistor")
    {
        let r_raw = lookup_prop_si(fp, &["R", "Resistance"], SiUnitKind::Ohms)
            .or_else(|| parse_si_value(val, SiUnitKind::Ohms))
            .unwrap_or(10_000.0);
        let r_ohm = if r_raw < 1e-4 { 1e-3 } else { r_raw.clamp(1e-3, 1e9) };
        if lpins.len() == 4
            && (lib.contains("shunt")
                || lib.contains("kelvin")
                || lib.contains("lvk")
                || val_low.contains("shunt")
                || r_ohm <= 1.0)
        {
            return Some(format!("4-Term Kelvin Shunt ({})", fmt_si(r_ohm, "Ω")));
        }
        return Some(format!("Resistor ({})", fmt_si(r_ohm, "Ω")));
    }
    if pfx == "C" || sym == "device:c" || sym.starts_with("device:c_") || sym.contains(":cp") {
        let c_raw = lookup_prop_si(fp, &["C", "Capacitance"], SiUnitKind::Farads)
            .or_else(|| parse_si_value(val, SiUnitKind::Farads))?;
        let c_f = c_raw.clamp(1e-12, 1.0);
        let is_bulk = sym.contains("polarized")
            || sym.contains("cp")
            || lib.contains("elec")
            || lib.contains("tant")
            || c_f > 10e-6;
        let esr_ohm = lookup_prop_si(fp, &["ESR", "R_esr"], SiUnitKind::Ohms)
            .unwrap_or(if is_bulk { 0.080 } else { 0.020 })
            .clamp(1e-3, 20.0);
        return Some(format!("Capacitor ({}, ESR {})", fmt_si(c_f, "F"), fmt_si(esr_ohm, "Ω")));
    }
    if pfx == "L" || pfx == "FB" || sym == "device:l" || sym.starts_with("device:l_") || sym.contains("ferrite") {
        let is_fb = pfx == "FB" || sym.contains("ferrite") || lib.contains("ferrite");
        let l_h = if is_fb {
            lookup_prop_si(fp, &["L", "Inductance"], SiUnitKind::Henries).unwrap_or(1.0e-6)
        } else {
            lookup_prop_si(fp, &["L", "Inductance"], SiUnitKind::Henries)
                .or_else(|| parse_si_value(val, SiUnitKind::Henries))
                .unwrap_or(10.0e-6)
        }
        .clamp(1e-9, 1.0);
        let default_dcr = if is_fb { 0.100 } else if l_h <= 47e-6 { 0.020 } else { 0.050 };
        let dcr_ohm = lookup_prop_si(fp, &["DCR", "R_dcr", "R"], SiUnitKind::Ohms)
            .unwrap_or(default_dcr)
            .clamp(1e-3, 50.0);
        return Some(format!("Inductor ({}, DCR {})", fmt_si(l_h, "H"), fmt_si(dcr_ohm, "Ω")));
    }
    if pfx == "D" || sym.contains(":d_") || sym == "device:d" || sym.contains(":led") || sym.contains("diode") {
        let info = classify_diode_footprint(fp, &sym, val, &val_low);
        if info.is_led && lpins.len() >= 3 {
            return Some(format!("Multi-Channel LED ({} pins)", lpins.len()));
        }
        return Some(if info.bidirectional {
            format!("Bidirectional TVS (Vbr {:.1} V)", info.v_br.unwrap_or(33.0))
        } else if let Some(vb) = info.v_br {
            format!("Zener / TVS (Vbr {vb:.1} V)")
        } else {
            "Diode (Shockley + body model)".to_string()
        });
    }
    None
}

pub fn fmt_si(v: f64, unit: &str) -> String {
    let a = v.abs();
    if a == 0.0 {
        format!("0 {unit}")
    } else if a >= 1e6 {
        format!("{:.3} M{unit}", v * 1e-6)
    } else if a >= 1e3 {
        format!("{:.3} k{unit}", v * 1e-3)
    } else if a >= 1.0 {
        format!("{v:.3} {unit}")
    } else if a >= 1e-3 {
        format!("{:.2} m{unit}", v * 1e3)
    } else if a >= 1e-6 {
        format!("{:.2} µ{unit}", v * 1e6)
    } else if a >= 1e-9 {
        format!("{:.2} n{unit}", v * 1e9)
    } else {
        format!("{:.2} p{unit}", v * 1e12)
    }
}

/// Extracts an `ExtractedCircuit` with physical distributed copper RL branches
/// (traces, arcs, vias, copper pours) and duplicate-pad deduplication per logical pin.
pub fn extract_circuit_from_project(project: &PcbProject) -> ExtractedCircuit {
    let mut warnings = Vec::new();
    let mut ground_nets: HashSet<u32> = HashSet::new();
    for net in &project.nets {
        if net.hint == NetClassHint::Ground {
            ground_nets.insert(net.id);
        }
    }
    // Honor explicit 0V enabled voltage source as ground reference if no Ground net was tagged.
    if ground_nets.is_empty() {
        for vs in &project.boundary_conditions.voltage_sources {
            if vs.enabled && vs.voltage_v.abs() < 1e-4 && vs.net_id != 0 {
                ground_nets.insert(vs.net_id);
            }
        }
    }

    let mut gnd_anchor_pads: HashSet<u32> = HashSet::new();
    for vs in &project.boundary_conditions.voltage_sources {
        if vs.enabled
            && vs.voltage_v.abs() < 1e-4
            && ground_nets.contains(&vs.net_id)
            && let Some(pid) = vs.pad_id
        {
            gnd_anchor_pads.insert(pid);
        }
    }

    let copper_net = build_copper_network(project, &ground_nets, &gnd_anchor_pads);
    let mut node_to_net: Vec<u32> = copper_net.node_to_net;
    let mut net_to_node: HashMap<u32, usize> = copper_net.net_primary_node;
    let pad_to_node: HashMap<u32, usize> = copper_net.pad_to_node;
    let mut copper_branches: Vec<CopperBranch> = copper_net.branches;

    let alloc_net_primary = |net_id: u32,
                             ground_nets: &HashSet<u32>,
                             net_to_node: &mut HashMap<u32, usize>,
                             node_to_net: &mut Vec<u32>|
     -> usize {
        if net_id == 0 || ground_nets.contains(&net_id) {
            return 0;
        }
        if let Some(&n) = net_to_node.get(&net_id) {
            return n;
        }
        let n = node_to_net.len();
        node_to_net.push(net_id);
        net_to_node.insert(net_id, n);
        n
    };

    let mut components = Vec::new();
    let mut tracked_pins: HashMap<u32, (String, Vec<ComponentPin>)> = HashMap::new();
    let (mut n_r, mut n_c, mut n_l, mut n_f, mut n_d, mut n_q) = (0, 0, 0, 0, 0, 0);

    for fp in &project.footprints {
        let lpins = fp.logical_pins(&project.pads);
        if lpins.is_empty() {
            continue;
        }

        let comp_pins: Vec<ComponentPin> = lpins
            .into_iter()
            .map(|lp| {
                let node = if lp.net_id != 0 {
                    let primary = lp
                        .pad_ids
                        .iter()
                        .find_map(|pid| pad_to_node.get(pid).copied())
                        .unwrap_or_else(|| {
                            if ground_nets.contains(&lp.net_id) {
                                0
                            } else if let Some(&n) = net_to_node.get(&lp.net_id) {
                                n
                            } else {
                                let n = node_to_net.len();
                                node_to_net.push(lp.net_id);
                                net_to_node.insert(lp.net_id, n);
                                n
                            }
                        });
                    // Tie duplicate physical pads of the same logical pin together internally (0.5 mΩ).
                    for &pid in &lp.pad_ids {
                        if let Some(&pnode) = pad_to_node.get(&pid)
                            && pnode != primary
                        {
                            copper_branches.push(CopperBranch {
                                net_id: lp.net_id,
                                node_a: primary,
                                node_b: pnode,
                                r_ohm: 5e-4,
                                l_h: 0.0,
                                members: Vec::new(),
                                is_virtual: true,
                            });
                        }
                    }
                    primary
                } else {
                    // Allocate isolated dummy node for unconnected pins so voltage isn't falsely grounded.
                    let n = node_to_net.len();
                    node_to_net.push(0);
                    n
                };
                ComponentPin {
                    pin_number: lp.pin_number,
                    net_id: lp.net_id,
                    net_name: project.net_name(lp.net_id).to_string(),
                    node,
                    pad_ids: lp.pad_ids,
                }
            })
            .collect();

        tracked_pins.insert(fp.id, (fp.reference.clone(), comp_pins.clone()));

        if fp.dnp {
            continue;
        }

        let sym = fp.symbol_lib_id.as_deref().unwrap_or("").to_ascii_lowercase();
        let lib = fp.library_id.to_ascii_lowercase();
        let val = fp.value.as_str();
        let val_low = val.to_ascii_lowercase();
        let pfx = ref_prefix(&fp.reference);

        let is_2pin_connected = comp_pins.len() >= 2
            && comp_pins[0].net_id != 0
            && comp_pins[1].net_id != 0
            && comp_pins[0].node != comp_pins[1].node;

        // Classify MOSFETs first (3+ pins)
        if pfx == "Q" || sym.contains("transistor_fet") || sym.contains("nmos") || sym.contains("pmos") {
            if let Some((g_idx, d_idx, s_idx)) = classify_mosfet_pins(&comp_pins, &lib)
                && comp_pins[g_idx].net_id != 0
                && comp_pins[d_idx].net_id != 0
                && comp_pins[s_idx].net_id != 0
                && comp_pins[d_idx].node != comp_pins[s_idx].node
            {
                let is_pmos = sym.contains("pmos")
                    || val_low.contains("pmos")
                    || val_low.contains("p-ch")
                    || val_low.contains("ao3401")
                    || val_low.contains("aon6411");
                let rds_on = lookup_prop_si(fp, &["Rds_on", "Rdson", "Ron"], SiUnitKind::Ohms)
                    .unwrap_or(0.020)
                    .clamp(1e-3, 100.0);
                let v_th = lookup_prop_si(fp, &["Vth", "Vgs_th"], SiUnitKind::Volts)
                    .unwrap_or(2.2)
                    .clamp(0.4, 8.0);
                let force_state = fp
                    .properties
                    .get("Sim.State")
                    .or_else(|| fp.properties.get("sim.state"))
                    .and_then(|s| match s.trim().to_ascii_uppercase().as_str() {
                        "ON" | "CLOSED" | "1" => Some(true),
                        "OFF" | "OPEN" | "0" => Some(false),
                        _ => None,
                    });
                n_q += 1;
                components.push(ExtractedComponent {
                    footprint_id: fp.id,
                    reference: fp.reference.clone(),
                    value: fp.value.clone(),
                    kind: ExtractedKind::Mosfet {
                        is_pmos,
                        gate_pin_idx: g_idx,
                        drain_pin_idx: d_idx,
                        source_pin_idx: s_idx,
                        rds_on,
                        v_th,
                        force_state,
                    },
                    pins: comp_pins,
                });
            }
            continue;
        }

        if !is_2pin_connected {
            continue;
        }

        // Fuse
        if pfx == "F" || sym.contains(":fuse") || sym.contains("polyfuse") {
            let r_ohm = lookup_prop_si(fp, &["R", "DCR", "ESR"], SiUnitKind::Ohms)
                .unwrap_or(0.015)
                .clamp(1e-3, 5.0);
            n_f += 1;
            components.push(ExtractedComponent {
                footprint_id: fp.id,
                reference: fp.reference.clone(),
                value: fp.value.clone(),
                kind: ExtractedKind::Fuse { r_ohm },
                pins: comp_pins[..2].to_vec(),
            });
            continue;
        }

        // Resistor (including 4-terminal Kelvin current-sense shunts like LVK25: power path 1 <-> 4)
        if pfx == "R"
            || pfx == "TH"
            || sym == "device:r"
            || sym.starts_with("device:r_")
            || sym.contains("thermistor")
        {
            let r_raw = lookup_prop_si(fp, &["R", "Resistance"], SiUnitKind::Ohms)
                .or_else(|| parse_si_value(val, SiUnitKind::Ohms))
                .unwrap_or(10_000.0);
            let r_ohm = if r_raw < 1e-4 { 1e-3 } else { r_raw.clamp(1e-3, 1e9) };
            let is_kelvin_shunt = comp_pins.len() == 4
                && comp_pins[0].net_id != 0
                && comp_pins[3].net_id != 0
                && comp_pins[0].node != comp_pins[3].node
                && (lib.contains("shunt")
                    || lib.contains("kelvin")
                    || lib.contains("lvk")
                    || val_low.contains("shunt")
                    || (r_ohm <= 1.0 && comp_pins[0].net_id != comp_pins[3].net_id));
            if is_kelvin_shunt {
                // Connect Kelvin sense pins 2 <-> 1 and 3 <-> 4 via virtual 1 mΩ taps.
                if comp_pins[1].node != comp_pins[0].node {
                    copper_branches.push(CopperBranch {
                        net_id: comp_pins[0].net_id,
                        node_a: comp_pins[0].node,
                        node_b: comp_pins[1].node,
                        r_ohm: 1e-3,
                        l_h: 0.0,
                        members: Vec::new(),
                        is_virtual: true,
                    });
                }
                if comp_pins[2].node != comp_pins[3].node {
                    copper_branches.push(CopperBranch {
                        net_id: comp_pins[3].net_id,
                        node_a: comp_pins[3].node,
                        node_b: comp_pins[2].node,
                        r_ohm: 1e-3,
                        l_h: 0.0,
                        members: Vec::new(),
                        is_virtual: true,
                    });
                }
                n_r += 1;
                components.push(ExtractedComponent {
                    footprint_id: fp.id,
                    reference: fp.reference.clone(),
                    value: fp.value.clone(),
                    kind: ExtractedKind::Resistor { r_ohm },
                    pins: vec![comp_pins[0].clone(), comp_pins[3].clone()],
                });
                continue;
            }
            n_r += 1;
            components.push(ExtractedComponent {
                footprint_id: fp.id,
                reference: fp.reference.clone(),
                value: fp.value.clone(),
                kind: ExtractedKind::Resistor { r_ohm },
                pins: comp_pins[..2].to_vec(),
            });
            continue;
        }

        // Capacitor
        if pfx == "C" || sym == "device:c" || sym.starts_with("device:c_") || sym.contains(":cp") {
            if let Some(c_raw) = lookup_prop_si(fp, &["C", "Capacitance"], SiUnitKind::Farads)
                .or_else(|| parse_si_value(val, SiUnitKind::Farads))
            {
                let c_f = c_raw.clamp(1e-12, 1.0);
                let is_bulk = sym.contains("polarized")
                    || sym.contains("cp")
                    || lib.contains("elec")
                    || lib.contains("tant")
                    || c_f > 10e-6;
                let esr_ohm = lookup_prop_si(fp, &["ESR", "R_esr"], SiUnitKind::Ohms)
                    .unwrap_or(if is_bulk { 0.080 } else { 0.020 })
                    .clamp(1e-3, 20.0);
                n_c += 1;
                components.push(ExtractedComponent {
                    footprint_id: fp.id,
                    reference: fp.reference.clone(),
                    value: fp.value.clone(),
                    kind: ExtractedKind::Capacitor { c_f, esr_ohm },
                    pins: comp_pins[..2].to_vec(),
                });
            }
            continue;
        }

        // Inductor / Ferrite Bead
        if pfx == "L" || pfx == "FB" || sym == "device:l" || sym.starts_with("device:l_") || sym.contains("ferrite") {
            let is_fb = pfx == "FB" || sym.contains("ferrite") || lib.contains("ferrite");
            let l_h = if is_fb {
                lookup_prop_si(fp, &["L", "Inductance"], SiUnitKind::Henries).unwrap_or(1.0e-6)
            } else {
                lookup_prop_si(fp, &["L", "Inductance"], SiUnitKind::Henries)
                    .or_else(|| parse_si_value(val, SiUnitKind::Henries))
                    .unwrap_or(10.0e-6)
            }
            .clamp(1e-9, 1.0);
            let default_dcr = if is_fb {
                0.100
            } else if l_h <= 47e-6 {
                0.020
            } else {
                0.050
            };
            let dcr_ohm = lookup_prop_si(fp, &["DCR", "R_dcr", "R"], SiUnitKind::Ohms)
                .unwrap_or(default_dcr)
                .clamp(1e-3, 50.0);
            n_l += 1;
            components.push(ExtractedComponent {
                footprint_id: fp.id,
                reference: fp.reference.clone(),
                value: fp.value.clone(),
                kind: ExtractedKind::Inductor { l_h, dcr_ohm },
                pins: comp_pins[..2].to_vec(),
            });
            continue;
        }

        // Diode / Schottky / LED / Zener / TVS
        if pfx == "D" || sym.contains(":d_") || sym == "device:d" || sym.contains(":led") || sym.contains("diode") {
            let info = classify_diode_footprint(fp, &sym, val, &val_low);
            let (is_a, n_ideality, r_series) = if info.is_led {
                (1e-18, 2.0, 2.0)
            } else if info.is_schottky {
                (1e-6, 1.15, 0.08)
            } else {
                (1e-12, 1.4, 0.12)
            };

            if info.bom_mismatch_warning {
                warnings.push(format!(
                    "TVS '{}' uses bidirectional KiCad symbol '{}' (pins A1/A2) with unidirectional part value '{}' — modeling as bidirectional per schematic symbol; verify BOM (e.g. CA suffix vs. unidirectional symbol).",
                    fp.reference,
                    fp.symbol_lib_id.as_deref().unwrap_or("Device:D_TVS"),
                    fp.value
                ));
            }

            // Multi-pin RGB / dual LEDs: preserve all logical pins instead of truncating to 2.
            if info.is_led && comp_pins.len() >= 3 {
                let mut common_pin_idx = 0usize;
                let mut common_is_cathode = !sym.contains("argb");
                let mut found_common = false;
                for (pi, cp) in comp_pins.iter().enumerate() {
                    if let Some(pname) = info.pin_map.get(&cp.pin_number) {
                        let up = pname.to_ascii_uppercase();
                        if matches!(up.as_str(), "K" | "C" | "CATHODE") {
                            common_pin_idx = pi;
                            common_is_cathode = true;
                            found_common = true;
                            break;
                        } else if matches!(up.as_str(), "A" | "ANODE") {
                            common_pin_idx = pi;
                            common_is_cathode = false;
                            found_common = true;
                            break;
                        }
                    }
                }
                if !found_common {
                    common_pin_idx = 0;
                    common_is_cathode = sym.contains("krgb") || sym.contains("k_") || !sym.contains("argb");
                }
                n_d += 1;
                components.push(ExtractedComponent {
                    footprint_id: fp.id,
                    reference: fp.reference.clone(),
                    value: fp.value.clone(),
                    kind: ExtractedKind::MultiDiode {
                        is_a,
                        n_ideality,
                        r_series,
                        common_pin_idx,
                        common_is_cathode,
                    },
                    pins: comp_pins,
                });
                continue;
            }

            // Resolve 2-pin anode/cathode via schematic `Sim.PinMap` first, then pin numbers,
            // then KiCad standard (pin 1 = Cathode K, pin 2 = Anode A).
            let pin_is_role = |p: &ComponentPin, roles: &[&str]| -> bool {
                info.pin_map
                    .get(&p.pin_number)
                    .is_some_and(|nm| roles.iter().any(|r| nm.eq_ignore_ascii_case(r)))
                    || roles.iter().any(|r| p.pin_number.eq_ignore_ascii_case(r))
            };
            let (anode, cathode) = match (
                comp_pins.iter().position(|p| pin_is_role(p, &["A", "ANODE"])),
                comp_pins.iter().position(|p| pin_is_role(p, &["K", "C", "CATHODE"])),
            ) {
                (Some(a), Some(k)) if a != k => (comp_pins[a].clone(), comp_pins[k].clone()),
                _ => {
                    let p1_is_k = comp_pins[0].pin_number == "1";
                    if p1_is_k {
                        (comp_pins[1].clone(), comp_pins[0].clone())
                    } else {
                        (comp_pins[0].clone(), comp_pins[1].clone())
                    }
                }
            };
            n_d += 1;
            components.push(ExtractedComponent {
                footprint_id: fp.id,
                reference: fp.reference.clone(),
                value: fp.value.clone(),
                kind: ExtractedKind::Diode {
                    is_a,
                    n_ideality,
                    r_series,
                    v_br: info.v_br,
                    bidirectional: info.bidirectional,
                },
                pins: vec![anode, cathode],
            });
            let _ = info.is_tvs;
        }
    }

    // Extract enabled voltage sources anchored to their exact physical pad copper sub-node.
    let mut v_sources = Vec::new();
    for vs in &project.boundary_conditions.voltage_sources {
        if !vs.enabled || vs.net_id == 0 {
            continue;
        }
        // Skip explicit 0 V ground anchor references (already assigned node 0 in copper_graph).
        if vs.voltage_v.abs() < 1e-4 && ground_nets.contains(&vs.net_id) {
            continue;
        }
        let node = vs
            .pad_id
            .and_then(|pid| pad_to_node.get(&pid).copied())
            .unwrap_or_else(|| {
                alloc_net_primary(vs.net_id, &ground_nets, &mut net_to_node, &mut node_to_net)
            });
        if node == 0 {
            continue;
        }
        v_sources.push(ExtractedVSource {
            name: vs.name.clone(),
            footprint_id: vs.footprint_id,
            pad_id: vs.pad_id,
            net_id: vs.net_id,
            node,
            voltage_v: vs.voltage_v as f64,
            series_r_ohm: (vs.series_resistance_ohm.max(0.0) as f64).max(1e-3),
            waveform: vs.waveform,
        });
    }

    // Extract enabled current sources/loads anchored to their exact physical pad copper sub-nodes.
    let mut c_loads = Vec::new();
    for ld in &project.boundary_conditions.current_loads {
        if !ld.enabled || ld.net_id == 0 || ld.current_a.abs() < 1e-9 {
            continue;
        }
        let node_pos = ld
            .pad_id
            .and_then(|pid| pad_to_node.get(&pid).copied())
            .unwrap_or_else(|| {
                alloc_net_primary(ld.net_id, &ground_nets, &mut net_to_node, &mut node_to_net)
            });
        let node_ret = ld
            .return_pad_id
            .and_then(|pid| {
                pad_to_node.get(&pid).copied().or_else(|| {
                    project
                        .pads
                        .iter()
                        .find(|p| p.id == pid)
                        .map(|p| {
                            alloc_net_primary(p.net_id, &ground_nets, &mut net_to_node, &mut node_to_net)
                        })
                })
            })
            .unwrap_or(0);
        if node_pos == node_ret {
            continue;
        }
        c_loads.push(ExtractedCurrentLoad {
            name: ld.name.clone(),
            footprint_id: ld.footprint_id,
            pad_id: ld.pad_id,
            net_id: ld.net_id,
            node_pos,
            node_ret,
            is_source: ld.is_source,
            current_a: ld.current_a as f64,
            waveform: ld.waveform,
        });
    }

    // Detect duplicate conflicting voltage sources on the same node.
    let mut seen_vnode: HashMap<usize, f64> = HashMap::new();
    for vs in &v_sources {
        if let Some(&prev_v) = seen_vnode.get(&vs.node)
            && (prev_v - vs.voltage_v).abs() > 1e-3
        {
            warnings.push(format!(
                "Multiple voltage sources on node {} ({prev_v:.2} V vs {:.2} V) — modeled via series resistance",
                vs.node, vs.voltage_v
            ));
        } else {
            seen_vnode.insert(vs.node, vs.voltage_v);
        }
    }

    let num_nodes = node_to_net.len().saturating_sub(1);
    let cu_phys = copper_branches.iter().filter(|b| !b.is_virtual).count();
    let summary = format!(
        "{n_r}R, {n_c}C, {n_l}L, {n_f}F, {n_d}D, {n_q}Q | {cu_phys} Cu | {}V, {}I | {num_nodes} nodes",
        v_sources.len(),
        c_loads.len()
    );

    ExtractedCircuit {
        num_nodes,
        net_to_node,
        node_to_net,
        pad_to_node,
        copper_branches,
        components,
        v_sources,
        c_loads,
        tracked_pins,
        summary,
        warnings,
    }
}

fn classify_mosfet_pins(pins: &[ComponentPin], lib_low: &str) -> Option<(usize, usize, usize)> {
    if pins.len() < 3 {
        return None;
    }
    let find = |num: &str| pins.iter().position(|p| p.pin_number.eq_ignore_ascii_case(num));

    // Named pins (G/D/S)
    if let (Some(g), Some(d), Some(s)) = (find("G"), find("D"), find("S")) {
        return Some((g, d, s));
    }

    // PowerPAK / PDFN5x6 / TDSON-8 / SO-8 power MOSFET: 1-3 = S, 4 = G, 5-8 = D
    if (lib_low.contains("so-8")
        || lib_low.contains("tdson")
        || lib_low.contains("powerpak")
        || lib_low.contains("dfn")
        || lib_low.contains("pqfn"))
        && let (Some(g), Some(d), Some(s)) = (find("4"), find("5"), find("1"))
    {
        return Some((g, d, s));
    }

    // SOT-23 MOSFET: 1 = G, 2 = S, 3 = D
    if lib_low.contains("sot-23")
        && let (Some(g), Some(s), Some(d)) = (find("1"), find("2"), find("3"))
    {
        return Some((g, d, s));
    }

    // TO-252 / TO-263 / TO-220 MOSFET: 1 = G, 2 = D, 3 = S
    if let (Some(g), Some(d), Some(s)) = (find("1"), find("2"), find("3")) {
        return Some((g, d, s));
    }

    Some((0, 1, 2))
}
