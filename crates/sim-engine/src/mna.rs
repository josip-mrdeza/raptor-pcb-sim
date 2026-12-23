//! Pure-Rust double-precision (`f64`) adaptive Transient Modified Nodal Analysis (MNA) solver
//! supporting R, C (+ESR), L (+DCR), fuses, Shockley diodes/TVS/Zeners, gate-controlled MOSFETs
//! with body diodes, and time-varying voltage/current excitations.

use crate::SimError;
use crate::mna_extract::{
    ExtractedCircuit, ExtractedComponent, ExtractedKind, extract_circuit_from_project,
};
use crate::sparse_lu::{SparseMatrix, solve_sparse_mna};
use pcb_core::{
    CancellationToken, CircuitTimeSeries, ElementId, ElementWaveform, LoadWaveform, PcbProject,
    PinWaveform,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

const GMIN: f64 = 1e-9;
const VT_300K: f64 = 0.025_852;
const MAX_NR_ITERS: usize = 30;
const NR_VOLT_TOL: f64 = 1e-6;
const NR_CURR_TOL: f64 = 1e-7;
const MAX_RECORDED_POINTS: usize = 800;

#[derive(Debug, Clone)]
pub struct MnaConfig {
    /// When `false` (default), starts from zero-state inrush so RC/RL/LC startup curves appear immediately.
    pub start_from_dc_op: bool,
    /// Smooth startup rise time [s] for voltage sources when `start_from_dc_op == false`.
    pub source_rise_s: f64,
    /// Optional explicit electrical transient window [s] (`None` = auto-detect from circuit τ).
    pub transient_window_s: Option<f64>,
    /// Full simulation horizon [s] (matches thermal duration for coupled runs).
    pub total_duration_s: f64,
    pub max_steps: usize,
    pub lte_rel_tol: f64,
    pub lte_abs_tol: f64,
}

impl Default for MnaConfig {
    fn default() -> Self {
        Self {
            start_from_dc_op: false,
            source_rise_s: 500e-6,
            transient_window_s: None,
            total_duration_s: 0.05,
            max_steps: 1200,
            lte_rel_tol: 2e-3,
            lte_abs_tol: 1e-4,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MnaResult {
    pub circuit_ts: CircuitTimeSeries,
    /// Settled per-pad currents [A] (split evenly across duplicate physical pads sharing a pin).
    pub pad_currents_a: HashMap<u32, f32>,
    /// Settled per-pad voltages [V] at each physical copper sub-node.
    pub pad_voltages_v: HashMap<u32, f32>,
    /// Settled per-element current [A] for traces, arcs, and vias from MNA copper branches.
    pub branch_settled_current_a: HashMap<ElementId, f32>,
    /// Peak transient magnitude current |I| [A] for traces, arcs, and vias across the run.
    pub branch_peak_current_a: HashMap<ElementId, f32>,
    /// Settled per-element midpoint voltage [V] for traces, arcs, and vias.
    pub branch_settled_voltage_v: HashMap<ElementId, f32>,
    /// RMS Joule power loss [W] for traces, arcs, and vias across the electrical transient.
    pub branch_rms_power_w: HashMap<ElementId, f32>,
    /// RMS electrical power dissipation per component footprint [W].
    pub component_power_w: HashMap<u32, f32>,
    /// Final/settled voltage per net [V].
    pub net_voltages_v: HashMap<u32, f32>,
    pub steps_executed: usize,
    pub converged: bool,
    pub warnings: Vec<String>,
}

/// Companion-model integration method for a single step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    Dc,
    BackwardEuler,
    Trapezoidal,
}

/// Per-component reactive state carried across timesteps.
#[derive(Debug, Clone)]
struct CompState {
    v_cap: f64,
    i_cap: f64,
    i_ind: f64,
    v_ind: f64,
    /// Internal junction voltage from previous NR iteration (warm-start for `solve_diode_with_rs`).
    vd_nr: f64,
    vd_rev_nr: f64,
    vd_multi: Vec<f64>,
}

/// Per-`CopperBranch` RL reactive state carried across timesteps (Norton companion, zero extra rows).
#[derive(Debug, Clone, Copy, Default)]
struct CopperBranchState {
    i_br: f64,
    v_l: f64,
}

impl Default for CompState {
    fn default() -> Self {
        Self {
            v_cap: 0.0,
            i_cap: 0.0,
            i_ind: 0.0,
            v_ind: 0.0,
            vd_nr: 0.0,
            vd_rev_nr: 0.0,
            vd_multi: Vec::new(),
        }
    }
}

/// Evaluates Shockley diode `(current_a, conductance_s)` at internal junction voltage `v_j`.
#[inline]
fn diode_eval(v_j: f64, is_a: f64, n_ideality: f64) -> (f64, f64) {
    let v_te = (n_ideality * VT_300K).max(0.01);
    let max_exp = 35.0; // exp(35) ~ 1.58e15 — well within f64 range without overflow
    let arg = (v_j / v_te).clamp(-60.0, max_exp);
    if v_j / v_te > max_exp {
        let e = max_exp.exp();
        let g = (is_a * e / v_te).max(GMIN);
        let i = is_a * (e - 1.0) + g * (v_j - max_exp * v_te);
        (i, g)
    } else {
        let e = arg.exp();
        let i = is_a * (e - 1.0);
        let g = (is_a * e / v_te).max(GMIN);
        (i, g)
    }
}

/// Solves `v_j + r_series * i_d(v_j) = v_term` for internal junction voltage `v_j` using
/// strictly monotonic safeguarded Newton-bisection.
/// Returns `(v_j, i_term, g_eff)` where `i_term = i_d(v_j)` and `g_eff = g_d / (1 + r_series * g_d)`.
fn solve_diode_with_rs(
    v_term: f64,
    v_j_init: f64,
    is_a: f64,
    n_ideality: f64,
    r_series: f64,
) -> (f64, f64, f64) {
    let rs = r_series.max(1e-6);
    let v_te = (n_ideality * VT_300K).max(0.01);

    if v_term <= 0.0 {
        let mut v_j = v_term;
        for _ in 0..2 {
            let (i_d, g_d) = diode_eval(v_j, is_a, n_ideality);
            let f = v_j + rs * i_d - v_term;
            let df = 1.0 + rs * g_d;
            v_j -= f / df;
        }
        let (i_d, g_d) = diode_eval(v_j, is_a, n_ideality);
        let g_eff = g_d / (1.0 + rs * g_d);
        return (v_j, i_d, g_eff);
    }

    let mut lo = 0.0f64;
    let mut hi = v_term;
    let v_hi_exp = v_te * (1.0 + v_term / (rs * is_a.max(1e-30))).ln();
    if v_hi_exp > 0.0 && v_hi_exp < hi {
        let f_exp = v_hi_exp + rs * diode_eval(v_hi_exp, is_a, n_ideality).0 - v_term;
        if f_exp >= 0.0 {
            hi = v_hi_exp;
        }
    }

    let mut v_j = if v_j_init > lo && v_j_init < hi {
        v_j_init
    } else {
        0.5 * (lo + hi)
    };

    for _ in 0..32 {
        let (i_d, g_d) = diode_eval(v_j, is_a, n_ideality);
        let f = v_j + rs * i_d - v_term;
        if f.abs() <= 1e-12 * (1.0 + v_term.abs()) || (hi - lo) <= 1e-13 {
            break;
        }
        if f > 0.0 {
            hi = v_j;
        } else {
            lo = v_j;
        }
        let df = 1.0 + rs * g_d;
        let cand = v_j - f / df;
        v_j = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }

    let (i_d, g_d) = diode_eval(v_j, is_a, n_ideality);
    let g_eff = g_d / (1.0 + rs * g_d);
    (v_j, i_d, g_eff)
}

/// Evaluates smooth MOSFET gate-controlled channel conductance `G_ds`.
#[inline]
fn mosfet_channel_g(v_gs: f64, is_pmos: bool, rds_on: f64, v_th: f64, force_state: Option<bool>) -> f64 {
    let g_on = 1.0 / rds_on.max(1e-3);
    let g_off = 1e-7; // 10 MΩ off leakage
    match force_state {
        Some(true) => g_on,
        Some(false) => g_off,
        None => {
            let v_eff = if is_pmos { -v_gs } else { v_gs };
            // Smooth transition centered at v_th with 0.35 V slope width
            let s = 0.5 * (1.0 + ((v_eff - v_th) / 0.35).clamp(-20.0, 20.0).tanh());
            g_off + (g_on - g_off) * s
        }
    }
}

#[inline]
fn eval_source_voltage(vs: &crate::mna_extract::ExtractedVSource, t_s: f64, rise_s: f64, dc_op: bool) -> f64 {
    if dc_op {
        return vs.voltage_v * vs.waveform.factor_at(0.0) as f64;
    }
    let wf = vs.waveform.factor_at(t_s as f32) as f64;
    let ramp = if matches!(vs.waveform, LoadWaveform::Constant) && rise_s > 1e-12 {
        (t_s / rise_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    vs.voltage_v * wf * ramp
}

fn estimate_transient_window(circuit: &ExtractedCircuit, config: &MnaConfig) -> (f64, f64) {
    let mut taus = Vec::new();
    let mut r_typ = 10.0f64;
    let mut rs: Vec<f64> = circuit
        .components
        .iter()
        .filter_map(|c| match c.kind {
            ExtractedKind::Resistor { r_ohm } => Some(r_ohm),
            _ => None,
        })
        .collect();
    if !rs.is_empty() {
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        r_typ = rs[rs.len() / 2].clamp(0.5, 1e4);
    }

    let mut ls = Vec::new();
    let mut cs = Vec::new();
    for c in &circuit.components {
        match c.kind {
            ExtractedKind::Capacitor { c_f, esr_ohm } => {
                cs.push(c_f);
                taus.push((esr_ohm.max(0.05) * c_f).max(1e-7));
                taus.push((r_typ * c_f).min(0.25));
            }
            ExtractedKind::Inductor { l_h, dcr_ohm } => {
                ls.push(l_h);
                taus.push((l_h / dcr_ohm.max(0.05)).min(0.25));
            }
            _ => {}
        }
    }
    for &l in &ls {
        for &c in &cs {
            let period = std::f64::consts::TAU * (l * c).sqrt();
            if period.is_finite() && period > 1e-8 {
                taus.push(period);
            }
        }
    }

    let t_elec = if let Some(explicit) = config.transient_window_s.filter(|&w| w > 1e-7) {
        explicit
    } else if taus.is_empty() {
        (config.source_rise_s * 6.0).clamp(1e-3, 0.05)
    } else {
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let tau_dom = taus[(taus.len() * 3) / 4].clamp(1e-5, 0.05);
        let min_for_ramp = if config.start_from_dc_op {
            0.0
        } else {
            config.source_rise_s * 6.0
        };
        (5.0 * tau_dom).max(min_for_ramp).clamp(2e-3, 0.20)
    };

    let t_elec = t_elec.min(config.total_duration_s.max(1e-6));
    let dt0 = (t_elec / 400.0)
        .min((config.source_rise_s * 0.25).max(1e-7))
        .max(1e-7);
    (t_elec, dt0)
}

/// Runs the pure-Rust double-precision adaptive transient MNA RLC solver on `project`.
pub fn solve_transient_mna(
    project: &PcbProject,
    config: &MnaConfig,
    cancel: &CancellationToken,
) -> Result<MnaResult, SimError> {
    cancel.check()?;
    let circuit = extract_circuit_from_project(project);
    let num_nodes = circuit.num_nodes;
    let total_dur = config.total_duration_s.max(1e-6);

    if num_nodes == 0 || (circuit.v_sources.is_empty() && circuit.c_loads.is_empty()) {
        return Ok(MnaResult {
            circuit_ts: CircuitTimeSeries {
                circuit_summary: circuit.summary,
                ..Default::default()
            },
            warnings: circuit.warnings,
            converged: true,
            ..Default::default()
        });
    }

    // Assign explicit MNA branch current variables for inductors only (voltage sources are stamped
    // via their Norton equivalent `G = 1/R_series` so parallel sources never create singular loops!).
    let mut ind_branch_idx: Vec<Option<usize>> = Vec::with_capacity(circuit.components.len());
    let mut num_branches = 0usize;
    for comp in &circuit.components {
        if matches!(comp.kind, ExtractedKind::Inductor { .. }) {
            ind_branch_idx.push(Some(num_nodes + num_branches));
            num_branches += 1;
        } else {
            ind_branch_idx.push(None);
        }
    }
    let dim = num_nodes + num_branches;

    let mut x = vec![0.0f64; dim];
    let mut states: Vec<CompState> = vec![CompState::default(); circuit.components.len()];
    let mut br_states: Vec<CopperBranchState> =
        vec![CopperBranchState::default(); circuit.copper_branches.len()];

    let (t_elec, dt0) = estimate_transient_window(&circuit, config);
    let rise_s = if config.start_from_dc_op {
        0.0
    } else {
        config.source_rise_s.max(0.0)
    };

    // Helper: run one Newton-Raphson nonlinear solve for `(method, t_s, dt)` using sparse LU.
    let solve_step_nr = |method: Method,
                         t_s: f64,
                         dt: f64,
                         x_init: &[f64],
                         prev_states: &[CompState],
                         prev_br: &[CopperBranchState]|
     -> Option<(Vec<f64>, Vec<CompState>, Vec<CopperBranchState>)> {
        let mut x_cur = x_init.to_vec();
        let mut cur_states = prev_states.to_vec();
        let mut mat = SparseMatrix::new(dim);
        let mut rhs = vec![0.0f64; dim];

        let stamp_g = |mat: &mut SparseMatrix, na: usize, nb: usize, g: f64| {
            if na > 0 {
                mat.add(na - 1, na - 1, g);
            }
            if nb > 0 {
                mat.add(nb - 1, nb - 1, g);
            }
            if na > 0 && nb > 0 {
                mat.add(na - 1, nb - 1, -g);
                mat.add(nb - 1, na - 1, -g);
            }
        };
        let stamp_i = |rhs: &mut [f64], na: usize, nb: usize, i_from_a_to_b: f64| {
            // Current leaving `na` and entering `nb`
            if na > 0 {
                rhs[na - 1] -= i_from_a_to_b;
            }
            if nb > 0 {
                rhs[nb - 1] += i_from_a_to_b;
            }
        };
        let node_v = |xv: &[f64], n: usize| -> f64 {
            if n == 0 { 0.0 } else { xv[n - 1] }
        };

        for iter in 0..MAX_NR_ITERS {
            mat.clear();
            rhs.fill(0.0);

            // GMIN floor to keep matrix nonsingular for disconnected copper islands.
            for n in 0..num_nodes {
                mat.add(n, n, GMIN);
            }

            // Stamp voltage sources via series resistance Norton equivalent.
            for vs in &circuit.v_sources {
                let v_src = eval_source_voltage(vs, t_s, rise_s, method == Method::Dc);
                let g_s = 1.0 / vs.series_r_ohm.max(1e-3);
                stamp_g(&mut mat, vs.node, 0, g_s);
                stamp_i(&mut rhs, 0, vs.node, g_s * v_src);
            }

            // Stamp current sources/sinks (with smooth near-zero compliance clamping for sinks).
            for ld in &circuit.c_loads {
                let wf = if method == Method::Dc {
                    ld.waveform.factor_at(0.0) as f64
                } else {
                    ld.waveform.factor_at(t_s as f32) as f64
                };
                let i_nom = ld.current_a * wf;
                if ld.is_source {
                    stamp_i(&mut rhs, ld.node_ret, ld.node_pos, i_nom);
                } else {
                    let vp = node_v(&x_cur, ld.node_pos);
                    let vr = node_v(&x_cur, ld.node_ret);
                    let dv = vp - vr;
                    if dv > 0.0 {
                        let v_knee = 0.05;
                        let u = (dv / v_knee).min(10.0);
                        let th = u.tanh();
                        let i_val = i_nom * th;
                        let g_sink = (i_nom / v_knee) * (1.0 - th * th);
                        let i_eq = i_val - g_sink * dv;
                        if g_sink > 0.0 {
                            stamp_g(&mut mat, ld.node_pos, ld.node_ret, g_sink);
                        }
                        stamp_i(&mut rhs, ld.node_pos, ld.node_ret, i_eq);
                    }
                }
            }

            // Stamp distributed PCB copper RL branches via exact Norton companion (zero extra rows).
            for (bi, br) in circuit.copper_branches.iter().enumerate() {
                let st_p = prev_br[bi];
                let (g_eq, i_hist) = if br.l_h <= 1e-14 || method == Method::Dc {
                    (1.0 / br.r_ohm.max(1e-4), 0.0)
                } else if method == Method::BackwardEuler {
                    let g_l = br.l_h / dt;
                    let geq = 1.0 / (br.r_ohm + g_l).max(1e-4);
                    (geq, geq * g_l * st_p.i_br)
                } else {
                    let g_l = 2.0 * br.l_h / dt;
                    let geq = 1.0 / (br.r_ohm + g_l).max(1e-4);
                    (geq, geq * (g_l * st_p.i_br + st_p.v_l))
                };
                stamp_g(&mut mat, br.node_a, br.node_b, g_eq);
                if i_hist != 0.0 {
                    stamp_i(&mut rhs, br.node_a, br.node_b, i_hist);
                }
            }

            // Stamp components.
            for (ci, comp) in circuit.components.iter().enumerate() {
                let st_prev = &prev_states[ci];
                match comp.kind {
                    ExtractedKind::Resistor { r_ohm } | ExtractedKind::Fuse { r_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        stamp_g(&mut mat, na, nb, 1.0 / r_ohm.max(1e-4));
                    }
                    ExtractedKind::Capacitor { c_f, esr_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        match method {
                            Method::Dc => {
                                // Open circuit + tiny leakage
                                stamp_g(&mut mat, na, nb, 1e-8);
                            }
                            Method::BackwardEuler => {
                                let g_eq = 1.0 / (esr_ohm + dt / c_f);
                                let i_hist = g_eq * st_prev.v_cap;
                                stamp_g(&mut mat, na, nb, g_eq);
                                stamp_i(&mut rhs, nb, na, i_hist);
                            }
                            Method::Trapezoidal => {
                                let half_dt_c = 0.5 * dt / c_f;
                                let g_eq = 1.0 / (esr_ohm + half_dt_c);
                                let v_hist = st_prev.v_cap + half_dt_c * st_prev.i_cap;
                                let i_hist = g_eq * v_hist;
                                stamp_g(&mut mat, na, nb, g_eq);
                                stamp_i(&mut rhs, nb, na, i_hist);
                            }
                        }
                    }
                    ExtractedKind::Inductor { l_h, dcr_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        let br = ind_branch_idx[ci]?;
                        if na > 0 {
                            mat.add(na - 1, br, 1.0);
                            mat.add(br, na - 1, 1.0);
                        }
                        if nb > 0 {
                            mat.add(nb - 1, br, -1.0);
                            mat.add(br, nb - 1, -1.0);
                        }
                        match method {
                            Method::Dc => {
                                mat.add(br, br, -dcr_ohm.max(1e-4));
                                rhs[br] = 0.0;
                            }
                            Method::BackwardEuler => {
                                let g_l = l_h / dt;
                                mat.add(br, br, -(dcr_ohm + g_l));
                                rhs[br] = -g_l * st_prev.i_ind;
                            }
                            Method::Trapezoidal => {
                                let g_l = 2.0 * l_h / dt;
                                mat.add(br, br, -(dcr_ohm + g_l));
                                rhs[br] = -g_l * st_prev.i_ind - st_prev.v_ind;
                            }
                        }
                    }
                    ExtractedKind::Diode {
                        is_a,
                        n_ideality,
                        r_series,
                        v_br,
                        bidirectional,
                    } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        let v_ab = node_v(&x_cur, na) - node_v(&x_cur, nb);

                        let mut stamp_junction = |v_dir: f64, v_offset: f64, vd_old: f64, sign: f64| -> f64 {
                            let v_term = v_dir - v_offset;
                            let (vj, i_term, g_eff) =
                                solve_diode_with_rs(v_term, vd_old, is_a, n_ideality, r_series);
                            let i_eq = i_term - g_eff * v_dir;
                            stamp_g(&mut mat, na, nb, g_eff);
                            if sign > 0.0 {
                                stamp_i(&mut rhs, na, nb, i_eq);
                            } else {
                                stamp_i(&mut rhs, nb, na, i_eq);
                            }
                            vj
                        };

                        if bidirectional {
                            let vb = v_br.unwrap_or(33.0);
                            cur_states[ci].vd_nr =
                                stamp_junction(v_ab, vb, cur_states[ci].vd_nr, 1.0);
                            cur_states[ci].vd_rev_nr =
                                stamp_junction(-v_ab, vb, cur_states[ci].vd_rev_nr, -1.0);
                        } else {
                            cur_states[ci].vd_nr =
                                stamp_junction(v_ab, 0.0, cur_states[ci].vd_nr, 1.0);
                            if let Some(vb) = v_br {
                                cur_states[ci].vd_rev_nr =
                                    stamp_junction(-v_ab, vb, cur_states[ci].vd_rev_nr, -1.0);
                            }
                        }
                    }
                    ExtractedKind::MultiDiode {
                        is_a,
                        n_ideality,
                        r_series,
                        common_pin_idx,
                        common_is_cathode,
                    } => {
                        if cur_states[ci].vd_multi.len() != comp.pins.len() {
                            cur_states[ci].vd_multi.resize(comp.pins.len(), 0.0);
                        }
                        for pi in 0..comp.pins.len() {
                            if pi == common_pin_idx {
                                continue;
                            }
                            let (na, nb) = if common_is_cathode {
                                (comp.pins[pi].node, comp.pins[common_pin_idx].node)
                            } else {
                                (comp.pins[common_pin_idx].node, comp.pins[pi].node)
                            };
                            let v_ab = node_v(&x_cur, na) - node_v(&x_cur, nb);
                            let (vj, i_term, g_eff) = solve_diode_with_rs(
                                v_ab,
                                cur_states[ci].vd_multi[pi],
                                is_a,
                                n_ideality,
                                r_series,
                            );
                            let i_eq = i_term - g_eff * v_ab;
                            stamp_g(&mut mat, na, nb, g_eff);
                            stamp_i(&mut rhs, na, nb, i_eq);
                            cur_states[ci].vd_multi[pi] = vj;
                        }
                    }
                    ExtractedKind::Mosfet {
                        is_pmos,
                        gate_pin_idx,
                        drain_pin_idx,
                        source_pin_idx,
                        rds_on,
                        v_th,
                        force_state,
                    } => {
                        let ng = comp.pins[gate_pin_idx].node;
                        let nd = comp.pins[drain_pin_idx].node;
                        let ns = comp.pins[source_pin_idx].node;
                        // Very high gate input resistance
                        stamp_g(&mut mat, ng, ns, 1e-8);
                        let v_gs = node_v(&x_cur, ng) - node_v(&x_cur, ns);
                        let v_ds = node_v(&x_cur, nd) - node_v(&x_cur, ns);
                        let g_ch = mosfet_channel_g(v_gs, is_pmos, rds_on, v_th, force_state);
                        stamp_g(&mut mat, nd, ns, g_ch);
                        if force_state.is_none() {
                            let g_on = 1.0 / rds_on.max(1e-3);
                            let g_off = 1e-7;
                            let v_eff = if is_pmos { -v_gs } else { v_gs };
                            let u = ((v_eff - v_th) / 0.35).clamp(-20.0, 20.0);
                            let th = u.tanh();
                            let ds_dvgs =
                                (if is_pmos { -1.0 } else { 1.0 }) * 0.5 * (1.0 - th * th) / 0.35;
                            let gm = (g_on - g_off) * ds_dvgs * v_ds;
                            if gm.abs() > 1e-12 {
                                if nd > 0 && ng > 0 {
                                    mat.add(nd - 1, ng - 1, gm);
                                }
                                if nd > 0 && ns > 0 {
                                    mat.add(nd - 1, ns - 1, -gm);
                                }
                                if ns > 0 && ng > 0 {
                                    mat.add(ns - 1, ng - 1, -gm);
                                }
                                if ns > 0 {
                                    mat.add(ns - 1, ns - 1, gm);
                                }
                                stamp_i(&mut rhs, nd, ns, -gm * v_gs);
                            }
                        }

                        // Body diode (S -> D for NMOS, D -> S for PMOS)
                        let (ba, bc) = if is_pmos { (nd, ns) } else { (ns, nd) };
                        let v_bd = node_v(&x_cur, ba) - node_v(&x_cur, bc);
                        let (vj, i_term, g_eff) =
                            solve_diode_with_rs(v_bd, cur_states[ci].vd_nr, 1e-10, 1.3, 0.05);
                        let i_eq = i_term - g_eff * v_bd;
                        stamp_g(&mut mat, ba, bc, g_eff);
                        stamp_i(&mut rhs, ba, bc, i_eq);
                        cur_states[ci].vd_nr = vj;
                    }
                }
            }

            let x_new = solve_sparse_mna(dim, &mat, &rhs)?;
            let max_dv = x_new
                .iter()
                .zip(x_cur.iter())
                .take(num_nodes)
                .map(|(n, o)| (n - o).abs())
                .fold(0.0f64, f64::max);
            let max_di = x_new
                .iter()
                .zip(x_cur.iter())
                .skip(num_nodes)
                .map(|(n, o)| (n - o).abs())
                .fold(0.0f64, f64::max);
            if iter >= 10 && max_dv > 0.05 {
                for (o, n) in x_cur.iter_mut().zip(x_new.iter()) {
                    *o += 0.5 * (*n - *o);
                }
            } else {
                x_cur = x_new;
            }

            if max_dv < NR_VOLT_TOL && max_di < NR_CURR_TOL && iter >= 1 {
                // Commit reactive element states.
                for (ci, comp) in circuit.components.iter().enumerate() {
                    let st_prev = &prev_states[ci];
                    match comp.kind {
                        ExtractedKind::Capacitor { c_f, esr_ohm } => {
                            let v_ab =
                                node_v(&x_cur, comp.pins[0].node) - node_v(&x_cur, comp.pins[1].node);
                            match method {
                                Method::Dc => {
                                    cur_states[ci].v_cap = v_ab;
                                    cur_states[ci].i_cap = 0.0;
                                }
                                Method::BackwardEuler => {
                                    let g_eq = 1.0 / (esr_ohm + dt / c_f);
                                    let i_c = g_eq * (v_ab - st_prev.v_cap);
                                    cur_states[ci].i_cap = i_c;
                                    cur_states[ci].v_cap = st_prev.v_cap + (dt / c_f) * i_c;
                                }
                                Method::Trapezoidal => {
                                    let half_dt_c = 0.5 * dt / c_f;
                                    let g_eq = 1.0 / (esr_ohm + half_dt_c);
                                    let v_hist = st_prev.v_cap + half_dt_c * st_prev.i_cap;
                                    let i_c = g_eq * (v_ab - v_hist);
                                    cur_states[ci].i_cap = i_c;
                                    cur_states[ci].v_cap =
                                        st_prev.v_cap + half_dt_c * (st_prev.i_cap + i_c);
                                }
                            }
                        }
                        ExtractedKind::Inductor { l_h, .. } => {
                            let br = ind_branch_idx[ci]?;
                            let i_l = x_cur[br];
                            cur_states[ci].i_ind = i_l;
                            cur_states[ci].v_ind = match method {
                                Method::Dc => 0.0,
                                Method::BackwardEuler => (l_h / dt) * (i_l - st_prev.i_ind),
                                Method::Trapezoidal => {
                                    (2.0 * l_h / dt) * (i_l - st_prev.i_ind) - st_prev.v_ind
                                }
                            };
                        }
                        _ => {}
                    }
                }
                // Commit copper branch RL states.
                let mut cur_br = vec![CopperBranchState::default(); circuit.copper_branches.len()];
                for (bi, br) in circuit.copper_branches.iter().enumerate() {
                    let v_ab = node_v(&x_cur, br.node_a) - node_v(&x_cur, br.node_b);
                    let st_p = prev_br[bi];
                    let i_new = if br.l_h <= 1e-14 || method == Method::Dc {
                        v_ab / br.r_ohm.max(1e-4)
                    } else if method == Method::BackwardEuler {
                        let g_l = br.l_h / dt;
                        let geq = 1.0 / (br.r_ohm + g_l).max(1e-4);
                        geq * (v_ab + g_l * st_p.i_br)
                    } else {
                        let g_l = 2.0 * br.l_h / dt;
                        let geq = 1.0 / (br.r_ohm + g_l).max(1e-4);
                        geq * (v_ab + g_l * st_p.i_br + st_p.v_l)
                    };
                    let v_l_new = if br.l_h <= 1e-14 || method == Method::Dc {
                        0.0
                    } else {
                        v_ab - br.r_ohm * i_new
                    };
                    cur_br[bi] = CopperBranchState {
                        i_br: i_new,
                        v_l: v_l_new,
                    };
                }
                return Some((x_cur, cur_states, cur_br));
            }
        }
        None
    };

    // Prepare deduplicated PinWaveform storage for all extracted components and ElementWaveform
    // storage for all components and non-virtual copper elements (segments, arcs, vias).
    let mut pins_map: BTreeMap<(u32, String), PinWaveform> = BTreeMap::new();
    let mut elem_map: BTreeMap<ElementId, ElementWaveform> = BTreeMap::new();
    for comp in &circuit.components {
        for p in &comp.pins {
            pins_map
                .entry((comp.footprint_id, p.pin_number.clone()))
                .or_insert_with(|| PinWaveform {
                    footprint_id: comp.footprint_id,
                    reference: comp.reference.clone(),
                    pin_number: p.pin_number.clone(),
                    net_id: p.net_id,
                    net_name: p.net_name.clone(),
                    pad_count: p.pad_ids.len(),
                    ..Default::default()
                });
        }
        elem_map.entry(ElementId::Footprint(comp.footprint_id)).or_default();
    }
    for br in &circuit.copper_branches {
        if br.is_virtual {
            continue;
        }
        for m in &br.members {
            elem_map.entry(m.element_id).or_default();
        }
    }

    // Track RMS power accumulator per component and per copper element (plus peak |I|).
    let mut comp_p_accum: Vec<(f64, f64)> = vec![(0.0, 0.0); circuit.components.len()];
    let mut branch_peak_i: HashMap<ElementId, f64> = HashMap::new();
    let mut branch_p_accum: HashMap<ElementId, (f64, f64)> = HashMap::new();

    // Scratch per-sample aggregator so split segments at T-junctions push exactly one sample per t.
    let mut step_cu_sample: HashMap<ElementId, (f64, f64, f64)> = HashMap::new();

    let mut record_sample = |t_s: f64,
                             xv: &[f64],
                             sts: &[CompState],
                             bsts: &[CopperBranchState],
                             pins_map: &mut BTreeMap<(u32, String), PinWaveform>,
                             elem_map: &mut BTreeMap<ElementId, ElementWaveform>,
                             comp_p_accum: &mut [(f64, f64)],
                             branch_peak_i: &mut HashMap<ElementId, f64>,
                             branch_p_accum: &mut HashMap<ElementId, (f64, f64)>,
                             dt_w: f64| {
        let nv = |n: usize| -> f64 { if n == 0 { 0.0 } else { xv[n - 1] } };
        for (ci, comp) in circuit.components.iter().enumerate() {
            let st = &sts[ci];
            let (pin_currents, p_loss) = compute_component_pin_currents(comp, st, ind_branch_idx[ci], nv);
            for (pi, &i_in) in pin_currents.iter().enumerate() {
                let p = &comp.pins[pi];
                let v = nv(p.node);
                if let Some(pw) = pins_map.get_mut(&(comp.footprint_id, p.pin_number.clone())) {
                    pw.voltage_v.push((t_s, v));
                    pw.current_a.push((t_s, i_in));
                    pw.power_w.push((t_s, v * i_in));
                }
            }
            if let Some(ew) = elem_map.get_mut(&ElementId::Footprint(comp.footprint_id)) {
                let v_ref = nv(comp.pins[0].node);
                let i_ref = pin_currents.first().copied().unwrap_or(0.0);
                ew.voltage_v.push((t_s, v_ref));
                ew.current_a.push((t_s, i_ref));
                ew.power_w.push((t_s, p_loss));
            }
            if dt_w > 0.0 && p_loss.is_finite() {
                comp_p_accum[ci].0 += p_loss * dt_w;
                comp_p_accum[ci].1 += dt_w;
            }
        }

        // Record exact KCL transient I(t), V(t), P(t) onto every non-virtual PCB trace/arc/via.
        step_cu_sample.clear();
        for (bi, br) in circuit.copper_branches.iter().enumerate() {
            if br.is_virtual || br.members.is_empty() {
                continue;
            }
            let va = nv(br.node_a);
            let vb = nv(br.node_b);
            let i_br = bsts[bi].i_br;
            for m in &br.members {
                let i_elem = m.sign * i_br;
                let v_elem = va + m.v_frac_mid * (vb - va);
                let p_elem = i_elem * i_elem * m.r_ohm;
                let entry = step_cu_sample
                    .entry(m.element_id)
                    .or_insert((v_elem, i_elem, p_elem));
                if i_elem.abs() > entry.1.abs() {
                    entry.0 = v_elem;
                    entry.1 = i_elem;
                }
                if p_elem > entry.2 {
                    entry.2 = p_elem;
                }
            }
        }
        for (&eid, &(v_elem, i_elem, p_elem)) in &step_cu_sample {
            if let Some(ew) = elem_map.get_mut(&eid) {
                ew.voltage_v.push((t_s, v_elem));
                ew.current_a.push((t_s, i_elem));
                ew.power_w.push((t_s, p_elem));
            }
            let pk = branch_peak_i.entry(eid).or_insert(0.0);
            if i_elem.abs() > *pk {
                *pk = i_elem.abs();
            }
            if dt_w > 0.0 && p_elem.is_finite() {
                let acc = branch_p_accum.entry(eid).or_insert((0.0, 0.0));
                acc.0 += p_elem * dt_w;
                acc.1 += dt_w;
            }
        }
    };

    // Initial state: DC operating point if requested, otherwise zero-state startup.
    if config.start_from_dc_op
        && let Some((x0, st0, b0)) = solve_step_nr(Method::Dc, 0.0, 1.0, &x, &states, &br_states)
    {
        x = x0;
        states = st0;
        br_states = b0;
    }
    record_sample(
        0.0,
        &x,
        &states,
        &br_states,
        &mut pins_map,
        &mut elem_map,
        &mut comp_p_accum,
        &mut branch_peak_i,
        &mut branch_p_accum,
        0.0,
    );

    // Phase A: High-resolution adaptive integration across the electrical transient window `t_elec`.
    let mut t_s = 0.0f64;
    let mut dt = dt0;
    let mut steps = 0usize;
    let mut be_countdown = 2u32;
    let mut converged = true;
    let mut warnings = circuit.warnings.clone();

    let min_dt = (t_elec * 1e-6).max(1e-8);
    let max_dt_elec = (t_elec / 80.0).max(min_dt * 10.0);

    while t_s < t_elec - 1e-12 && steps < config.max_steps {
        cancel.check()?;
        let step_dt = dt.min(t_elec - t_s);
        let t_next = t_s + step_dt;

        // Switch to 2 BE steps on any discontinuous Pulse/Step edge to kill trapezoidal ringing.
        let mut hit_edge = false;
        for vs in &circuit.v_sources {
            let f0 = vs.waveform.factor_at(t_s as f32);
            let f1 = vs.waveform.factor_at(t_next as f32);
            if (f1 - f0).abs() > 0.25 && !matches!(vs.waveform, LoadWaveform::Sine { .. }) {
                hit_edge = true;
            }
        }
        if hit_edge {
            be_countdown = 2;
        }

        let method = if be_countdown > 0 {
            Method::BackwardEuler
        } else {
            Method::Trapezoidal
        };

        let mut accepted = solve_step_nr(method, t_next, step_dt, &x, &states, &br_states);
        if accepted.is_none() {
            // Retry with halved timestep and Backward Euler for robustness.
            dt = (step_dt * 0.5).max(min_dt);
            be_countdown = 2;
            if dt <= min_dt * 1.01 {
                warnings.push(format!("MNA step stalled at t = {t_s:.3e} s; stopping transient early"));
                converged = false;
                break;
            }
            continue;
        }

        let (x_next, st_next, br_next) = accepted.take().unwrap();

        // Simple LTE proxy via node voltage delta relative to previous step slope.
        let max_v_scale = x_next
            .iter()
            .take(num_nodes)
            .map(|v| v.abs())
            .fold(1.0f64, f64::max);
        let max_dv = x_next
            .iter()
            .zip(x.iter())
            .take(num_nodes)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        // During smooth constant-source startup ramp, keep steps small until ramp completes.
        let in_ramp = rise_s > 0.0 && t_next < rise_s * 1.25;
        let rel_change = max_dv / (config.lte_abs_tol + config.lte_rel_tol * max_v_scale * 20.0);

        if in_ramp {
            dt = (rise_s / 8.0).clamp(min_dt, max_dt_elec);
        } else if rel_change > 3.5 && step_dt > min_dt * 2.0 && steps > 4 {
            dt = (step_dt * 0.5).max(min_dt);
            continue;
        } else if rel_change < 0.7 {
            dt = (step_dt * 1.35).min(max_dt_elec);
        } else {
            dt = step_dt.min(max_dt_elec);
        }

        t_s = t_next;
        x = x_next;
        states = st_next;
        br_states = br_next;
        steps += 1;
        be_countdown = be_countdown.saturating_sub(1);

        record_sample(
            t_s,
            &x,
            &states,
            &br_states,
            &mut pins_map,
            &mut elem_map,
            &mut comp_p_accum,
            &mut branch_peak_i,
            &mut branch_p_accum,
            step_dt,
        );
    }

    // Phase B: Optionally extend waveform horizon out to `total_duration_s` with coarse steps so
    // "Full Window" view spans the exact same duration as thermal graphs.
    if total_dur > t_elec + 1e-6 && converged {
        let tail_steps = 16usize;
        let dt_tail = (total_dur - t_elec) / tail_steps as f64;
        for k in 1..=tail_steps {
            cancel.check()?;
            let t_next = (t_elec + dt_tail * k as f64).min(total_dur);
            if let Some((x_next, st_next, br_next)) =
                solve_step_nr(Method::BackwardEuler, t_next, dt_tail, &x, &states, &br_states)
            {
                t_s = t_next;
                x = x_next;
                states = st_next;
                br_states = br_next;
                steps += 1;
                record_sample(
                    t_s,
                    &x,
                    &states,
                    &br_states,
                    &mut pins_map,
                    &mut elem_map,
                    &mut comp_p_accum,
                    &mut branch_peak_i,
                    &mut branch_p_accum,
                    dt_tail,
                );
            } else {
                break;
            }
        }
    }

    // Parallel LTTB downsampling across pins and copper elements via Rayon.
    let mut pins_vec: Vec<_> = pins_map.into_iter().collect();
    pins_vec.par_iter_mut().for_each(|(_, pw)| {
        if pw.voltage_v.len() > MAX_RECORDED_POINTS {
            pw.voltage_v = pcb_core::downsample_lttb(&pw.voltage_v, MAX_RECORDED_POINTS);
            pw.current_a = pcb_core::downsample_lttb(&pw.current_a, MAX_RECORDED_POINTS);
            pw.power_w = pcb_core::downsample_lttb(&pw.power_w, MAX_RECORDED_POINTS);
        }
    });
    let pins_map: BTreeMap<(u32, String), PinWaveform> = pins_vec.into_iter().collect();

    let mut elem_vec: Vec<_> = elem_map.into_iter().collect();
    elem_vec.par_iter_mut().for_each(|(_, ew)| {
        if ew.voltage_v.len() > MAX_RECORDED_POINTS {
            ew.voltage_v = pcb_core::downsample_lttb(&ew.voltage_v, MAX_RECORDED_POINTS);
            ew.current_a = pcb_core::downsample_lttb(&ew.current_a, MAX_RECORDED_POINTS);
            ew.power_w = pcb_core::downsample_lttb(&ew.power_w, MAX_RECORDED_POINTS);
        }
    });
    let elem_map: BTreeMap<ElementId, ElementWaveform> = elem_vec.into_iter().collect();

    // Compute settled per-pad currents/voltages, branch metrics, and RMS component power losses.
    let nv = |n: usize| -> f64 { if n == 0 { 0.0 } else { x[n - 1] } };
    let mut pad_currents_a = HashMap::new();
    let mut component_power_w = HashMap::new();
    for (ci, comp) in circuit.components.iter().enumerate() {
        let (pin_currents, _) =
            compute_component_pin_currents(comp, &states[ci], ind_branch_idx[ci], nv);
        for (pi, &i_in) in pin_currents.iter().enumerate() {
            let p = &comp.pins[pi];
            let count = p.pad_ids.len().max(1) as f64;
            let per_pad = (i_in / count) as f32;
            for &pid in &p.pad_ids {
                pad_currents_a.insert(pid, per_pad);
            }
        }
        let (p_sum, t_sum) = comp_p_accum[ci];
        let p_avg = if t_sum > 0.0 { p_sum / t_sum } else { 0.0 };
        component_power_w.insert(comp.footprint_id, p_avg.max(0.0) as f32);

        if matches!(comp.kind, ExtractedKind::Diode { .. }) {
            let i_settled = pin_currents.first().copied().unwrap_or(0.0);
            if i_settled.abs() > 10.0 {
                let v_ab = nv(comp.pins[0].node) - nv(comp.pins[1].node);
                warnings.push(format!(
                    "Diode/TVS '{}' is conducting {:.2} A steady-state (V_ab={:.2} V) — verify polarity or unidirectional vs. bidirectional part selection.",
                    comp.reference,
                    i_settled.abs(),
                    v_ab
                ));
            }
        }
    }

    let mut pad_voltages_v = HashMap::with_capacity(circuit.pad_to_node.len());
    for (&pid, &node) in &circuit.pad_to_node {
        pad_voltages_v.insert(pid, nv(node) as f32);
    }

    let mut branch_settled_current_a = HashMap::new();
    let mut branch_settled_voltage_v = HashMap::new();
    for (bi, br) in circuit.copper_branches.iter().enumerate() {
        if br.is_virtual || br.members.is_empty() {
            continue;
        }
        let va = nv(br.node_a);
        let vb = nv(br.node_b);
        let i_br = br_states[bi].i_br;
        for m in &br.members {
            let i_elem = m.sign * i_br;
            let v_elem = va + m.v_frac_mid * (vb - va);
            let prev_i = branch_settled_current_a.get(&m.element_id).copied().unwrap_or(0.0f32);
            if !branch_settled_current_a.contains_key(&m.element_id) || i_elem.abs() as f32 > prev_i.abs() {
                branch_settled_current_a.insert(m.element_id, i_elem as f32);
                branch_settled_voltage_v.insert(m.element_id, v_elem as f32);
            }
        }
    }
    let branch_peak_current_a: HashMap<ElementId, f32> = branch_peak_i
        .into_iter()
        .map(|(k, v)| (k, v as f32))
        .collect();
    let branch_rms_power_w: HashMap<ElementId, f32> = branch_p_accum
        .into_iter()
        .map(|(k, (ps, ts))| (k, if ts > 0.0 { (ps / ts).max(0.0) as f32 } else { 0.0 }))
        .collect();

    let mut net_voltages_v = HashMap::new();
    for (&net_id, &node) in &circuit.net_to_node {
        net_voltages_v.insert(net_id, nv(node) as f32);
    }

    Ok(MnaResult {
        circuit_ts: CircuitTimeSeries {
            pins: pins_map,
            elements: elem_map,
            electrical_transient_end_s: t_elec,
            circuit_summary: circuit.summary,
        },
        pad_currents_a,
        pad_voltages_v,
        branch_settled_current_a,
        branch_peak_current_a,
        branch_settled_voltage_v,
        branch_rms_power_w,
        component_power_w,
        net_voltages_v,
        steps_executed: steps,
        converged,
        warnings,
    })
}

fn compute_component_pin_currents(
    comp: &ExtractedComponent,
    st: &CompState,
    ind_br: Option<usize>,
    nv: impl Fn(usize) -> f64,
) -> (Vec<f64>, f64) {
    match comp.kind {
        ExtractedKind::Resistor { r_ohm } | ExtractedKind::Fuse { r_ohm } => {
            let v_ab = nv(comp.pins[0].node) - nv(comp.pins[1].node);
            let i = v_ab / r_ohm.max(1e-4);
            (vec![i, -i], i * i * r_ohm)
        }
        ExtractedKind::Capacitor { esr_ohm, .. } => {
            let i = st.i_cap;
            (vec![i, -i], i * i * esr_ohm)
        }
        ExtractedKind::Inductor { dcr_ohm, .. } => {
            let i = ind_br.map(|_| st.i_ind).unwrap_or(0.0);
            (vec![i, -i], i * i * dcr_ohm)
        }
        ExtractedKind::Diode {
            is_a,
            n_ideality,
            r_series,
            v_br,
            bidirectional,
        } => {
            let v_ab = nv(comp.pins[0].node) - nv(comp.pins[1].node);
            let i_tot = if bidirectional {
                let vb = v_br.unwrap_or(33.0);
                let i1 = solve_diode_with_rs(v_ab - vb, st.vd_nr, is_a, n_ideality, r_series).1;
                let i2 = solve_diode_with_rs(-v_ab - vb, st.vd_rev_nr, is_a, n_ideality, r_series).1;
                i1 - i2
            } else {
                let mut i = solve_diode_with_rs(v_ab, st.vd_nr, is_a, n_ideality, r_series).1;
                if let Some(vb) = v_br {
                    i -= solve_diode_with_rs(-v_ab - vb, st.vd_rev_nr, is_a, n_ideality, r_series).1;
                }
                i
            };
            let p = (v_ab * i_tot).abs();
            (vec![i_tot, -i_tot], p)
        }
        ExtractedKind::MultiDiode {
            is_a,
            n_ideality,
            r_series,
            common_pin_idx,
            common_is_cathode,
        } => {
            let mut out = vec![0.0; comp.pins.len()];
            let mut p_tot = 0.0;
            for pi in 0..comp.pins.len() {
                if pi == common_pin_idx {
                    continue;
                }
                let (na, nb) = if common_is_cathode {
                    (comp.pins[pi].node, comp.pins[common_pin_idx].node)
                } else {
                    (comp.pins[common_pin_idx].node, comp.pins[pi].node)
                };
                let v_ab = nv(na) - nv(nb);
                let v_init = st.vd_multi.get(pi).copied().unwrap_or(0.0);
                let i_ch = solve_diode_with_rs(v_ab, v_init, is_a, n_ideality, r_series).1;
                p_tot += (v_ab * i_ch).abs();
                if common_is_cathode {
                    out[pi] += i_ch;
                    out[common_pin_idx] -= i_ch;
                } else {
                    out[common_pin_idx] += i_ch;
                    out[pi] -= i_ch;
                }
            }
            (out, p_tot)
        }
        ExtractedKind::Mosfet {
            is_pmos,
            gate_pin_idx,
            drain_pin_idx,
            source_pin_idx,
            rds_on,
            v_th,
            force_state,
        } => {
            let vg = nv(comp.pins[gate_pin_idx].node);
            let vd = nv(comp.pins[drain_pin_idx].node);
            let vs = nv(comp.pins[source_pin_idx].node);
            let v_gs = vg - vs;
            let v_ds = vd - vs;
            let g_ch = mosfet_channel_g(v_gs, is_pmos, rds_on, v_th, force_state);
            let i_ch = g_ch * v_ds;
            let v_bd = if is_pmos { vd - vs } else { vs - vd };
            let (_, i_bd, _) = solve_diode_with_rs(v_bd, st.vd_nr, 1e-10, 1.3, 0.05);
            let i_d = if is_pmos { i_ch + i_bd } else { i_ch - i_bd };
            let i_g = (vg - vs) * 1e-8;
            let mut out = vec![0.0; comp.pins.len()];
            out[drain_pin_idx] = i_d;
            out[source_pin_idx] = -i_d - i_g;
            out[gate_pin_idx] = i_g;
            let p = (v_ds * i_d).abs();
            (out, p)
        }
    }
}
