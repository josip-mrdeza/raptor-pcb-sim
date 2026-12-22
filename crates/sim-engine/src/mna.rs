//! Pure-Rust double-precision (`f64`) adaptive Transient Modified Nodal Analysis (MNA) solver
//! supporting R, C (+ESR), L (+DCR), fuses, Shockley diodes/TVS/Zeners, gate-controlled MOSFETs
//! with body diodes, and time-varying voltage/current excitations.

use crate::SimError;
use crate::mna_extract::{
    ExtractedCircuit, ExtractedComponent, ExtractedKind, extract_circuit_from_project,
};
use pcb_core::{
    CancellationToken, CircuitTimeSeries, ElementId, ElementWaveform, LoadWaveform, PcbProject,
    PinWaveform,
};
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
            source_rise_s: 10e-6,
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
    /// Junction voltage from previous NR iteration for `pnjlim`.
    vd_nr: f64,
    vd_rev_nr: f64,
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
        }
    }
}

/// SPICE `pnjlim` diode junction voltage step limiter preventing Newton overflow in `exp(v/nVt)`.
#[inline]
fn pnjlim(v_new: f64, v_old: f64, v_te: f64, v_crit: f64) -> f64 {
    if v_new > v_crit && (v_new - v_old).abs() > 2.0 * v_te {
        if v_old > 0.0 {
            let arg = 1.0 + (v_new - v_old) / v_te;
            if arg > 0.0 {
                v_old + v_te * arg.ln()
            } else {
                v_crit
            }
        } else {
            v_te * (v_new / v_te).max(1e-12).ln()
        }
    } else {
        v_new
    }
}

/// Evaluates Shockley diode `(current_a, conductance_s)` at junction voltage `v_j`.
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

/// Full `f64` Gaussian elimination with partial pivoting (row-major flat slice `a[r*n + c]`).
fn solve_linear_f64(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-18 || !pivot_abs.is_finite() {
            // Regularize tiny/singular pivot mildly to prevent solver crash on floating nets.
            a[k * n + k] += GMIN;
        } else if pivot_row != k {
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
            b.swap(k, pivot_row);
        }

        let diag = a[k * n + k];
        if diag.abs() < 1e-24 {
            return None;
        }
        let inv_diag = 1.0 / diag;
        for r in (k + 1)..n {
            let a_rk = a[r * n + k];
            if a_rk == 0.0 {
                continue;
            }
            let factor = a_rk * inv_diag;
            a[r * n + k] = 0.0;
            let k_row = k * n;
            let r_row = r * n;
            for c in (k + 1)..n {
                let val = a[k_row + c];
                if val != 0.0 {
                    a[r_row + c] -= factor * val;
                }
            }
            b[r] -= factor * b[k];
        }
    }

    let mut x = vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        let row = r * n;
        for c in (r + 1)..n {
            sum -= a[row + c] * x[c];
        }
        let val = sum / a[row + r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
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
        (config.source_rise_s * 50.0).clamp(1e-3, 0.02)
    } else {
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let tau_dom = taus[(taus.len() * 3) / 4].clamp(1e-5, 0.05);
        (5.0 * tau_dom).clamp(2e-3, 0.20)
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

    let (t_elec, dt0) = estimate_transient_window(&circuit, config);
    let rise_s = if config.start_from_dc_op {
        0.0
    } else {
        config.source_rise_s.max(0.0)
    };

    // Helper: run one Newton-Raphson nonlinear solve for `(method, t_s, dt)`.
    let solve_step_nr = |method: Method,
                         t_s: f64,
                         dt: f64,
                         x_init: &[f64],
                         prev_states: &[CompState]|
     -> Option<(Vec<f64>, Vec<CompState>)> {
        let mut x_cur = x_init.to_vec();
        let mut cur_states = prev_states.to_vec();
        let mut a = vec![0.0f64; dim * dim];
        let mut rhs = vec![0.0f64; dim];

        let stamp_g = |a: &mut [f64], na: usize, nb: usize, g: f64| {
            if na > 0 {
                a[(na - 1) * dim + (na - 1)] += g;
            }
            if nb > 0 {
                a[(nb - 1) * dim + (nb - 1)] += g;
            }
            if na > 0 && nb > 0 {
                a[(na - 1) * dim + (nb - 1)] -= g;
                a[(nb - 1) * dim + (na - 1)] -= g;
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
            a.fill(0.0);
            rhs.fill(0.0);

            // GMIN floor to keep matrix nonsingular for disconnected copper islands.
            for n in 0..num_nodes {
                a[n * dim + n] += GMIN;
            }

            // Stamp voltage sources via series resistance Norton equivalent.
            for vs in &circuit.v_sources {
                let v_src = eval_source_voltage(vs, t_s, rise_s, method == Method::Dc);
                let g_s = 1.0 / vs.series_r_ohm.max(1e-3);
                stamp_g(&mut a, vs.node, 0, g_s);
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
                    let scale = (dv / 0.05).clamp(-10.0, 10.0).tanh().max(0.0);
                    stamp_i(&mut rhs, ld.node_pos, ld.node_ret, i_nom * scale);
                }
            }

            // Stamp components.
            for (ci, comp) in circuit.components.iter().enumerate() {
                let st_prev = &prev_states[ci];
                match comp.kind {
                    ExtractedKind::Resistor { r_ohm } | ExtractedKind::Fuse { r_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        stamp_g(&mut a, na, nb, 1.0 / r_ohm.max(1e-4));
                    }
                    ExtractedKind::Capacitor { c_f, esr_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        match method {
                            Method::Dc => {
                                // Open circuit + tiny leakage
                                stamp_g(&mut a, na, nb, 1e-8);
                            }
                            Method::BackwardEuler => {
                                let g_eq = 1.0 / (esr_ohm + dt / c_f);
                                let i_hist = g_eq * st_prev.v_cap;
                                stamp_g(&mut a, na, nb, g_eq);
                                stamp_i(&mut rhs, nb, na, i_hist);
                            }
                            Method::Trapezoidal => {
                                let half_dt_c = 0.5 * dt / c_f;
                                let g_eq = 1.0 / (esr_ohm + half_dt_c);
                                let v_hist = st_prev.v_cap + half_dt_c * st_prev.i_cap;
                                let i_hist = g_eq * v_hist;
                                stamp_g(&mut a, na, nb, g_eq);
                                stamp_i(&mut rhs, nb, na, i_hist);
                            }
                        }
                    }
                    ExtractedKind::Inductor { l_h, dcr_ohm } => {
                        let na = comp.pins[0].node;
                        let nb = comp.pins[1].node;
                        let br = ind_branch_idx[ci]?;
                        if na > 0 {
                            a[(na - 1) * dim + br] += 1.0;
                            a[br * dim + (na - 1)] += 1.0;
                        }
                        if nb > 0 {
                            a[(nb - 1) * dim + br] -= 1.0;
                            a[br * dim + (nb - 1)] -= 1.0;
                        }
                        match method {
                            Method::Dc => {
                                a[br * dim + br] -= dcr_ohm.max(1e-4);
                                rhs[br] = 0.0;
                            }
                            Method::BackwardEuler => {
                                let g_l = l_h / dt;
                                a[br * dim + br] -= dcr_ohm + g_l;
                                rhs[br] = -g_l * st_prev.i_ind;
                            }
                            Method::Trapezoidal => {
                                let g_l = 2.0 * l_h / dt;
                                a[br * dim + br] -= dcr_ohm + g_l;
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
                        let v_te = (n_ideality * VT_300K).max(0.01);
                        let v_crit = v_te * (v_te / (std::f64::consts::SQRT_2 * is_a)).max(1.0).ln();

                        let mut stamp_junction = |va_b: f64, vd_old: f64, sign: f64| -> f64 {
                            let vd = if iter == 0 {
                                vd_old
                            } else {
                                pnjlim(va_b, vd_old, v_te, v_crit)
                            };
                            let (i_d, g_d) = diode_eval(vd, is_a, n_ideality);
                            // Effective series resistance linearization: G_eff = 1/(1/g_d + r_series)
                            let g_eff = g_d / (1.0 + g_d * r_series);
                            let i_eq = (i_d - g_d * vd) / (1.0 + g_d * r_series);
                            stamp_g(&mut a, na, nb, g_eff);
                            if sign > 0.0 {
                                stamp_i(&mut rhs, na, nb, i_eq);
                            } else {
                                stamp_i(&mut rhs, nb, na, i_eq);
                            }
                            vd
                        };

                        if bidirectional {
                            let vb = v_br.unwrap_or(33.0);
                            cur_states[ci].vd_nr = stamp_junction(v_ab - vb, cur_states[ci].vd_nr, 1.0);
                            cur_states[ci].vd_rev_nr =
                                stamp_junction(-v_ab - vb, cur_states[ci].vd_rev_nr, -1.0);
                        } else {
                            cur_states[ci].vd_nr = stamp_junction(v_ab, cur_states[ci].vd_nr, 1.0);
                            if let Some(vb) = v_br {
                                let v_rev = -v_ab - vb;
                                cur_states[ci].vd_rev_nr =
                                    stamp_junction(v_rev, cur_states[ci].vd_rev_nr, -1.0);
                            }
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
                        stamp_g(&mut a, ng, ns, 1e-8);
                        let v_gs = node_v(&x_cur, ng) - node_v(&x_cur, ns);
                        let g_ch = mosfet_channel_g(v_gs, is_pmos, rds_on, v_th, force_state);
                        stamp_g(&mut a, nd, ns, g_ch);

                        // Body diode (S -> D for NMOS, D -> S for PMOS)
                        let (ba, bc) = if is_pmos { (nd, ns) } else { (ns, nd) };
                        let v_bd = node_v(&x_cur, ba) - node_v(&x_cur, bc);
                        let is_b = 1e-10;
                        let v_te = 1.3 * VT_300K;
                        let v_crit = v_te * (v_te / (std::f64::consts::SQRT_2 * is_b)).max(1.0).ln();
                        let vd = if iter == 0 {
                            cur_states[ci].vd_nr
                        } else {
                            pnjlim(v_bd, cur_states[ci].vd_nr, v_te, v_crit)
                        };
                        let (i_d, g_d) = diode_eval(vd, is_b, 1.3);
                        let g_eff = g_d / (1.0 + g_d * 0.05);
                        let i_eq = (i_d - g_d * vd) / (1.0 + g_d * 0.05);
                        stamp_g(&mut a, ba, bc, g_eff);
                        stamp_i(&mut rhs, ba, bc, i_eq);
                        cur_states[ci].vd_nr = vd;
                    }
                }
            }

            let x_new = solve_linear_f64(dim, &mut a, &mut rhs)?;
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
            x_cur = x_new;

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
                return Some((x_cur, cur_states));
            }
        }
        None
    };

    // Prepare deduplicated PinWaveform storage for all extracted components.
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

    // Track RMS power accumulator per component across the electrical transient window.
    let mut comp_p_accum: Vec<(f64, f64)> = vec![(0.0, 0.0); circuit.components.len()];

    let record_sample = |t_s: f64,
                         xv: &[f64],
                         sts: &[CompState],
                         pins_map: &mut BTreeMap<(u32, String), PinWaveform>,
                         elem_map: &mut BTreeMap<ElementId, ElementWaveform>,
                         comp_p_accum: &mut [(f64, f64)],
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
    };

    // Initial state: DC operating point if requested, otherwise zero-state startup.
    if config.start_from_dc_op {
        if let Some((x0, st0)) = solve_step_nr(Method::Dc, 0.0, 1.0, &x, &states) {
            x = x0;
            states = st0;
        }
    }
    record_sample(0.0, &x, &states, &mut pins_map, &mut elem_map, &mut comp_p_accum, 0.0);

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

        // Predict solution for LTE estimate only when using Trapezoidal after at least 1 step.
        let mut accepted = solve_step_nr(method, t_next, step_dt, &x, &states);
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

        let (x_next, st_next) = accepted.take().unwrap();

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
            dt = (rise_s / 6.0).clamp(min_dt, max_dt_elec);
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
        steps += 1;
        be_countdown = be_countdown.saturating_sub(1);

        record_sample(
            t_s,
            &x,
            &states,
            &mut pins_map,
            &mut elem_map,
            &mut comp_p_accum,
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
            if let Some((x_next, st_next)) =
                solve_step_nr(Method::BackwardEuler, t_next, dt_tail, &x, &states)
            {
                t_s = t_next;
                x = x_next;
                states = st_next;
                steps += 1;
                record_sample(
                    t_s,
                    &x,
                    &states,
                    &mut pins_map,
                    &mut elem_map,
                    &mut comp_p_accum,
                    dt_tail,
                );
            } else {
                break;
            }
        }
    }

    // Downsample recorded curves if they exceeded MAX_RECORDED_POINTS so UI plotting stays crisp.
    for pw in pins_map.values_mut() {
        if pw.voltage_v.len() > MAX_RECORDED_POINTS {
            pw.voltage_v = pcb_core::downsample_lttb(&pw.voltage_v, MAX_RECORDED_POINTS);
            pw.current_a = pcb_core::downsample_lttb(&pw.current_a, MAX_RECORDED_POINTS);
            pw.power_w = pcb_core::downsample_lttb(&pw.power_w, MAX_RECORDED_POINTS);
        }
    }
    for ew in elem_map.values_mut() {
        if ew.voltage_v.len() > MAX_RECORDED_POINTS {
            ew.voltage_v = pcb_core::downsample_lttb(&ew.voltage_v, MAX_RECORDED_POINTS);
            ew.current_a = pcb_core::downsample_lttb(&ew.current_a, MAX_RECORDED_POINTS);
            ew.power_w = pcb_core::downsample_lttb(&ew.power_w, MAX_RECORDED_POINTS);
        }
    }

    // Compute settled per-pad currents and RMS component power dissipation for PCB coupling.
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
    }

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
            let mut i_tot = 0.0;
            if bidirectional {
                let (i1, _) = diode_eval(st.vd_nr, is_a, n_ideality);
                let (i2, _) = diode_eval(st.vd_rev_nr, is_a, n_ideality);
                i_tot += i1 - i2;
            } else {
                let (i1, _) = diode_eval(st.vd_nr, is_a, n_ideality);
                i_tot += i1;
                if v_br.is_some() {
                    let (i2, _) = diode_eval(st.vd_rev_nr, is_a, n_ideality);
                    i_tot -= i2;
                }
            }
            let p = (v_ab * i_tot).abs() + i_tot * i_tot * r_series * 0.0;
            (vec![i_tot, -i_tot], p)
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
            let (i_bd, _) = diode_eval(st.vd_nr, 1e-10, 1.3);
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
