//! Pure-Rust double-precision (`f64`) sparse direct LU solver with Markowitz-lite
//! minimum-degree threshold pivoting (plus a dense fast path for `n <= 32`).
//!
//! Designed for distributed-copper MNA systems (100–2500 nodes, ~5 nonzeros/row)
//! including asymmetric inductor saddle-point matrices with zero diagonal pivots.

const GMIN: f64 = 1e-9;
const DENSE_FAST_PATH: usize = 32;
const PIVOT_THRESHOLD: f64 = 0.1;

/// Sparse row-major accumulator matrix storing sorted `(col, value)` entries per row.
#[derive(Debug, Clone)]
pub struct SparseMatrix {
    n: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl SparseMatrix {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            rows: vec![Vec::new(); n],
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    pub fn clear(&mut self) {
        for r in &mut self.rows {
            r.clear();
        }
    }

    /// Accumulates `val` into entry `(row, col)`. Ignores exact zeros.
    #[inline]
    pub fn add(&mut self, row: usize, col: usize, val: f64) {
        if val == 0.0 {
            return;
        }
        let r = &mut self.rows[row];
        match r.binary_search_by_key(&col, |&(c, _)| c) {
            Ok(idx) => {
                r[idx].1 += val;
            }
            Err(idx) => {
                r.insert(idx, (col, val));
            }
        }
    }
}

/// Solves `mat * x = rhs` in double precision (`f64`).
/// Applies mild `GMIN` diagonal regularization for singular/floating islands.
pub fn solve_sparse_mna(n: usize, mat: &SparseMatrix, rhs: &[f64]) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    if n <= DENSE_FAST_PATH {
        let mut a = vec![0.0f64; n * n];
        for (r, entries) in mat.rows.iter().enumerate() {
            let base = r * n;
            for &(c, v) in entries {
                a[base + c] += v;
            }
        }
        let mut b = rhs.to_vec();
        return solve_dense_f64(n, &mut a, &mut b);
    }
    solve_sparse_pivot(n, mat, rhs)
}

/// Dense Gaussian elimination with partial pivoting (fast path for small circuits `n <= 32`).
pub fn solve_dense_f64(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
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
            a[k * n + k] += GMIN;
        } else if pivot_row != k {
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
            b.swap(k, pivot_row);
        }

        let diag = a[k * n + k];
        if diag.abs() < 1e-24 || !diag.is_finite() {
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

/// Sparse Gaussian elimination with minimum-column-degree + Markowitz threshold pivoting.
fn solve_sparse_pivot(n: usize, mat: &SparseMatrix, rhs: &[f64]) -> Option<Vec<f64>> {
    let mut rows: Vec<Vec<(usize, f64)>> = mat
        .rows
        .iter()
        .map(|r| r.iter().copied().filter(|&(_, v)| v != 0.0).collect())
        .collect();
    let mut b = rhs.to_vec();

    // Column -> list of active rows containing that column (may contain stale entries filtered by row_alive).
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut col_deg: Vec<usize> = vec![0; n];
    for (r, entries) in rows.iter().enumerate() {
        for &(c, _) in entries {
            col_rows[c].push(r);
            col_deg[c] += 1;
        }
    }

    let mut row_alive = vec![true; n];
    let mut col_alive = vec![true; n];
    // (piv_row, piv_col, piv_val, remaining_entries_in_piv_row)
    type ElimStep = (usize, usize, f64, Vec<(usize, f64)>);
    let mut elim_stack: Vec<ElimStep> = Vec::with_capacity(n);
    // Reusable scratch buffer for sparse row subtraction.
    let mut merged: Vec<(usize, f64)> = Vec::with_capacity(32);

    for _step in 0..n {
        // Choose active column with fewest active rows (immediate pick on degree == 1).
        let mut piv_col: Option<usize> = None;
        let mut best_deg = usize::MAX;
        for c in 0..n {
            if !col_alive[c] {
                continue;
            }
            let d = col_deg[c];
            if d == 1 {
                piv_col = Some(c);
                best_deg = 1;
                break;
            }
            if d > 0 && d < best_deg {
                best_deg = d;
                piv_col = Some(c);
            }
        }

        let Some(pc) = piv_col else {
            // Remaining active columns are completely zero — regularize first alive row/col pair.
            let r_opt = (0..n).find(|&r| row_alive[r]);
            let c_opt = (0..n).find(|&c| col_alive[c]);
            let (Some(pr), Some(pc)) = (r_opt, c_opt) else {
                break;
            };
            row_alive[pr] = false;
            col_alive[pc] = false;
            elim_stack.push((pr, pc, GMIN, Vec::new()));
            continue;
        };

        // Prune stale rows and find max |entry| in column `pc`.
        let mut max_abs = 0.0f64;
        let mut live_cands: Vec<(usize, f64, usize)> = Vec::with_capacity(best_deg.min(64));
        col_rows[pc].retain(|&r| {
            if !row_alive[r] {
                return false;
            }
            if let Ok(idx) = rows[r].binary_search_by_key(&pc, |&(c, _)| c) {
                let v = rows[r][idx].1;
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
                live_cands.push((r, v, rows[r].len()));
                true
            } else {
                false
            }
        });
        col_deg[pc] = live_cands.len();

        let (piv_row, piv_val) = if live_cands.is_empty() {
            // Column emptied after pruning — regularize.
            let pr = (0..n).find(|&r| row_alive[r])?;
            (pr, GMIN)
        } else if max_abs < 1e-18 || !max_abs.is_finite() {
            let (pr, v, _) = live_cands[0];
            (pr, v + GMIN)
        } else {
            // Markowitz threshold pivoting: smallest row nnz among entries >= threshold * max_abs.
            let thresh = PIVOT_THRESHOLD * max_abs;
            let best = live_cands
                .iter()
                .copied()
                .filter(|&(_, v, _)| v.abs() >= thresh)
                .min_by(|a, b| {
                    a.2.cmp(&b.2)
                        .then_with(|| b.1.abs().total_cmp(&a.1.abs()))
                })?;
            (best.0, best.1)
        };

        if piv_val.abs() < 1e-24 || !piv_val.is_finite() {
            return None;
        }

        // Extract pivot row entries (excluding `pc`).
        let piv_full = std::mem::take(&mut rows[piv_row]);
        let mut piv_rest: Vec<(usize, f64)> = Vec::with_capacity(piv_full.len());
        for (c, v) in piv_full {
            if col_alive[c] {
                if col_deg[c] > 0 {
                    col_deg[c] -= 1;
                }
                if c != pc {
                    piv_rest.push((c, v));
                }
            }
        }

        row_alive[piv_row] = false;
        col_alive[pc] = false;

        let inv_piv = 1.0 / piv_val;
        let b_piv = b[piv_row];

        // Eliminate `pc` from every other active row containing `pc`.
        for &(r, a_rpc, _) in &live_cands {
            if r == piv_row || !row_alive[r] {
                continue;
            }
            let factor = a_rpc * inv_piv;
            if factor == 0.0 {
                continue;
            }
            b[r] -= factor * b_piv;

            let target = &mut rows[r];
            merged.clear();
            let mut i = 0usize;
            let mut j = 0usize;
            while i < target.len() && j < piv_rest.len() {
                let (ct, vt) = target[i];
                let (cp, vp) = piv_rest[j];
                if ct == pc {
                    i += 1;
                    continue;
                }
                match ct.cmp(&cp) {
                    std::cmp::Ordering::Less => {
                        if col_alive[ct] {
                            merged.push((ct, vt));
                        }
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        let nv = -factor * vp;
                        if nv.abs() > 1e-30 {
                            merged.push((cp, nv));
                            col_rows[cp].push(r);
                            col_deg[cp] += 1;
                        }
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        let nv = vt - factor * vp;
                        if nv.abs() > 1e-30 {
                            merged.push((ct, nv));
                        } else if col_deg[ct] > 0 {
                            col_deg[ct] -= 1;
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            while i < target.len() {
                let (ct, vt) = target[i];
                if ct != pc && col_alive[ct] {
                    merged.push((ct, vt));
                }
                i += 1;
            }
            while j < piv_rest.len() {
                let (cp, vp) = piv_rest[j];
                let nv = -factor * vp;
                if nv.abs() > 1e-30 {
                    merged.push((cp, nv));
                    col_rows[cp].push(r);
                    col_deg[cp] += 1;
                }
                j += 1;
            }
            std::mem::swap(target, &mut merged);
        }

        elim_stack.push((piv_row, pc, piv_val, piv_rest));
    }

    // Back-substitution in reverse elimination order.
    let mut x = vec![0.0f64; n];
    for (piv_row, pc, piv_val, piv_rest) in elim_stack.iter().rev() {
        let mut sum = b[*piv_row];
        for &(c, v) in piv_rest {
            sum -= v * x[c];
        }
        let val = sum / *piv_val;
        if !val.is_finite() {
            return None;
        }
        x[*pc] = val;
    }
    Some(x)
}
