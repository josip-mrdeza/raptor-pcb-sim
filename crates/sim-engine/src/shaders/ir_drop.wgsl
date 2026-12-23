// Race-free 2.5D Multi-Layer Red-Black residual SOR solver for DC IR Drop (KCL).
// Binding 1 (`voltage`) holds the per-net perturbation u_i = V_i - V_ref(net_i) so zero-load
// uniform copper stays bit-exact 0.0 without f32 rounding drift.
// Dispatched twice per SOR iteration (parity = 0 for red, parity = 1 for black).

struct Params {
    nx: u32,
    ny: u32,
    num_layers: u32,
    parity: u32,
    omega: f32,
    inv_cell_sq_dummy: f32, // unused placeholder kept for 16-byte alignment
    load_factor: f32,
    _pad: f32,
};

struct ViaEntry {
    neighbor: u32,
    g_elec: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> voltage: array<f32>; // perturbation u = V - V_ref
@group(0) @binding(2) var<storage, read> g_eff: array<f32>;        // sigma(T) * thickness [S]
@group(0) @binding(3) var<storage, read> copper_mask: array<u32>;  // 1 = copper, 0 = empty
@group(0) @binding(4) var<storage, read> net_id: array<u32>;
@group(0) @binding(5) var<storage, read> fixed_flag: array<u32>;   // 1 = Dirichlet anchor
@group(0) @binding(6) var<storage, read> injection_a: array<f32>;  // base current injection [A]
@group(0) @binding(7) var<storage, read> via_offset: array<u32>;
@group(0) @binding(8) var<storage, read> via_count: array<u32>;
@group(0) @binding(9) var<storage, read> via_entries: array<ViaEntry>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let y = gid.y;
    let l = gid.z;
    let x = gid.x * 2u + ((y + l + params.parity) & 1u);
    if (x >= params.nx || y >= params.ny || l >= params.num_layers) {
        return;
    }

    let plane = params.nx * params.ny;
    let idx = l * plane + y * params.nx + x;
    if (copper_mask[idx] == 0u || fixed_flag[idx] != 0u) {
        return;
    }

    let my_net = net_id[idx];
    if (my_net == 0u) {
        return;
    }
    let g_c = g_eff[idx];
    if (g_c <= 0.0) {
        return;
    }

    let u_old = voltage[idx];
    var residual: f32 = injection_a[idx] * params.load_factor;
    var sum_g: f32 = 0.0;

    // -X neighbor
    if (x > 0u) {
        let nb = idx - 1u;
        if (copper_mask[nb] != 0u && net_id[nb] == my_net) {
            let g_n = g_eff[nb];
            let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
            sum_g += g_edge;
            residual += g_edge * (voltage[nb] - u_old);
        }
    }
    // +X neighbor
    if (x + 1u < params.nx) {
        let nb = idx + 1u;
        if (copper_mask[nb] != 0u && net_id[nb] == my_net) {
            let g_n = g_eff[nb];
            let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
            sum_g += g_edge;
            residual += g_edge * (voltage[nb] - u_old);
        }
    }
    // -Y neighbor
    if (y > 0u) {
        let nb = idx - params.nx;
        if (copper_mask[nb] != 0u && net_id[nb] == my_net) {
            let g_n = g_eff[nb];
            let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
            sum_g += g_edge;
            residual += g_edge * (voltage[nb] - u_old);
        }
    }
    // +Y neighbor
    if (y + 1u < params.ny) {
        let nb = idx + params.nx;
        if (copper_mask[nb] != 0u && net_id[nb] == my_net) {
            let g_n = g_eff[nb];
            let g_edge = (2.0 * g_c * g_n) / (g_c + g_n + 1e-30);
            sum_g += g_edge;
            residual += g_edge * (voltage[nb] - u_old);
        }
    }

    // Vertical plated via links
    let v_start = via_offset[idx];
    let v_cnt = via_count[idx];
    for (var k: u32 = 0u; k < v_cnt; k = k + 1u) {
        let entry = via_entries[v_start + k];
        if (net_id[entry.neighbor] == my_net) {
            sum_g += entry.g_elec;
            residual += entry.g_elec * (voltage[entry.neighbor] - u_old);
        }
    }

    if (sum_g > 1e-30) {
        voltage[idx] = u_old + params.omega * (residual / sum_g);
    }
}
