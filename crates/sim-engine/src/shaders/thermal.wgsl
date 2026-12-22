// Unconditionally stable Implicit Backward Euler 2.5D/3D layered transient thermal solver
// using race-free Red-Black Gauss-Seidel/SOR sweeps (`parity = (x + y + l) & 1`).
// Reads `temp_prev` (time t^n), relaxes `temp_cur` (time t^{n+1}) in place. Zero float atomics.

struct ThermalParams {
    nx: u32,
    ny: u32,
    num_layers: u32,
    parity: u32,
    dt_s: f32,
    ambient_c: f32,
    h_top_area: f32,    // h_top * dx * dy [W/K]
    h_bottom_area: f32, // h_bottom * dx * dy [W/K]
    rad_coeff: f32,     // emissivity * sigma_SB * dx * dy [W/K^4]
    omega_th: f32,      // SOR relaxation factor (1.0..1.4)
    _pad1: f32,
    _pad2: f32,
};

struct ThermalViaEntry {
    neighbor: u32,
    g_therm: f32,
};

@group(0) @binding(0) var<uniform> params: ThermalParams;
@group(0) @binding(1) var<storage, read> temp_prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> temp_cur: array<f32>;
@group(0) @binding(3) var<storage, read> inv_cap: array<f32>;    // 1 / C_th [K/J]
@group(0) @binding(4) var<storage, read> g_xy: array<f32>;       // in-plane conductance [W/K]
@group(0) @binding(5) var<storage, read> g_z_down: array<f32>;   // coupling to layer l+1 [W/K]
@group(0) @binding(6) var<storage, read> power_w: array<f32>;    // Joule + component TDP [W]
@group(0) @binding(7) var<storage, read> via_offset: array<u32>;
@group(0) @binding(8) var<storage, read> via_count: array<u32>;
@group(0) @binding(9) var<storage, read> via_entries: array<ThermalViaEntry>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let l = gid.z;
    if (x >= params.nx || y >= params.ny || l >= params.num_layers) {
        return;
    }
    if (((x + y + l) & 1u) != params.parity) {
        return;
    }

    let plane = params.nx * params.ny;
    let idx = l * plane + y * params.nx + x;
    let t_prev = temp_prev[idx];
    let a_dt = 1.0 / max(inv_cap[idx] * params.dt_s, 1e-12); // C_th / dt [W/K]
    let g_c = g_xy[idx];

    var diag: f32 = a_dt;
    var rhs: f32 = a_dt * t_prev + power_w[idx];

    // In-plane conduction (-X, +X, -Y, +Y) using harmonic mean conductance
    if (x > 0u) {
        let nb = idx - 1u;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        diag += g_edge;
        rhs += g_edge * temp_cur[nb];
    }
    if (x + 1u < params.nx) {
        let nb = idx + 1u;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        diag += g_edge;
        rhs += g_edge * temp_cur[nb];
    }
    if (y > 0u) {
        let nb = idx - params.nx;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        diag += g_edge;
        rhs += g_edge * temp_cur[nb];
    }
    if (y + 1u < params.ny) {
        let nb = idx + params.nx;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        diag += g_edge;
        rhs += g_edge * temp_cur[nb];
    }

    // Through-plane dielectric conduction to upper (l-1) and lower (l+1) layers
    if (l > 0u) {
        let nb_up = idx - plane;
        let gz = g_z_down[nb_up];
        diag += gz;
        rhs += gz * temp_cur[nb_up];
    }
    if (l + 1u < params.num_layers) {
        let nb_dn = idx + plane;
        let gz = g_z_down[idx];
        diag += gz;
        rhs += gz * temp_cur[nb_dn];
    }

    // Plated thermal via links
    let vs = via_offset[idx];
    let vc = via_count[idx];
    for (var k: u32 = 0u; k < vc; k = k + 1u) {
        let e = via_entries[vs + k];
        diag += e.g_therm;
        rhs += e.g_therm * temp_cur[e.neighbor];
    }

    // Top & bottom surface convection + linearized Stefan-Boltzmann radiation around t_prev
    var h_surf: f32 = 0.0;
    var rad_mult: f32 = 0.0;
    if (l == 0u) {
        h_surf += params.h_top_area;
        rad_mult += params.rad_coeff;
    }
    if (l + 1u == params.num_layers) {
        h_surf += params.h_bottom_area;
        rad_mult += params.rad_coeff;
    }
    if (h_surf > 0.0) {
        diag += h_surf;
        rhs += h_surf * params.ambient_c;
    }
    if (rad_mult > 0.0) {
        let t0_k = t_prev + 273.15;
        let amb_k = params.ambient_c + 273.15;
        let t0_k2 = t0_k * t0_k;
        let amb_k2 = amb_k * amb_k;
        let q_rad0 = rad_mult * (t0_k2 * t0_k2 - amb_k2 * amb_k2);
        let g_rad = 4.0 * rad_mult * t0_k2 * t0_k;
        diag += g_rad;
        rhs += g_rad * t_prev - q_rad0;
    }

    let t_gs = rhs / max(diag, 1e-20);
    let t_old = temp_cur[idx];
    let t_next = t_old + params.omega_th * (t_gs - t_old);
    temp_cur[idx] = clamp(t_next, -50.0, 500.0);
}
