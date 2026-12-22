// Race-free ping-pong explicit finite-volume 2.5D/3D layered transient thermal solver.
// Reads `temp_in`, writes `temp_out`. Zero float atomics required.

struct ThermalParams {
    nx: u32,
    ny: u32,
    num_layers: u32,
    _pad0: u32,
    dt_s: f32,
    ambient_c: f32,
    h_top_area: f32,    // h_top * dx * dy [W/K]
    h_bottom_area: f32, // h_bottom * dx * dy [W/K]
    rad_coeff: f32,     // emissivity * sigma_SB * dx * dy [W/K^4]
    g_z_fr4: f32,       // default through-plane conductance placeholder
    _pad1: f32,
    _pad2: f32,
};

struct ThermalViaEntry {
    neighbor: u32,
    g_therm: f32,
};

@group(0) @binding(0) var<uniform> params: ThermalParams;
@group(0) @binding(1) var<storage, read> temp_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> temp_out: array<f32>;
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

    let plane = params.nx * params.ny;
    let idx = l * plane + y * params.nx + x;
    let t_c = temp_in[idx];
    let g_c = g_xy[idx];

    var q_net: f32 = power_w[idx];

    // In-plane conduction (-X, +X, -Y, +Y) using harmonic mean conductance
    if (x > 0u) {
        let nb = idx - 1u;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        q_net += g_edge * (temp_in[nb] - t_c);
    }
    if (x + 1u < params.nx) {
        let nb = idx + 1u;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        q_net += g_edge * (temp_in[nb] - t_c);
    }
    if (y > 0u) {
        let nb = idx - params.nx;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        q_net += g_edge * (temp_in[nb] - t_c);
    }
    if (y + 1u < params.ny) {
        let nb = idx + params.nx;
        let g_edge = (2.0 * g_c * g_xy[nb]) / (g_c + g_xy[nb] + 1e-30);
        q_net += g_edge * (temp_in[nb] - t_c);
    }

    // Through-plane dielectric conduction to upper (l-1) and lower (l+1) layers
    if (l > 0u) {
        let nb_up = idx - plane;
        q_net += g_z_down[nb_up] * (temp_in[nb_up] - t_c);
    }
    if (l + 1u < params.num_layers) {
        let nb_dn = idx + plane;
        q_net += g_z_down[idx] * (temp_in[nb_dn] - t_c);
    }

    // Plated thermal via links
    let vs = via_offset[idx];
    let vc = via_count[idx];
    for (var k: u32 = 0u; k < vc; k = k + 1u) {
        let e = via_entries[vs + k];
        q_net += e.g_therm * (temp_in[e.neighbor] - t_c);
    }

    // Top & bottom surface convection + Stefan-Boltzmann radiation
    let t_k = t_c + 273.15;
    let amb_k = params.ambient_c + 273.15;
    let t_k2 = t_k * t_k;
    let amb_k2 = amb_k * amb_k;
    let rad_diff = (t_k2 * t_k2) - (amb_k2 * amb_k2);

    if (l == 0u) {
        q_net -= params.h_top_area * (t_c - params.ambient_c);
        q_net -= params.rad_coeff * rad_diff;
    }
    if (l + 1u == params.num_layers) {
        q_net -= params.h_bottom_area * (t_c - params.ambient_c);
        q_net -= params.rad_coeff * rad_diff;
    }

    let t_next = t_c + params.dt_s * q_net * inv_cap[idx];
    temp_out[idx] = clamp(t_next, -50.0, 500.0);
}
