// GPU workgroup reduction for thermal min/max and probe cell gathering.
// Allows high-frequency (e.g. 0.1 s) graph sampling with <= 8-32 KB PCIe readbacks
// instead of stalling the GPU to copy multi-MB full-grid temperature buffers.

struct ThermalReduceParams {
    cell_count: u32,
    probe_index_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: ThermalReduceParams;
@group(0) @binding(1) var<storage, read> temp_cur: array<f32>;
@group(0) @binding(2) var<storage, read_write> wg_minmax: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> probe_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> probe_values: array<f32>;

var<workgroup> shared_min: array<f32, 256>;
var<workgroup> shared_max: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn reduce_minmax(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = lid.x;
    let stride = num_wg.x * 256u;
    var i = wid.x * 256u + tid;
    var lo: f32 = 1e30;
    var hi: f32 = -1e30;

    while (i < params.cell_count) {
        let v = temp_cur[i];
        lo = min(lo, v);
        hi = max(hi, v);
        i = i + stride;
    }

    shared_min[tid] = lo;
    shared_max[tid] = hi;
    workgroupBarrier();

    var offset: u32 = 128u;
    while (offset > 0u) {
        if (tid < offset) {
            shared_min[tid] = min(shared_min[tid], shared_min[tid + offset]);
            shared_max[tid] = max(shared_max[tid], shared_max[tid + offset]);
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }

    if (tid == 0u) {
        wg_minmax[wid.x] = vec2<f32>(shared_min[0], shared_max[0]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn gather_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.probe_index_count) {
        probe_values[i] = temp_cur[probe_indices[i]];
    }
}
