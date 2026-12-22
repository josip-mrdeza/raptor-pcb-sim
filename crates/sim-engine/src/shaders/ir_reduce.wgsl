// GPU workgroup reduction computing max(|curr[i] - prev[i]|) across the full grid.
// Emits 1 f32 per workgroup (<= 1024 floats = 4 KB readback instead of multi-MB full-grid copy).

struct ReduceParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> curr: array<f32>;
@group(0) @binding(2) var<storage, read> prev: array<f32>;
@group(0) @binding(3) var<storage, read_write> wg_max: array<f32>;

var<workgroup> shared_max: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = lid.x;
    let stride = num_wg.x * 256u;
    var i = wid.x * 256u + tid;
    var best: f32 = 0.0;

    while (i < params.count) {
        let d = abs(curr[i] - prev[i]);
        best = max(best, d);
        i = i + stride;
    }

    shared_max[tid] = best;
    workgroupBarrier();

    var offset: u32 = 128u;
    while (offset > 0u) {
        if (tid < offset) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + offset]);
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }

    if (tid == 0u) {
        wg_max[wid.x] = shared_max[0];
    }
}
