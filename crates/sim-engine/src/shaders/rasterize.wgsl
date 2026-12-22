// Hardware 2D PCB grid rasterization into a `TextureFormat::Rgba32Uint` target.
// Output texel channels:
//   r = net_id
//   g = bitcast<u32>(cu_thickness_m)
//   b = owner_tag (0=none, 1=Zone, 2=Segment, 3=Arc, 4=Pad, 5=Via)
//   a = owner_id

struct GridUniform {
    origin_mm: vec2<f32>,
    inv_extent_mm: vec2<f32>,
    cell_mm: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> grid: GridUniform;

fn world_to_ndc(p_mm: vec2<f32>) -> vec2<f32> {
    let uv = (p_mm - grid.origin_mm) * grid.inv_extent_mm;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

// -----------------------------------------------------------------------------
// Pipeline 1: Flat-shaded triangulated copper zones (earcutr)
// -----------------------------------------------------------------------------

struct ZoneVertIn {
    @location(0) pos_mm: vec2<f32>,
    @location(1) net_id: u32,
    @location(2) cu_t_bits: u32,
    @location(3) owner_tag: u32,
    @location(4) owner_id: u32,
};

struct ZoneVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) net_id: u32,
    @location(1) @interpolate(flat) cu_t_bits: u32,
    @location(2) @interpolate(flat) owner_tag: u32,
    @location(3) @interpolate(flat) owner_id: u32,
};

@vertex
fn vs_zone(in: ZoneVertIn) -> ZoneVertOut {
    var out: ZoneVertOut;
    let ndc = world_to_ndc(in.pos_mm);
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.net_id = in.net_id;
    out.cu_t_bits = in.cu_t_bits;
    out.owner_tag = in.owner_tag;
    out.owner_id = in.owner_id;
    return out;
}

@fragment
fn fs_zone(in: ZoneVertOut) -> @location(0) vec4<u32> {
    return vec4<u32>(in.net_id, in.cu_t_bits, in.owner_tag, in.owner_id);
}

// -----------------------------------------------------------------------------
// Pipeline 2: Instanced analytic SDF quads (segments, arcs, pads, vias)
// -----------------------------------------------------------------------------

struct SdfPrimitive {
    p0: vec2<f32>,      // capsule start `a` or pad center
    p1: vec2<f32>,      // capsule end `b` or pad half-extents (hx, hy)
    kind: u32,          // 0 = capsule/via, 1 = rect pad, 2 = round/oval pad
    net_id: u32,
    cu_t_bits: u32,
    owner_tag: u32,
    owner_id: u32,
    param0: f32,        // capsule radius `r` or sin(-rot_rad)
    param1: f32,        // unused for capsule, or cos(-rot_rad)
    _pad: f32,
};

@group(0) @binding(1) var<storage, read> prims: array<SdfPrimitive>;

struct SdfVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_mm: vec2<f32>,
    @location(1) @interpolate(flat) prim_idx: u32,
};

@vertex
fn vs_sdf(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) inst: u32,
) -> SdfVertOut {
    let p = prims[inst];
    var mn: vec2<f32>;
    var mx: vec2<f32>;
    if p.kind == 0u {
        let pad_r = p.param0 + grid.cell_mm;
        mn = min(p.p0, p.p1) - vec2<f32>(pad_r, pad_r);
        mx = max(p.p0, p.p1) + vec2<f32>(pad_r, pad_r);
    } else {
        let ext = max(p.p1.x, p.p1.y) + grid.cell_mm;
        mn = p.p0 - vec2<f32>(ext, ext);
        mx = p.p0 + vec2<f32>(ext, ext);
    }

    var corner: vec2<f32>;
    switch vid {
        case 0u: { corner = vec2<f32>(mn.x, mn.y); }
        case 1u: { corner = vec2<f32>(mx.x, mn.y); }
        case 2u: { corner = vec2<f32>(mx.x, mx.y); }
        case 3u: { corner = vec2<f32>(mn.x, mn.y); }
        case 4u: { corner = vec2<f32>(mx.x, mx.y); }
        default: { corner = vec2<f32>(mn.x, mx.y); }
    }

    var out: SdfVertOut;
    let ndc = world_to_ndc(corner);
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.world_mm = corner;
    out.prim_idx = inst;
    return out;
}

@fragment
fn fs_sdf(in: SdfVertOut) -> @location(0) vec4<u32> {
    let p = prims[in.prim_idx];
    let pt = in.world_mm;

    if p.kind == 0u {
        let ab = p.p1 - p.p0;
        let ab2 = dot(ab, ab);
        var t = 0.0;
        if ab2 > 1e-8 {
            t = clamp(dot(pt - p.p0, ab) / ab2, 0.0, 1.0);
        }
        let d = pt - (p.p0 + t * ab);
        if dot(d, d) > p.param0 * p.param0 {
            discard;
        }
    } else {
        let d = pt - p.p0;
        let sr = p.param0;
        let cr = p.param1;
        let lx = d.x * cr - d.y * sr;
        let ly = d.x * sr + d.y * cr;
        if p.kind == 2u {
            let nx = lx / p.p1.x;
            let ny = ly / p.p1.y;
            if nx * nx + ny * ny > 1.0 {
                discard;
            }
        } else {
            if abs(lx) > p.p1.x || abs(ly) > p.p1.y {
                discard;
            }
        }
    }

    return vec4<u32>(p.net_id, p.cu_t_bits, p.owner_tag, p.owner_id);
}
