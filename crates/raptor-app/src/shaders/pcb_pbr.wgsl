struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    params: vec4<f32>, // x = ghost_desat (0..1), y = alpha_mul, z = is_unlit, w = 0
};

@group(0) @binding(0) var<uniform> u: CameraUniform;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_main(inp: VsIn) -> VsOut {
    var out: VsOut;
    let wp = u.model * vec4<f32>(inp.pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_n = normalize((u.model * vec4<f32>(inp.normal, 0.0)).xyz);
    out.color = inp.color * u.tint;
    out.clip_pos = u.view_proj * wp;
    return out;
}

@fragment
fn fs_main(inp: VsOut) -> @location(0) vec4<f32> {
    var base_rgb = inp.color.rgb;
    if (u.params.x > 0.01) {
        let luma = dot(base_rgb, vec3<f32>(0.299, 0.587, 0.114));
        base_rgb = mix(base_rgb, vec3<f32>(luma * 0.85), u.params.x);
    }

    if (u.params.z > 0.5) {
        return vec4<f32>(base_rgb, inp.color.a * u.params.y);
    }

    let n = normalize(inp.world_n);
    let l1 = normalize(u.light_dir.xyz);
    let l2 = normalize(vec3<f32>(-0.6, -0.5, 0.65));
    let v = normalize(u.eye_pos.xyz - inp.world_pos);

    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0) * 0.42;
    let hemi = 0.24 + 0.14 * (n.z * 0.5 + 0.5);

    let h = normalize(l1 + v);
    let spec = pow(max(dot(n, h), 0.0), 36.0) * 0.28;

    let lit = base_rgb * (hemi + ndl1 * 0.82 + ndl2) + vec3<f32>(spec);
    return vec4<f32>(lit, inp.color.a * u.params.y);
}
