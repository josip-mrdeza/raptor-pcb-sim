struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    model: mat4x4<f32>,
    tint: vec4<f32>,
    params: vec4<f32>, // x = ghost_desat (0..1), y = alpha_mul, z = is_unlit, w = highlight_mix (0..1)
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
    if (u.params.w > 0.01) {
        out.color = inp.color;
    } else {
        out.color = inp.color * u.tint;
    }
    out.clip_pos = u.view_proj * wp;
    return out;
}

@fragment
fn fs_main(inp: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    var base_rgb = inp.color.rgb;
    var out_a = inp.color.a * u.params.y;
    if (u.params.w > 0.01) {
        base_rgb = mix(base_rgb, u.tint.rgb, u.params.w);
        out_a = out_a * u.tint.a;
    }
    if (u.params.x > 0.01) {
        let luma = dot(base_rgb, vec3<f32>(0.299, 0.587, 0.114));
        base_rgb = mix(base_rgb, vec3<f32>(luma * 0.85), u.params.x);
    }

    if (u.params.z > 0.5) {
        return vec4<f32>(base_rgb, out_a);
    }

    let raw_n = normalize(inp.world_n);
    let n = select(-raw_n, raw_n, is_front);
    let l_key = normalize(u.light_dir.xyz);
    let l_fill = normalize(vec3<f32>(-0.65, -0.45, 0.62));
    let l_rim = normalize(vec3<f32>(0.1, -0.85, 0.45));
    let v = normalize(u.eye_pos.xyz - inp.world_pos);

    let ndl_key = max(dot(n, l_key), 0.0);
    let ndl_fill = max(dot(n, l_fill), 0.0) * 0.38;
    let hemi = 0.28 + 0.14 * (n.z * 0.5 + 0.5);

    let h = normalize(l_key + v);
    let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.34;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * max(dot(n, l_rim), 0.0) * 0.18;

    let emissive = select(vec3<f32>(0.0), u.tint.rgb * (u.params.w * 0.20), u.params.w > 0.01);
    let lit = base_rgb * (hemi + ndl_key * 0.78 + ndl_fill) + vec3<f32>(spec + rim) + emissive;
    return vec4<f32>(lit, out_a);
}
