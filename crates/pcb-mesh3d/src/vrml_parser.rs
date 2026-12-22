use crate::types::{MeshData, Vertex};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;

/// Lightweight VRML 2.0 (`.wrl`) parser tailored to KiCad 3D model libraries.
/// Applies KiCad's standard VRML unit conversion (`1 unit = 2.54 mm`).
pub fn parse_vrml_bytes(data: &[u8]) -> Result<MeshData, String> {
    let text = std::str::from_utf8(data).map_err(|e| format!("invalid UTF-8 in VRML: {e}"))?;
    let mut mesh = MeshData::default();
    let mut materials: HashMap<String, [f32; 4]> = HashMap::new();
    let mut cur_color = [0.65f32, 0.65, 0.68, 1.0];
    let scale = 2.54f32;

    // Extract DEF <name> Material { diffuseColor r g b }
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut cur_transform = Mat4::from_scale(Vec3::splat(scale));

    while i < bytes.len() {
        let rest = &text[i..];
        if rest.starts_with('#') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if let Some(stripped) = rest.strip_prefix("translation ") {
            let nums = read_floats(stripped, 3);
            if nums.len() == 3 {
                cur_transform = Mat4::from_translation(Vec3::new(
                    nums[0] * scale,
                    nums[1] * scale,
                    nums[2] * scale,
                )) * Mat4::from_scale(Vec3::splat(scale));
            }
            i += 12;
            continue;
        }
        if let Some(stripped) = rest.strip_prefix("rotation ") {
            let nums = read_floats(stripped, 4);
            if nums.len() == 4 {
                let axis = Vec3::new(nums[0], nums[1], nums[2]).normalize_or_zero();
                if axis.length_squared() > 0.5 {
                    let q = Quat::from_axis_angle(axis, nums[3]);
                    cur_transform *= Mat4::from_quat(q);
                }
            }
            i += 9;
            continue;
        }
        if let Some(stripped) = rest.strip_prefix("diffuseColor") {
            let nums = read_floats(stripped, 3);
            if nums.len() == 3 {
                cur_color = [
                    nums[0].clamp(0.0, 1.0),
                    nums[1].clamp(0.0, 1.0),
                    nums[2].clamp(0.0, 1.0),
                    1.0,
                ];
                materials.insert("last".into(), cur_color);
            }
            i += 12;
            continue;
        }
        if rest.starts_with("IndexedFaceSet")
            && let Some(block_start) = rest.find('{')
        {
            let sub = &rest[block_start + 1..];
            let block = take_balanced_braces(sub);
            parse_ifs(block, cur_transform, cur_color, &mut mesh);
            i += block_start + 1 + block.len();
            continue;
        }
        i += 1;
    }

    if mesh.is_empty() {
        return Err("VRML file contained no IndexedFaceSet triangles".to_string());
    }
    Ok(mesh)
}

fn parse_ifs(block: &str, xform: Mat4, color: [f32; 4], out: &mut MeshData) {
    let mut coords: Vec<Vec3> = Vec::new();
    if let Some(pos) = block.find("point")
        && let Some(open) = block[pos..].find('[')
        && let Some(close) = block[pos + open + 1..].find(']')
    {
        let after = &block[pos + open + 1..];
        let nums = read_all_floats(&after[..close]);
        for c in nums.as_chunks::<3>().0 {
            coords.push(xform.transform_point3(Vec3::new(c[0], c[1], c[2])));
        }
    }

    let mut indices_raw: Vec<i32> = Vec::new();
    if let Some(pos) = block.find("coordIndex")
        && let Some(open) = block[pos..].find('[')
        && let Some(close) = block[pos + open + 1..].find(']')
    {
        let after = &block[pos + open + 1..];
        for tok in after[..close].split(|c: char| c.is_ascii_whitespace() || c == ',') {
            if let Ok(v) = tok.parse::<i32>() {
                indices_raw.push(v);
            }
        }
    }

    // Fan-triangulate each `-1`-terminated polygon face.
    let mut face: Vec<usize> = Vec::new();
    for idx in indices_raw {
        if idx < 0 {
            if face.len() >= 3 {
                let p0 = face[0];
                for w in face[1..].windows(2) {
                    let (p1, p2) = (w[0], w[1]);
                    if let (Some(&a), Some(&b), Some(&c)) =
                        (coords.get(p0), coords.get(p1), coords.get(p2))
                    {
                        let n: [f32; 3] = (b - a).cross(c - a).normalize_or_zero().to_array();
                        let base = out.vertices.len() as u32;
                        out.vertices.push(Vertex::new(a.to_array(), n, color));
                        out.vertices.push(Vertex::new(b.to_array(), n, color));
                        out.vertices.push(Vertex::new(c.to_array(), n, color));
                        out.indices.extend_from_slice(&[base, base + 1, base + 2]);
                    }
                }
            }
            face.clear();
        } else {
            face.push(idx as usize);
        }
    }
}

fn take_balanced_braces(s: &str) -> &str {
    let mut depth = 1usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return &s[..idx];
                }
            }
            _ => {}
        }
    }
    s
}

fn read_floats(s: &str, count: usize) -> Vec<f32> {
    s.split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .take(count)
        .filter_map(|t| t.parse::<f32>().ok())
        .collect()
}

fn read_all_floats(s: &str) -> Vec<f32> {
    s.split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse::<f32>().ok())
        .collect()
}
