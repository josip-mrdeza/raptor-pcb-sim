use crate::board_builder::build_board_meshes;
use crate::picking::{BvhPicker, ZonePickShape};
use crate::procedural_ipc::generate_ipc_package_mesh;
use crate::types::{AssembledScene, MeshData, ModelInstance, Vertex};
use crate::vrml_parser::parse_vrml_bytes;
use glam::{EulerRot, Mat4, Quat, Vec3};
use pcb_core::{
    CancellationToken, CancelledError, ElementId, Footprint, ModelRef, ModelSource, PcbProject,
    UiColorSchema, discover_kicad_3d_search_paths,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

type DiskMeshCacheEntry = (u64, u64, Arc<MeshData>);

/// Process-wide 3D model cache keyed by `(disk_path, mtime_secs_nanos, file_len)`.
/// Prevents re-reading and re-parsing identical KiCad `.wrl`/`.glb`/`.obj`/`.stl` files
/// across repeated footprints on a board, `Rebuild 3D`, and reopening boards.
fn disk_model_cache() -> &'static RwLock<HashMap<PathBuf, DiskMeshCacheEntry>> {
    static CACHE: OnceLock<RwLock<HashMap<PathBuf, DiskMeshCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn load_disk_mesh_cached(disk_path: &Path) -> Option<Arc<MeshData>> {
    let meta = fs::metadata(disk_path).ok()?;
    let len = meta.len();
    let mtime_key = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs().wrapping_mul(1_000_000_000).wrapping_add(d.subsec_nanos() as u64))
        .unwrap_or(0);

    if let Ok(guard) = disk_model_cache().read()
        && let Some((cached_mtime, cached_len, mesh)) = guard.get(disk_path)
        && *cached_mtime == mtime_key
        && *cached_len == len
    {
        return Some(Arc::clone(mesh));
    }

    let bytes = fs::read(disk_path).ok()?;
    let mesh = Arc::new(load_mesh_from_bytes(&disk_path.to_string_lossy(), &bytes).ok()?);
    if let Ok(mut guard) = disk_model_cache().write() {
        if guard.len() >= 512 {
            guard.clear();
        }
        guard.insert(disk_path.to_path_buf(), (mtime_key, len, Arc::clone(&mesh)));
    }
    Some(mesh)
}

#[derive(Debug, Clone, Default)]
pub struct AssemblyOptions {
    pub search_paths: Vec<String>,
    pub step_converter_cmd: Option<String>,
}

/// Runs the parallel, cancellable 3-tier PCB 3D assembly pipeline:
/// 1. Embedded (`kicad-embed://`), explicit KiCad model refs, or auto-resolved official KiCad `.3dshapes`
///    (`.wrl` / `.glb` / `.gltf` / `.obj` / `.stl`)
/// 2. Parametric IPC-7351 procedural 3D generator
/// 3. Courtyard proxy fallback
pub fn assemble_scene(
    project: &PcbProject,
    colors: &UiColorSchema,
    options: &AssemblyOptions,
    cancel: &CancellationToken,
) -> Result<AssembledScene, CancelledError> {
    cancel.check()?;
    let (layer_meshes, mut pick_bounds) = build_board_meshes(project, colors, cancel)?;
    let (board_min_mm, board_max_mm) = project.board_bounds_mm();
    let total_t = project.stackup.total_thickness_mm.max(0.4);

    // Combine user-configured search paths with auto-discovered KiCad 3D libraries (deduplicated).
    let effective_paths = build_effective_search_paths(&options.search_paths);

    // Pre-deduplicate footprints by identical 3D model signature BEFORE parallel parsing,
    // so e.g. 40 identical 0805 resistors only resolve/parse their VRML/IPC mesh once.
    let mut group_map: HashMap<String, Vec<usize>> = HashMap::new();
    let mut representatives: Vec<(String, usize)> = Vec::new();
    for (idx, fp) in project.footprints.iter().enumerate() {
        let model_sig = fp
            .model_refs
            .first()
            .map(|m| {
                format!(
                    "{}:{:.3},{:.3},{:.3}:{:.2},{:.2},{:.2}:{:.3},{:.3},{:.3}",
                    m.path,
                    m.offset_mm[0],
                    m.offset_mm[1],
                    m.offset_mm[2],
                    m.rotate_deg[0],
                    m.rotate_deg[1],
                    m.rotate_deg[2],
                    m.scale[0],
                    m.scale[1],
                    m.scale[2]
                )
            })
            .unwrap_or_default();
        let ref_prefix = fp.reference.chars().next().unwrap_or('X');
        let group_key = format!("{}|{}|{}", fp.library_id, model_sig, ref_prefix);
        let entry = group_map.entry(group_key.clone()).or_default();
        if entry.is_empty() {
            representatives.push((group_key, idx));
        }
        entry.push(idx);
    }

    // Resolve each unique footprint group in parallel (with cancellation checks).
    let resolved_groups: Result<Vec<(String, FootprintMeshResolved)>, CancelledError> =
        representatives
            .par_iter()
            .map(|(gkey, fp_idx)| {
                cancel.check()?;
                let fp = &project.footprints[*fp_idx];
                let res = resolve_footprint_mesh(fp, project, &effective_paths);
                Ok((gkey.clone(), res))
            })
            .collect();
    let resolved_groups = resolved_groups?;

    let mut component_meshes: Vec<MeshData> = Vec::new();
    let mut mesh_cache: HashMap<String, usize> = HashMap::new();
    let mut instances: Vec<ModelInstance> = Vec::with_capacity(project.footprints.len());

    for (gkey, res) in resolved_groups {
        // Skip solid body instances for mounting holes (already cut through the substrate).
        if res.mesh.is_empty() {
            continue;
        }
        let mesh_idx = if let Some(&idx) = mesh_cache.get(&res.cache_key) {
            idx
        } else {
            let idx = component_meshes.len();
            component_meshes.push((*res.mesh).clone());
            mesh_cache.insert(res.cache_key, idx);
            idx
        };

        let (lmin, lmax) = component_meshes[mesh_idx].local_bounds();
        let Some(fp_indices) = group_map.get(&gkey) else {
            continue;
        };
        for &fp_idx in fp_indices {
            let fp = &project.footprints[fp_idx];
            let is_bottom = fp.layer_name == "B.Cu";
            // Mount flush on top of outer solder pads (pads top at total_t + 0.048 / bottom at -0.048).
            let z_mount = if is_bottom { -0.049 } else { total_t + 0.049 };
            let flip = if is_bottom {
                Quat::from_rotation_x(std::f32::consts::PI)
            } else {
                Quat::IDENTITY
            };
            let rot_z = Quat::from_rotation_z(fp.rotation_deg.to_radians());
            let transform = Mat4::from_translation(Vec3::new(fp.pos_mm[0], fp.pos_mm[1], z_mount))
                * Mat4::from_quat(rot_z * flip)
                * res.extra_local_xform;

            // Compute world-space AABB for BVH ray picking.
            let mut wmin = Vec3::splat(f32::INFINITY);
            let mut wmax = Vec3::splat(f32::NEG_INFINITY);
            for sx in [lmin[0], lmax[0]] {
                for sy in [lmin[1], lmax[1]] {
                    for sz in [lmin[2], lmax[2]] {
                        let wp = transform.transform_point3(Vec3::new(sx, sy, sz));
                        wmin = wmin.min(wp);
                        wmax = wmax.max(wp);
                    }
                }
            }
            if wmin.is_finite() {
                pick_bounds.push((ElementId::Footprint(fp.id), wmin.to_array(), wmax.to_array()));
            }

            instances.push(ModelInstance {
                mesh_idx,
                transform,
                element_id: ElementId::Footprint(fp.id),
                tint: [1.0, 1.0, 1.0, 1.0],
                layer_name: fp.layer_name.clone(),
                net_id: 0,
                source: res.source,
            });
        }
    }

    let mut zone_shapes: HashMap<u32, ZonePickShape> = HashMap::new();
    for zone in &project.zones {
        if zone.is_keepout {
            continue;
        }
        let polygons = if !zone.filled_polygons.is_empty() {
            zone.filled_polygons.clone()
        } else if zone.outline.len() >= 3 {
            vec![zone.outline.clone()]
        } else {
            continue;
        };
        zone_shapes.insert(
            zone.id,
            ZonePickShape {
                polygons,
                area_mm2: zone.area_mm2(),
            },
        );
    }

    let picker = BvhPicker::build_with_zones(pick_bounds.clone(), zone_shapes);

    Ok(AssembledScene {
        layer_meshes,
        component_meshes,
        instances,
        element_bounds: pick_bounds,
        picker,
        board_min_mm,
        board_max_mm,
        board_thickness_mm: total_t,
    })
}

fn build_effective_search_paths(user_paths: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for p in user_paths.iter().chain(discover_kicad_3d_search_paths().iter()) {
        let trimmed = p.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_ascii_lowercase().replace('\\', "/");
        if seen.insert(key) {
            out.push(trimmed.to_string());
        }
    }
    out
}

struct FootprintMeshResolved {
    cache_key: String,
    mesh: Arc<MeshData>,
    source: ModelSource,
    extra_local_xform: Mat4,
}

fn model_ref_matrix(mref: &ModelRef) -> Mat4 {
    // KiCad applies rotation as Rz(-rz) * Ry(-ry) * Rx(-rx) on top of scale, then offset.
    Mat4::from_translation(Vec3::from_array(mref.offset_mm))
        * Mat4::from_quat(Quat::from_euler(
            EulerRot::ZYX,
            (-mref.rotate_deg[2]).to_radians(),
            (-mref.rotate_deg[1]).to_radians(),
            (-mref.rotate_deg[0]).to_radians(),
        ))
        * Mat4::from_scale(Vec3::from_array(mref.scale))
}

fn resolve_footprint_mesh(
    fp: &Footprint,
    project: &PcbProject,
    search_paths: &[String],
) -> FootprintMeshResolved {
    // Mounting holes are cut directly through the FR-4 substrate; no solid cylinder body.
    let lib_up = fp.library_id.to_ascii_uppercase();
    if lib_up.contains("MOUNTINGHOLE")
        || (!fp.pad_ids.is_empty()
            && fp.pad_ids.iter().all(|pid| {
                project
                    .pads
                    .iter()
                    .find(|p| p.id == *pid)
                    .is_some_and(|p| p.kind == pcb_core::PadKind::NpThruHole)
            }))
    {
        return FootprintMeshResolved {
            cache_key: "hole:empty".to_string(),
            mesh: Arc::new(MeshData::default()),
            source: ModelSource::ProceduralIpc,
            extra_local_xform: Mat4::IDENTITY,
        };
    }

    // Tier 1a: Explicit embedded_files (`kicad-embed://`) or local library refs on footprint.
    for mref in &fp.model_refs {
        let extra = model_ref_matrix(mref);

        if let Some(asset) = project.embedded_assets.get(&mref.path)
            && let Ok(mesh) = load_mesh_from_bytes(&asset.name, &asset.bytes)
        {
            return FootprintMeshResolved {
                cache_key: format!("embed:{}", asset.name),
                mesh: Arc::new(mesh),
                source: ModelSource::Embedded,
                extra_local_xform: extra,
            };
        }

        if let Some(disk_path) = find_model_file_on_disk(&mref.path, project, search_paths)
            && let Some(mesh) = load_disk_mesh_cached(&disk_path)
        {
            return FootprintMeshResolved {
                cache_key: format!("file:{}", disk_path.display()),
                mesh,
                source: ModelSource::ExternalFile,
                extra_local_xform: extra,
            };
        }
    }

    // Tier 1b: Auto-resolve authentic KiCad library 3D model from `library_id` ("Lib:Footprint").
    if let Some((lib, fp_name)) = fp.library_id.split_once(':') {
        let lib = lib.trim();
        let fp_name = fp_name.trim();
        if !lib.is_empty() && !fp_name.is_empty() {
            // 1. Exact `<3dmodels>/<Lib>.3dshapes/<Footprint>.{wrl,glb,gltf,obj,stl}`
            for dir in search_paths {
                let shape_dir = Path::new(dir).join(format!("{lib}.3dshapes"));
                if shape_dir.is_dir() {
                    for ext in ["wrl", "glb", "gltf", "obj", "stl"] {
                        let cand = shape_dir.join(format!("{fp_name}.{ext}"));
                        if cand.is_file()
                            && let Some(mesh) = load_disk_mesh_cached(&cand)
                        {
                            return FootprintMeshResolved {
                                cache_key: format!("file:{}", cand.display()),
                                mesh,
                                source: ModelSource::ExternalFile,
                                extra_local_xform: Mat4::IDENTITY,
                            };
                        }
                    }
                }
            }

            // 2. Sibling `<3dmodels>/../footprints/<Lib>.pretty/<Footprint>.kicad_mod` -> parse its `(model ...)` ref
            for dir in search_paths {
                if let Some(share_kicad) = Path::new(dir).parent() {
                    let kmod = share_kicad
                        .join("footprints")
                        .join(format!("{lib}.pretty"))
                        .join(format!("{fp_name}.kicad_mod"));
                    if kmod.is_file()
                        && let Ok(text) = fs::read_to_string(&kmod)
                        && let Some(mref) = extract_first_model_ref(&text)
                        && let Some(disk_path) =
                            find_model_file_on_disk(&mref.path, project, search_paths)
                        && let Some(mesh) = load_disk_mesh_cached(&disk_path)
                    {
                        return FootprintMeshResolved {
                            cache_key: format!("file:{}", disk_path.display()),
                            mesh,
                            source: ModelSource::ExternalFile,
                            extra_local_xform: model_ref_matrix(&mref),
                        };
                    }
                }
            }

            // 3. Fuzzy prefix match in `<3dmodels>/<Lib>.3dshapes/` (e.g. `QFN-16-1EP_4x4mm_P0.65mm` or `CP_Elec_8x10.2`)
            for dir in search_paths {
                let shape_dir = Path::new(dir).join(format!("{lib}.3dshapes"));
                if !shape_dir.is_dir() {
                    continue;
                }
                if let Some(disk_path) = find_fuzzy_shape_in_dir(&shape_dir, fp_name)
                    && let Some(mesh) = load_disk_mesh_cached(&disk_path)
                {
                    return FootprintMeshResolved {
                        cache_key: format!("file:{}", disk_path.display()),
                        mesh,
                        source: ModelSource::ExternalFile,
                        extra_local_xform: Mat4::IDENTITY,
                    };
                }
            }
        }
    }

    // Tier 2/3: Parametric IPC-7351 procedural 3D package (or courtyard proxy).
    let (mesh, source) = generate_ipc_package_mesh(fp);
    FootprintMeshResolved {
        cache_key: format!(
            "ipc:{}:{}",
            fp.library_id,
            fp.reference.chars().next().unwrap_or('X')
        ),
        mesh: Arc::new(mesh),
        source,
        extra_local_xform: Mat4::IDENTITY,
    }
}

fn find_fuzzy_shape_in_dir(shape_dir: &Path, fp_name: &str) -> Option<PathBuf> {
    let target_lo = fp_name.to_ascii_lowercase();
    let trimmed_base = target_lo
        .rsplit_once('.')
        .map(|(a, _)| a.to_string())
        .unwrap_or_else(|| target_lo.clone());

    let mut best: Option<(usize, PathBuf)> = None;
    let Ok(entries) = fs::read_dir(shape_dir) else {
        return None;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "wrl" | "glb" | "gltf" | "obj" | "stl") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let score = if stem == target_lo {
            1000
        } else if stem.starts_with(&target_lo) {
            500usize.saturating_sub(stem.len().saturating_sub(target_lo.len()))
        } else if target_lo.starts_with(&stem) && stem.len() >= 6 {
            350usize.saturating_sub(target_lo.len().saturating_sub(stem.len()))
        } else if trimmed_base.len() >= 8 && stem.starts_with(&trimmed_base) {
            250usize.saturating_sub(stem.len().saturating_sub(trimmed_base.len()))
        } else {
            continue;
        };
        let bonus = if ext == "wrl" { 20 } else { 0 };
        let total = score + bonus;
        if best.as_ref().is_none_or(|(b, _)| total > *b) {
            best = Some((total, path));
        }
    }
    best.map(|(_, p)| p)
}

fn extract_first_model_ref(kicad_mod: &str) -> Option<ModelRef> {
    let idx = kicad_mod.find("(model ")?;
    let rest = &kicad_mod[idx + 7..];
    let q_start = rest.find('"')?;
    let after_q = &rest[q_start + 1..];
    let q_end = after_q.find('"')?;
    let path = after_q[..q_end].to_string();
    let tail = &after_q[q_end + 1..];

    let parse_xyz = |tag: &str, default: [f32; 3]| -> [f32; 3] {
        let needle = format!("({tag}");
        let Some(ti) = tail.find(&needle) else {
            return default;
        };
        let sub = &tail[ti..];
        let Some(xi) = sub.find("(xyz ") else {
            return default;
        };
        let vals_str = &sub[xi + 5..];
        let end = vals_str.find(')').unwrap_or(vals_str.len());
        let nums: Vec<f32> = vals_str[..end]
            .split_whitespace()
            .filter_map(|t| t.parse::<f32>().ok())
            .collect();
        if nums.len() >= 3 {
            [nums[0], nums[1], nums[2]]
        } else {
            default
        }
    };

    Some(ModelRef {
        path,
        offset_mm: parse_xyz("offset", [0.0, 0.0, 0.0]),
        scale: parse_xyz("scale", [1.0, 1.0, 1.0]),
        rotate_deg: parse_xyz("rotate", [0.0, 0.0, 0.0]),
    })
}

fn find_model_file_on_disk(
    raw_ref: &str,
    project: &PcbProject,
    search_paths: &[String],
) -> Option<PathBuf> {
    let candidates = expand_model_candidates(raw_ref, project, search_paths);
    for c in candidates {
        if c.is_file() {
            let ext = c
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext != "step" && ext != "stp" {
                return Some(c);
            }
        }
        // For `.step`/`.stp` refs, prefer sibling `.wrl`/`.glb`/`.gltf`/`.obj`/`.stl` (KiCad ships both).
        let ext = c
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "step" || ext == "stp" {
            for alt in ["wrl", "glb", "gltf", "obj", "stl"] {
                let alt_path = c.with_extension(alt);
                if alt_path.is_file() {
                    return Some(alt_path);
                }
            }
        }
    }
    None
}

fn expand_kicad_vars(raw_ref: &str) -> String {
    let mut s = raw_ref.to_string();
    for prefix in [
        "${KICAD10_3DMODEL_DIR}/",
        "${KICAD9_3DMODEL_DIR}/",
        "${KICAD8_3DMODEL_DIR}/",
        "${KICAD7_3DMODEL_DIR}/",
        "${KICAD6_3DMODEL_DIR}/",
        "${KICAD_3DMODEL_DIR}/",
        "${KISYS3DMOD}/",
        "${KIPRJMOD}/",
        "${KICAD10_3DMODEL_DIR}\\",
        "${KICAD9_3DMODEL_DIR}\\",
        "${KICAD8_3DMODEL_DIR}\\",
        "${KICAD7_3DMODEL_DIR}\\",
        "${KICAD6_3DMODEL_DIR}\\",
        "${KICAD_3DMODEL_DIR}\\",
        "${KISYS3DMOD}\\",
        "${KIPRJMOD}\\",
    ] {
        s = s.replace(prefix, "");
    }
    // Expand any remaining `${ENV_VAR}` if set in process environment.
    while let Some(start) = s.find("${") {
        let Some(rel_end) = s[start + 2..].find('}') else {
            break;
        };
        let end = start + 2 + rel_end;
        let var_name = &s[start + 2..end];
        if let Ok(val) = std::env::var(var_name) {
            s.replace_range(start..=end, &val);
        } else {
            break;
        }
    }
    s
}

fn expand_model_candidates(
    raw_ref: &str,
    project: &PcbProject,
    search_paths: &[String],
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let stripped = expand_kicad_vars(raw_ref);

    let p = Path::new(&stripped);
    if p.is_absolute() {
        out.push(p.to_path_buf());
    }
    let raw_p = Path::new(raw_ref);
    if raw_p.is_absolute() && raw_p != p {
        out.push(raw_p.to_path_buf());
    }
    if let Some(base) = project.source_pcb_path.as_ref().and_then(|f| f.parent()) {
        out.push(base.join(&stripped));
    }
    for dir in search_paths {
        out.push(Path::new(dir).join(&stripped));
    }
    out
}

fn load_mesh_from_bytes(name: &str, bytes: &[u8]) -> Result<MeshData, String> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".wrl") {
        return parse_vrml_bytes(bytes);
    }
    if lower.ends_with(".stl") {
        let mut cursor = std::io::Cursor::new(bytes);
        let stl = stl_io::read_stl(&mut cursor).map_err(|e| format!("STL error: {e}"))?;
        let mut mesh = MeshData::default();
        let color = [0.72, 0.74, 0.78, 1.0];
        for face in stl.faces {
            let v0 = stl.vertices[face.vertices[0]];
            let v1 = stl.vertices[face.vertices[1]];
            let v2 = stl.vertices[face.vertices[2]];
            mesh.push_tri(
                [v0[0], v0[1], v0[2]],
                [v1[0], v1[1], v1[2]],
                [v2[0], v2[1], v2[2]],
                color,
            );
        }
        return Ok(mesh);
    }
    if lower.ends_with(".obj") {
        let mut cursor = std::io::Cursor::new(bytes);
        let (models, _) = tobj::load_obj_buf(
            &mut cursor,
            &tobj::LoadOptions {
                triangulate: true,
                single_index: true,
                ..Default::default()
            },
            |_| Ok((Vec::new(), Default::default())),
        )
        .map_err(|e| format!("OBJ error: {e}"))?;
        let mut mesh = MeshData::default();
        let color = [0.72, 0.74, 0.78, 1.0];
        for m in models {
            let pos = &m.mesh.positions;
            let idx = &m.mesh.indices;
            for t in idx.as_chunks::<3>().0 {
                let g = |i: u32| -> [f32; 3] {
                    let b = i as usize * 3;
                    [pos[b], pos[b + 1], pos[b + 2]]
                };
                mesh.push_tri(g(t[0]), g(t[1]), g(t[2]), color);
            }
        }
        return Ok(mesh);
    }
    if lower.ends_with(".glb") || lower.ends_with(".gltf") {
        let (doc, buffers, _) = gltf::import_slice(bytes).map_err(|e| format!("glTF error: {e}"))?;
        let mut mesh = MeshData::default();
        for gmesh in doc.meshes() {
            for prim in gmesh.primitives() {
                let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
                let mat_col = prim.material().pbr_metallic_roughness().base_color_factor();
                if let Some(positions) = reader.read_positions() {
                    let pts: Vec<[f32; 3]> = positions.collect();
                    let norms: Vec<[f32; 3]> = reader
                        .read_normals()
                        .map(|n| n.collect())
                        .unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; pts.len()]);
                    let base = mesh.vertices.len() as u32;
                    for (p, n) in pts.iter().zip(norms.iter()) {
                        mesh.vertices.push(Vertex::new(*p, *n, mat_col));
                    }
                    if let Some(inds) = reader.read_indices() {
                        mesh.indices.extend(inds.into_u32().map(|i| i + base));
                    }
                }
            }
        }
        return Ok(mesh);
    }
    Err(format!("unsupported 3D model format '{name}'"))
}
