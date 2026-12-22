use crate::board_builder::build_board_meshes;
use crate::picking::BvhPicker;
use crate::procedural_ipc::generate_ipc_package_mesh;
use crate::types::{AssembledScene, MeshData, ModelInstance, Vertex};
use crate::vrml_parser::parse_vrml_bytes;
use glam::{EulerRot, Mat4, Quat, Vec3};
use pcb_core::{
    CancellationToken, CancelledError, ElementId, Footprint, ModelSource, PcbProject, UiColorSchema,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct AssemblyOptions {
    pub search_paths: Vec<String>,
    pub step_converter_cmd: Option<String>,
}

/// Runs the parallel, cancellable 3-tier PCB 3D assembly pipeline:
/// 1. Embedded (`kicad-embed://`) or local `.wrl` / `.glb` / `.gltf` / `.obj` / `.stl`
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

    // Resolve each footprint's mesh in parallel (with cancellation checks).
    let resolved: Result<Vec<(FootprintMeshResolved, u32)>, CancelledError> = project
        .footprints
        .par_iter()
        .map(|fp| {
            cancel.check()?;
            let res = resolve_footprint_mesh(fp, project, options);
            Ok((res, fp.id))
        })
        .collect();
    let resolved = resolved?;

    let mut component_meshes: Vec<MeshData> = Vec::new();
    let mut mesh_cache: HashMap<String, usize> = HashMap::new();
    let mut instances: Vec<ModelInstance> = Vec::with_capacity(resolved.len());

    for (res, fp_id) in resolved {
        let Some(fp) = project.footprints.iter().find(|f| f.id == fp_id) else {
            continue;
        };
        // Skip solid body instances for mounting holes (already cut through the substrate).
        if res.mesh.is_empty() {
            continue;
        }
        let mesh_idx = if let Some(&idx) = mesh_cache.get(&res.cache_key) {
            idx
        } else {
            let idx = component_meshes.len();
            component_meshes.push(res.mesh);
            mesh_cache.insert(res.cache_key, idx);
            idx
        };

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
        let (lmin, lmax) = component_meshes[mesh_idx].local_bounds();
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

    let picker = BvhPicker::build(pick_bounds.clone());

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

struct FootprintMeshResolved {
    cache_key: String,
    mesh: MeshData,
    source: ModelSource,
    extra_local_xform: Mat4,
}

fn resolve_footprint_mesh(
    fp: &Footprint,
    project: &PcbProject,
    options: &AssemblyOptions,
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
            mesh: MeshData::default(),
            source: ModelSource::ProceduralIpc,
            extra_local_xform: Mat4::IDENTITY,
        };
    }

    // Tier 1: Try embedded_files (`kicad-embed://`) or local library files.
    for mref in &fp.model_refs {
        let extra = Mat4::from_translation(Vec3::from_array(mref.offset_mm))
            * Mat4::from_quat(Quat::from_euler(
                EulerRot::XYZ,
                mref.rotate_deg[0].to_radians(),
                mref.rotate_deg[1].to_radians(),
                mref.rotate_deg[2].to_radians(),
            ))
            * Mat4::from_scale(Vec3::from_array(mref.scale));

        if let Some(asset) = project.embedded_assets.get(&mref.path)
            && let Ok(mesh) = load_mesh_from_bytes(&asset.name, &asset.bytes)
        {
            return FootprintMeshResolved {
                cache_key: format!("embed:{}", asset.name),
                mesh,
                source: ModelSource::Embedded,
                extra_local_xform: extra,
            };
        }

        if let Some(disk_path) = find_model_file_on_disk(&mref.path, project, options)
            && let Ok(bytes) = fs::read(&disk_path)
            && let Ok(mesh) = load_mesh_from_bytes(&disk_path.to_string_lossy(), &bytes)
        {
            return FootprintMeshResolved {
                cache_key: format!("file:{}", disk_path.display()),
                mesh,
                source: ModelSource::ExternalFile,
                extra_local_xform: extra,
            };
        }
    }

    // Tier 2/3: Parametric IPC-7351 procedural 3D package (or courtyard proxy).
    let (mesh, source) = generate_ipc_package_mesh(fp);
    FootprintMeshResolved {
        cache_key: format!("ipc:{}:{}", fp.library_id, fp.reference.chars().next().unwrap_or('X')),
        mesh,
        source,
        extra_local_xform: Mat4::IDENTITY,
    }
}

fn find_model_file_on_disk(
    raw_ref: &str,
    project: &PcbProject,
    options: &AssemblyOptions,
) -> Option<PathBuf> {
    let candidates = expand_model_candidates(raw_ref, project, options);
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
        // For `.step`/`.stp` refs, prefer sibling `.wrl`/`.glb`/`.obj`/`.stl` (KiCad ships both).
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

fn expand_model_candidates(
    raw_ref: &str,
    project: &PcbProject,
    options: &AssemblyOptions,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let stripped = raw_ref
        .replace("${KICAD10_3DMODEL_DIR}/", "")
        .replace("${KICAD9_3DMODEL_DIR}/", "")
        .replace("${KICAD8_3DMODEL_DIR}/", "")
        .replace("${KICAD7_3DMODEL_DIR}/", "")
        .replace("${KIPRJMOD}/", "");

    let p = Path::new(raw_ref);
    if p.is_absolute() {
        out.push(p.to_path_buf());
    }
    if let Some(base) = project.source_pcb_path.as_ref().and_then(|f| f.parent()) {
        out.push(base.join(&stripped));
    }
    for dir in &options.search_paths {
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
            mesh.push_tri([v0[0], v0[1], v0[2]], [v1[0], v1[1], v1[2]], [v2[0], v2[1], v2[2]], color);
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
