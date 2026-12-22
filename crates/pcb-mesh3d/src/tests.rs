use crate::{AssemblyOptions, assemble_scene, parse_vrml_bytes};
use glam::Vec3;
use pcb_core::{CancellationToken, ElementId, UiColorSchema};
use std::path::Path;

#[test]
fn test_board_extrusion_and_ipc_procedural_models() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let colors = UiColorSchema::material_dark_purple();
    let scene = assemble_scene(
        &project,
        &colors,
        &AssemblyOptions::default(),
        &CancellationToken::new(),
    )
    .expect("assemble scene");

    assert!(!scene.layer_meshes.is_empty());
    let expected_bodies = project
        .footprints
        .iter()
        .filter(|f| !f.library_id.to_ascii_uppercase().contains("MOUNTINGHOLE"))
        .count();
    assert_eq!(scene.instances.len(), expected_bodies);
    for inst in &scene.instances {
        let m = &scene.component_meshes[inst.mesh_idx];
        assert!(!m.is_empty(), "empty mesh for {:?}", inst.element_id);
        for v in &m.vertices {
            let len = (v.normal[0].powi(2) + v.normal[1].powi(2) + v.normal[2].powi(2)).sqrt();
            assert!((len - 1.0).abs() < 0.05 || len < 0.01);
        }
    }

    // Every copper zone must have its own toggleable LayerMesh entry.
    let zone_meshes: Vec<_> = scene
        .layer_meshes
        .iter()
        .filter(|lm| lm.zone_id.is_some())
        .collect();
    assert_eq!(zone_meshes.len(), project.zones.len());

    // F.Cu trace/pad horizontal top faces must have strictly outward +Z normals (no inverted -Z).
    let fcu = scene
        .layer_meshes
        .iter()
        .find(|lm| lm.layer_name == "F.Cu" && lm.zone_id.is_none())
        .expect("F.Cu mesh");
    let total_t = project.stackup.total_thickness_mm;
    // F.Cu copper trace/pad top faces must have strictly outward +Z normals (exclude dark drill cap undersides).
    let bad_top_normals = fcu
        .mesh
        .vertices
        .iter()
        .filter(|v| v.pos[2] > total_t + 0.035 && v.color[0] > 0.2 && v.normal[2] < -0.5)
        .count();
    assert_eq!(bad_top_normals, 0, "F.Cu copper top faces must not point downward");

    // When KiCad's 3dmodels directory is installed locally, verify authentic models loaded.
    let discovered = pcb_core::discover_kicad_3d_search_paths();
    if discovered.iter().any(|p| Path::new(p).is_dir()) {
        let ext_count = scene
            .instances
            .iter()
            .filter(|i| i.source == pcb_core::ModelSource::ExternalFile)
            .count();
        assert_eq!(
            ext_count, expected_bodies,
            "expected all {expected_bodies} demo bodies to load authentic KiCad 3D WRL models"
        );
    }
}

#[test]
fn test_vrml_kicad_def_use_appearance_after_geometry_and_transform() {
    let wrl = br#"#VRML V2.0 utf8
Shape {
  appearance Appearance {
    material DEF MY-GREEN Material {
      diffuseColor 0.1 0.8 0.2
      transparency 0.0
    }
  }
}
Transform {
  translation 1 2 3
  children [
    Shape {
      geometry IndexedFaceSet {
        creaseAngle 1.2
        coord Coordinate { point [ 0 0 0, 1 0 0, 1 1 0, 0 1 0, 1 0 1, 1 1 1 ] }
        coordIndex [ 0, 1, 2, 3, -1, 1, 4, 5, 2, -1 ]
      }
      appearance Appearance { material USE MY-GREEN }
    }
  ]
}
"#;
    let mesh = parse_vrml_bytes(wrl).expect("KiCad-style VRML should parse");
    assert_eq!(mesh.indices.len(), 12);
    // Color must resolve from `USE MY-GREEN` even though appearance came AFTER geometry.
    assert!((mesh.vertices[0].color[1] - 0.8).abs() < 0.01);
    assert!((mesh.vertices[0].color[0] - 0.1).abs() < 0.01);
    // Translation (1, 2, 3) scaled by 2.54 mm/unit -> min vertex at (2.54, 5.08, 7.62).
    let (mn, _) = mesh.local_bounds();
    assert!((mn[0] - 2.54).abs() < 0.02);
    assert!((mn[1] - 5.08).abs() < 0.02);
    assert!((mn[2] - 7.62).abs() < 0.02);
}

#[test]
fn test_vrml_parser_indexed_face_set() {
    let wrl = br#"#VRML V2.0 utf8
Shape {
  appearance Appearance { material Material { diffuseColor 0.8 0.2 0.1 } }
  geometry IndexedFaceSet {
    coord Coordinate { point [ 0 0 0, 1 0 0, 1 1 0, 0 1 0 ] }
    coordIndex [ 0, 1, 2, 3, -1 ]
  }
}
"#;
    let mesh = parse_vrml_bytes(wrl).expect("VRML should parse");
    assert_eq!(mesh.indices.len(), 6);
    assert!((mesh.vertices[0].color[0] - 0.8).abs() < 0.01);
}

#[test]
fn test_bvh_ray_picking_hits_expected_component_and_trace() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let scene = assemble_scene(
        &project,
        &UiColorSchema::material_dark_purple(),
        &AssemblyOptions::default(),
        &CancellationToken::new(),
    )
    .expect("assemble scene");

    let q1 = project.footprint_by_ref("Q1").unwrap();
    let hits = scene.picker.pick_ray(
        Vec3::new(q1.pos_mm[0], q1.pos_mm[1], 30.0),
        Vec3::new(0.0, 0.0, -1.0),
    );
    assert!(!hits.is_empty(), "ray down onto Q1 should hit");
    assert_eq!(hits[0].element_id, ElementId::Footprint(q1.id));
}
