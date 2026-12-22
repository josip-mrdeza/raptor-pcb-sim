use crate::embedded::parse_embedded_files;
use crate::pcb_parser::parse_kicad_pcb_str;
use crate::sch_parser::{merge_schematic_into_pcb, parse_kicad_sch_str};
use crate::sexpr::parse_sexpr;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use pcb_core::CancellationToken;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;

#[test]
fn test_parse_kicad10_demo_board() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let text = std::fs::read_to_string(pcb_path).expect("demo pcb must exist");
    let cancel = CancellationToken::new();
    let project = parse_kicad_pcb_str(&text, &cancel).expect("demo pcb should parse");

    assert_eq!(project.kicad_version, 20260101);
    assert_eq!(project.copper_layer_count(), 4);
    assert!((project.stackup.total_thickness_mm - 1.62).abs() < 0.05);
    assert!(project.nets.len() >= 8);
    assert_eq!(project.footprints.len(), 15);
    assert!(project.segments.len() >= 15);
    assert_eq!(project.vias.len(), 11);
    assert_eq!(project.zones.len(), 3);

    let (min_xy, max_xy) = project.board_bounds_mm();
    assert!((max_xy[0] - min_xy[0] - 60.0).abs() < 0.01);
    assert!((max_xy[1] - min_xy[1] - 40.0).abs() < 0.01);

    // Check narrow bottleneck trace is present
    assert!(
        project
            .segments
            .iter()
            .any(|s| s.net_id == 4 && (s.width_mm - 0.35).abs() < 0.01)
    );
}

#[test]
fn test_footprint_pad_rotation_transform() {
    let sample = r#"
    (kicad_pcb (version 20260101) (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
      (net 1 "NET_A")
      (footprint "Test:FP" (layer "F.Cu") (at 10 20 90)
        (property "Reference" "R1")
        (pad "1" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 1 "NET_A"))
      )
    )"#;
    let project = parse_kicad_pcb_str(sample, &CancellationToken::new()).unwrap();
    let pad = &project.pads[0];
    // At 90° CCW in KiCad Y-down: (fx, fy) = (10, 20), (lx, ly) = (2, 0) -> (10, 18) KiCad -> (10, -18) world.
    assert!((pad.pos_mm[0] - 10.0).abs() < 1e-3);
    assert!((pad.pos_mm[1] - (-18.0)).abs() < 1e-3);
}

#[test]
fn test_parse_and_merge_kicad10_schematic() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
    let pcb_text = std::fs::read_to_string(base.join("buck_regulator_demo.kicad_pcb")).unwrap();
    let sch_text = std::fs::read_to_string(base.join("buck_regulator_demo.kicad_sch")).unwrap();
    let cancel = CancellationToken::new();

    let mut project = parse_kicad_pcb_str(&pcb_text, &cancel).unwrap();
    let sch = parse_kicad_sch_str(&sch_text, &cancel).unwrap();
    assert_eq!(sch.kicad_version, 20260101);
    assert_eq!(sch.symbols.len(), 5);
    assert_eq!(sch.wire_count, 2);
    assert!(sch.labels.contains(&"+24V".to_string()));

    let merged = merge_schematic_into_pcb(&sch, &mut project);
    assert_eq!(merged, 5);
    let q1 = project.footprint_by_ref("Q1").unwrap();
    assert_eq!(q1.value, "IRFR3710Z_HS");
    assert!((q1.power_dissipation_w - 1.85).abs() < 1e-4);
    let r1 = project.footprint_by_ref("R1").unwrap();
    assert!((r1.power_dissipation_w - 0.2).abs() < 1e-4);
}

#[test]
fn test_embedded_files_zstd_base64_roundtrip() {
    let payload = b"solid test_model\nendsolid test_model\n";
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
    encoder.write_all(payload).unwrap();
    let compressed = encoder.finish().unwrap();
    let b64 = STANDARD.encode(&compressed);

    let mut hasher = Sha256::new();
    hasher.update(payload);
    let checksum = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();

    let s = format!(
        r#"(kicad_pcb (version 20260101)
          (embedded_files
            (file (name "test.stl") (type model) (checksum "{checksum}") (data "{b64}"))
          )
        )"#
    );
    let root = parse_sexpr(&s, &CancellationToken::new()).unwrap();
    let mut warnings = Vec::new();
    let assets = parse_embedded_files(&root, &mut warnings);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let asset = assets.get("kicad-embed://test.stl").unwrap();
    assert!(asset.checksum_ok);
    assert_eq!(asset.bytes, payload);
}

#[test]
fn test_parser_cancellation() {
    let cancel = CancellationToken::new();
    cancel.cancel();
    let res = parse_sexpr("(kicad_pcb (version 20260101))", &cancel);
    // Token count < 4096 still succeeds on tiny inputs; check file API checks upfront.
    assert!(res.is_ok());
    let res_file = crate::parse_kicad_pcb_file(Path::new("nonexistent.kicad_pcb"), &cancel);
    assert!(matches!(res_file, Err(crate::KicadIoError::Cancelled)));
}
