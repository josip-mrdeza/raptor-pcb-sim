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

#[test]
fn test_parse_kicad10_string_nets_layer_order_and_bms_rails() {
    // KiCad 10 (version 20260206) omits top-level `(net <id> "<name>")`, uses string-only `(net "/Name")`
    // on pads/segments/vias/zones, and assigns non-monotonic copper layer IDs (`B.Cu = 2` < `In1.Cu = 4`).
    let src = r#"(kicad_pcb
      (version 20260206)
      (generator "pcbnew")
      (generator_version "10.0")
      (general (thickness 1.6))
      (layers
        (0 "F.Cu" signal)
        (4 "In1.Cu" signal)
        (6 "In2.Cu" signal)
        (2 "B.Cu" signal)
        (25 "Edge.Cuts" user)
      )
      (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts"))
      (footprint "Connector_AMASS:AMASS_XT60-M"
        (layer "F.Cu")
        (at 10 10)
        (property "Reference" "J1")
        (property "Value" "DC_IN_30V_10A")
        (pad "1" thru_hole circle (at 0 0) (size 4.5 4.5) (drill 2.5) (layers "*.Cu") (net "/+VIN_30V"))
        (pad "2" thru_hole circle (at 7 0) (size 4.5 4.5) (drill 2.5) (layers "*.Cu") (net "/GND"))
      )
      (footprint "Connector_AMASS:AMASS_XT60-M"
        (layer "F.Cu")
        (at 30 10)
        (property "Reference" "J2")
        (property "Value" "BATT_PACK_XT60")
        (pad "1" thru_hole circle (at 0 0) (size 4.5 4.5) (drill 2.5) (layers "*.Cu") (net "/+BATT"))
        (pad "2" thru_hole circle (at 7 0) (size 4.5 4.5) (drill 2.5) (layers "*.Cu") (net "/GND"))
      )
      (footprint "Connector_JST:JST_XH_5P"
        (layer "F.Cu")
        (at 20 20)
        (property "Reference" "J3")
        (property "Value" "BAL_JST_XH_5P")
        (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.9) (layers "*.Cu") (net "/+BATT"))
        (pad "2" thru_hole circle (at 2.5 0) (size 1.6 1.6) (drill 0.9) (layers "*.Cu") (net "/CELL3"))
        (pad "3" thru_hole circle (at 5.0 0) (size 1.6 1.6) (drill 0.9) (layers "*.Cu") (net "/CELL2"))
        (pad "4" thru_hole circle (at 7.5 0) (size 1.6 1.6) (drill 0.9) (layers "*.Cu") (net "/CELL1"))
        (pad "5" thru_hole circle (at 10.0 0) (size 1.6 1.6) (drill 0.9) (layers "*.Cu") (net "/GND"))
      )
      (footprint "Package_TO_SOT_SMD:TDSON-8-1"
        (layer "F.Cu")
        (at 10 20)
        (property "Reference" "Q1")
        (property "Value" "AON6411")
        (pad "5" smd rect (at 0 0) (size 4.0 4.0) (layers "F.Cu") (net "/+VIN_30V"))
        (pad "1" smd rect (at 0 5) (size 2.0 2.0) (layers "F.Cu") (net "/+VIN_PROT"))
      )
      (segment (start 10 10) (end 10 20) (width 2.0) (layer "F.Cu") (net "/+VIN_30V"))
      (via (at 17 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "/GND"))
      (zone
        (net "/GND")
        (layer "In1.Cu")
        (polygon (pts (xy 1 1) (xy 39 1) (xy 39 29) (xy 1 29)))
        (filled_polygon (layer "In1.Cu") (pts (xy 1 1) (xy 39 1) (xy 39 29) (xy 1 29)))
      )
    )"#;

    let proj = parse_kicad_pcb_str(src, &CancellationToken::new()).expect("parse KiCad 10");

    // 1. Copper layers must be in physical top-to-bottom order, NOT sorted by KiCad 10 ID (0, 2, 4, 6).
    let cu_names: Vec<&str> = proj
        .stackup
        .copper_layers()
        .iter()
        .map(|l| l.name.as_str())
        .collect();
    assert_eq!(cu_names, vec!["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]);

    // 2. All string-only nets must be interned with non-zero unique IDs and proper classifications.
    let gnd = proj.nets.iter().find(|n| n.name == "/GND").expect("/GND");
    let vin30 = proj
        .nets
        .iter()
        .find(|n| n.name == "/+VIN_30V")
        .expect("/+VIN_30V");
    let vin_prot = proj
        .nets
        .iter()
        .find(|n| n.name == "/+VIN_PROT")
        .expect("/+VIN_PROT");
    let batt = proj
        .nets
        .iter()
        .find(|n| n.name == "/+BATT")
        .expect("/+BATT");
    assert_ne!(gnd.id, 0);
    assert_ne!(vin30.id, 0);
    assert_ne!(gnd.id, vin30.id);
    assert_eq!(gnd.hint, pcb_core::NetClassHint::Ground);
    assert_eq!(vin30.hint, pcb_core::NetClassHint::Power);
    assert_eq!(batt.hint, pcb_core::NetClassHint::Power);
    assert_eq!(proj.zones[0].net_id, gnd.id);
    assert_eq!(proj.zones[0].net_name, "/GND");
    assert_eq!(proj.segments[0].net_id, vin30.id);
    assert_eq!(proj.vias[0].net_id, gnd.id);

    // 3. Context-aware BMS rail voltage inference: +VIN_PROT inherits 30 V, 4S +BATT infers 16.8 V.
    let vs_vin_prot = proj
        .boundary_conditions
        .voltage_sources
        .iter()
        .find(|v| v.net_id == vin_prot.id)
        .expect("+VIN_PROT voltage source");
    assert!((vs_vin_prot.voltage_v - 30.0).abs() < 1e-3);

    let vs_batt = proj
        .boundary_conditions
        .voltage_sources
        .iter()
        .find(|v| v.net_id == batt.id)
        .expect("+BATT voltage source");
    assert!((vs_batt.voltage_v - 16.8).abs() < 1e-3);
}

#[test]
fn test_auto_discover_schematic_same_dir_and_hierarchical_subsheets() {
    let tmp = std::env::temp_dir().join("raptor_kicad_io_autosch_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    let pcb_path = tmp.join("board_rev_a.kicad_pcb");
    std::fs::write(&pcb_path, "(kicad_pcb (version 20260101))").expect("write pcb");

    let root_sch = r#"(kicad_sch
      (version 20260101)
      (symbol (lib_id "Device:L") (at 10 10 0) (unit 1)
        (property "Reference" "L1" (at 0 0 0))
        (property "Value" "10uH" (at 0 0 0))
        (property "DCR" "25mR" (at 0 0 0))
      )
      (sheet (at 20 20) (size 20 10)
        (property "Sheetname" "Power" (at 20 19 0))
        (property "Sheetfile" "power_stage.kicad_sch" (at 20 31 0))
      )
    )"#;
    let sub_sch = r#"(kicad_sch
      (version 20260101)
      (symbol (lib_id "Device:C_Polarized") (at 10 10 0) (unit 1)
        (property "Reference" "C1" (at 0 0 0))
        (property "Value" "470uF_16V" (at 0 0 0))
        (property "ESR" "60mR" (at 0 0 0))
      )
    )"#;
    std::fs::write(tmp.join("root_project.kicad_sch"), root_sch).expect("write root sch");
    std::fs::write(tmp.join("power_stage.kicad_sch"), sub_sch).expect("write sub sch");

    let found = crate::discover_and_load_schematics_for_pcb(&pcb_path, &CancellationToken::new())
        .expect("discover")
        .expect("should find root + sub-sheet");
    let (doc, files) = found;
    assert_eq!(files.len(), 2, "expected root + child sub-sheet, got {files:?}");
    let l1 = doc.symbols.iter().find(|s| s.reference == "L1").expect("L1");
    let c1 = doc.symbols.iter().find(|s| s.reference == "C1").expect("C1");
    assert_eq!(l1.lib_id, "Device:L");
    assert_eq!(l1.properties.get("DCR").map(String::as_str), Some("25mR"));
    assert_eq!(c1.lib_id, "Device:C_Polarized");
    assert_eq!(c1.properties.get("ESR").map(String::as_str), Some("60mR"));

    let _ = std::fs::remove_dir_all(&tmp);
}
