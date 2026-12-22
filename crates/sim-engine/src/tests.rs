use crate::backend::{BackendKind, ComputeCapabilities, VramBudget};
use crate::grid::SimGrid;
use crate::probe_eval::evaluate_probes;
use pcb_core::{CancellationToken, HexColor, MaterialLibrary, Probe, ProbeAggregation, ProbeScope};
use std::path::Path;

#[test]
fn test_vram_budget_guard_caps_oversized_grid() {
    let caps = ComputeCapabilities {
        kind: BackendKind::WgpuGpu,
        device_name: "Test GPU".into(),
        backend_api: "DX12".into(),
        total_vram_bytes: 64 * 1024 * 1024, // 64 MB
        max_storage_buffer_bytes: 64 * 1024 * 1024,
        cpu_threads: 4,
    };
    let budget = VramBudget::from_capabilities(&caps, 70);
    assert!(budget.check(2000, 2000, 4).is_err());
    assert!(budget.check(120, 80, 4).is_ok());
}

#[test]
fn test_rasterizer_demo_board_vias_and_nets() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };
    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        0.5,
        budget,
        &CancellationToken::new(),
    )
    .expect("build grid");

    assert_eq!(grid.num_layers, 4);
    assert!(!grid.via_links.is_empty());
    assert!(!grid.boundaries.dirichlet_cells.is_empty());
    assert!(!grid.boundaries.current_injections.is_empty());
    let copper_cells: usize = grid.copper_mask.iter().map(|&m| m as usize).sum();
    assert!(copper_cells > 500, "expected substantial rasterized copper");
}

#[test]
fn test_probe_radius_strict_isolation() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };
    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        1.0,
        budget,
        &CancellationToken::new(),
    )
    .expect("build grid");

    // Create a uniform 25 °C field with a single localized 150 °C spike at layer 0, (10, 10) cell.
    let mut field = vec![25.0f32; grid.cell_count()];
    let hot_idx = grid.idx(0, 10, 10);
    field[hot_idx] = 150.0;
    let hot_pos = grid.cell_center_mm(0, 10, 10);

    let probes = vec![
        // Inside radius on Layer 0 -> must see 150 °C
        Probe {
            id: 1,
            name: "Hit".into(),
            enabled: true,
            position_mm: hot_pos,
            radius_mm: 2.0,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::PeakMax,
            color: HexColor::from_rgb(255, 0, 0),
        },
        // Same XY but locked to Layer 1 -> must NOT bleed from Layer 0!
        Probe {
            id: 2,
            name: "Layer1Isolated".into(),
            enabled: true,
            position_mm: hot_pos,
            radius_mm: 2.0,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 1 },
            aggregation: ProbeAggregation::PeakMax,
            color: HexColor::from_rgb(0, 255, 0),
        },
        // Same Layer 0 but far outside radius -> zero bleed!
        Probe {
            id: 3,
            name: "FarAway".into(),
            enabled: true,
            position_mm: [hot_pos[0] + 15.0, hot_pos[1], hot_pos[2]],
            radius_mm: 2.0,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::PeakMax,
            color: HexColor::from_rgb(0, 0, 255),
        },
        // Sub-cell radius probe directly on hotspot -> bilinear interpolation must be finite & hot!
        Probe {
            id: 4,
            name: "SubCell".into(),
            enabled: true,
            position_mm: hot_pos,
            radius_mm: 0.1,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::Mean,
            color: HexColor::from_rgb(255, 255, 0),
        },
        // 3D sphere centered at Layer 1 spanning across Layer 0 -> catches spike
        Probe {
            id: 5,
            name: "Sphere3D".into(),
            enabled: true,
            position_mm: grid.cell_center_mm(1, 10, 10),
            radius_mm: 2.0,
            scope: ProbeScope::Sphere3D,
            aggregation: ProbeAggregation::PeakMax,
            color: HexColor::from_rgb(200, 100, 255),
        },
    ];

    let vals: std::collections::HashMap<u32, f64> =
        evaluate_probes(&grid, &field, &probes, false)
            .into_iter()
            .collect();
    assert!((vals[&1] - 150.0).abs() < 1e-3);
    assert!((vals[&2] - 25.0).abs() < 1e-3);
    assert!((vals[&3] - 25.0).abs() < 1e-3);
    assert!(vals[&4].is_finite() && vals[&4] > 100.0);
    assert!((vals[&5] - 150.0).abs() < 1e-3);
}
