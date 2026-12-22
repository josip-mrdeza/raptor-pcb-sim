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

#[test]
fn test_ir_drop_analytical_trace_resistance() {
    // Construct a straight 20 mm x 2 mm x 35 µm copper trace carrying 2.0 A.
    // Analytical resistance: R = L / (sigma * W * t)
    // Cell-center-to-cell-center length between x=0 and x=nx-1 is (nx-1)*dx = 19 mm.
    let nx = 20usize;
    let ny = 2usize;
    let dx_mm = 1.0f32;
    let dx_m = dx_mm * 1e-3;
    let t_m = 35e-6f32;
    let sigma = 5.96e7f32;
    let total_i = 2.0f32;

    let n = nx * ny;
    let grid = SimGrid {
        nx,
        ny,
        num_layers: 1,
        origin_mm: [0.0, 0.0],
        cell_size_mm: dx_mm,
        cell_size_m: dx_m,
        layer_z_mm: vec![1.6],
        layer_names: vec!["F.Cu".into()],
        dz_m: Vec::new(),
        copper_mask: vec![1u8; n],
        net_id: vec![1u32; n],
        cu_thickness_m: vec![t_m; n],
        owner_element: vec![None; n],
        layer_fr4_thickness_m: vec![1.6e-3],
        via_links: Vec::new(),
        boundaries: crate::grid::BoundaryNodeLists {
            dirichlet_cells: vec![(0, 5.0), (nx as u32, 5.0)],
            current_injections: vec![
                ((nx - 1) as u32, -total_i * 0.5, 1, 0),
                ((2 * nx - 1) as u32, -total_i * 0.5, 1, 0),
            ],
            component_power_w: vec![0.0; n],
        },
        warnings: Vec::new(),
        sigma_cu_20: sigma,
        alpha_cu: 0.0,
        k_cu: 385.0,
        rho_cp_cu: 8960.0 * 385.0,
        k_fr4_xy: 0.8,
        k_fr4_z: 0.3,
        rho_cp_fr4: 1850.0 * 1100.0,
    };

    let expected_r = ((nx - 1) as f32 * dx_m) / (sigma * (ny as f32 * dx_m) * t_m);
    let expected_drop_mv = total_i * expected_r * 1000.0;

    let ctx = crate::ComputeContext::cpu_only();
    let cfg = crate::IrDropConfig {
        max_iterations: 8000,
        convergence_tol: 1e-7,
        omega: 1.75,
        load_factor: 1.0,
        hotpath_count: 5,
    };
    let res = crate::solve_ir_drop(&ctx, &grid, &cfg, None, None, &CancellationToken::new())
        .expect("analytical trace solve should succeed");

    let actual_drop_mv = (5.0 - res.voltage_v[nx - 1]) * 1000.0;
    let rel_err = (actual_drop_mv - expected_drop_mv).abs() / expected_drop_mv;
    assert!(
        rel_err < 0.015,
        "IR drop mismatch: expected {expected_drop_mv:.3} mV, got {actual_drop_mv:.3} mV (rel_err={rel_err:.4})"
    );
}

#[test]
fn test_ir_drop_gpu_wgpu_matches_cpu_rayon_parity() {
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

    let cfg = crate::IrDropConfig {
        max_iterations: 4096,
        convergence_tol: 1e-6,
        omega: 1.80,
        load_factor: 1.0,
        hotpath_count: 10,
    };

    let cpu_ctx = crate::ComputeContext::cpu_only();
    let cpu_res = crate::solve_ir_drop(&cpu_ctx, &grid, &cfg, None, None, &CancellationToken::new())
        .expect("cpu solve");

    let gpu_ctx = crate::ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    if !gpu_ctx.is_gpu() {
        eprintln!("Skipping GPU parity assertion: no hardware GPU adapter available");
        return;
    }

    let gpu_res = crate::solve_ir_drop(&gpu_ctx, &grid, &cfg, None, None, &CancellationToken::new())
        .expect("gpu solve");
    assert!(gpu_res.used_gpu);

    let mut max_rel_diff = 0.0f32;
    for i in 0..grid.cell_count() {
        if grid.copper_mask[i] == 0 {
            continue;
        }
        let denom = cpu_res.voltage_v[i].abs().max(1.0);
        let rel = (cpu_res.voltage_v[i] - gpu_res.voltage_v[i]).abs() / denom;
        max_rel_diff = max_rel_diff.max(rel);
    }
    assert!(
        max_rel_diff < 1e-3,
        "GPU vs CPU IR drop parity failed: max_rel_diff={max_rel_diff:.6}"
    );
}

#[test]
fn test_ir_drop_identifies_bottleneck_hotpath() {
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

    let cfg = crate::IrDropConfig::default();
    let cpu_ctx = crate::ComputeContext::cpu_only();
    let res = crate::solve_ir_drop(&cpu_ctx, &grid, &cfg, None, None, &CancellationToken::new())
        .expect("solve demo");

    assert!(res.max_drop_mv > 1.0, "expected measurable IR drop on demo board");
    assert!(res.max_j_a_mm2 > 10.0, "expected high current density in narrow trace");
    assert!(!res.hotpaths.is_empty(), "expected hotpath report");
}
