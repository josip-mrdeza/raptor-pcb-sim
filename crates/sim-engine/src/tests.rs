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
        trace_cross_section_mm2: std::collections::HashMap::new(),
        trace_geometries: Vec::new(),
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

#[test]
fn test_thermal_steady_state_analytical_cooling() {
    // Uniform 4x4 single-layer FR-4 slab heated with P = 0.64 W total, radiation = 0,
    // h_top = h_bottom = 20 W/(m²·K), T_amb = 25 °C.
    // Total cooled area = 2 * (4*4*1mm²) = 32e-6 m²? Use 10 mm cells so T_ss stays realistic:
    // area_top = 4*4*(10mm)² = 1600 mm² = 1.6e-3 m², both sides = 3.2e-3 m².
    // T_ss = T_amb + P / (h_total * A_total) = 25 + 1.6 / (20 * 3.2e-3) = 50.0 °C!
    let nx = 4usize;
    let ny = 4usize;
    let n = nx * ny;
    let dx_mm = 10.0f32;
    let dx_m = dx_mm * 1e-3;
    let total_power_w = 1.6f32;
    let h = 20.0f32;
    let t_amb = 25.0f32;

    let grid = SimGrid {
        nx,
        ny,
        num_layers: 1,
        origin_mm: [0.0, 0.0],
        cell_size_mm: dx_mm,
        cell_size_m: dx_m,
        layer_z_mm: vec![0.8],
        layer_names: vec!["F.Cu".into()],
        dz_m: Vec::new(),
        copper_mask: vec![0u8; n],
        net_id: vec![0u32; n],
        cu_thickness_m: vec![0.0; n],
        owner_element: vec![None; n],
        layer_fr4_thickness_m: vec![0.4e-3], // low thermal mass so it reaches steady state quickly
        via_links: Vec::new(),
        trace_cross_section_mm2: std::collections::HashMap::new(),
        trace_geometries: Vec::new(),
        boundaries: crate::grid::BoundaryNodeLists {
            dirichlet_cells: Vec::new(),
            current_injections: Vec::new(),
            component_power_w: vec![total_power_w / n as f32; n],
        },
        warnings: Vec::new(),
        sigma_cu_20: 5.96e7,
        alpha_cu: 0.00393,
        k_cu: 385.0,
        rho_cp_cu: 8960.0 * 385.0,
        k_fr4_xy: 1.0,
        k_fr4_z: 0.3,
        rho_cp_fr4: 1850.0 * 1100.0,
    };

    let cfg = crate::ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            ambient_c: t_amb,
            h_top_w_m2k: h,
            h_bottom_w_m2k: h,
            emissivity: 0.0, // isolate pure convection for exact analytical formula
            forced_airflow_ms: 0.0,
            duration_s: 250.0,
            enable_electro_thermal_coupling: false,
            coupling_interval_s: 10.0,
        },
        sample_interval_s: 25.0,
        thermal_only: true,
        ..Default::default()
    };

    let ctx = crate::ComputeContext::cpu_only();
    let res = crate::solve_coupled_thermal(&ctx, &grid, &cfg, &[], None, &CancellationToken::new())
        .expect("thermal analytical solve");

    let expected_t = t_amb + total_power_w / (2.0 * h * (n as f32 * dx_m * dx_m));
    let avg_t = res.final_temp_c.iter().sum::<f32>() / n as f32;
    let rel_err = (avg_t - expected_t).abs() / expected_t;
    assert!(
        rel_err < 0.01,
        "thermal steady state mismatch: expected {expected_t:.3} °C, got {avg_t:.3} °C (rel_err={rel_err:.4})"
    );
}

#[test]
fn test_thermal_gpu_wgpu_matches_cpu_rayon_parity() {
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

    let cfg = crate::ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            duration_s: 8.0,
            enable_electro_thermal_coupling: false,
            ..Default::default()
        },
        sample_interval_s: 2.0,
        thermal_only: true,
        ..Default::default()
    };

    let cpu_ctx = crate::ComputeContext::cpu_only();
    let cpu_res = crate::solve_coupled_thermal(&cpu_ctx, &grid, &cfg, &[], None, &CancellationToken::new())
        .expect("cpu thermal");

    let gpu_ctx = crate::ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    if !gpu_ctx.is_gpu() {
        eprintln!("Skipping thermal GPU parity assertion: no GPU adapter");
        return;
    }

    let gpu_res = crate::solve_coupled_thermal(&gpu_ctx, &grid, &cfg, &[], None, &CancellationToken::new())
        .expect("gpu thermal");
    assert!(gpu_res.used_gpu);
    assert!(gpu_res.max_temp_c > cfg.env.ambient_c + 1.0);

    let mut max_rel = 0.0f32;
    for (&a, &b) in cpu_res.final_temp_c.iter().zip(gpu_res.final_temp_c.iter()) {
        max_rel = max_rel.max((a - b).abs() / a.abs().max(1.0));
    }
    assert!(
        max_rel < 1e-3,
        "GPU vs CPU thermal parity failed: max_rel_diff={max_rel:.6}"
    );
}

#[test]
fn test_solver_cancellation_no_hang() {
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

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        cancel_trigger.cancel();
    });

    let start = std::time::Instant::now();
    let ctx = crate::ComputeContext::cpu_only();
    let cfg = crate::ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            duration_s: 300.0,
            ..Default::default()
        },
        thermal_only: true,
        gpu_substep_batch: 16,
        ..Default::default()
    };
    let res = crate::solve_coupled_thermal(&ctx, &grid, &cfg, &[], None, &cancel);
    assert!(matches!(res, Err(crate::SimError::Cancelled)));
    assert!(
        start.elapsed() < std::time::Duration::from_millis(500),
        "cancellation took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn test_high_res_return_pin_ground_bounce_and_coupled_solve() {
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
        0.25,
        budget,
        &CancellationToken::new(),
    )
    .expect("build high-res grid");
    assert!(grid.nx >= 200 && grid.ny >= 140, "expected high-res grid, got {}x{}", grid.nx, grid.ny);

    // Ensure auto-inferred load on J2 carries a return GND pad so return current enters the GND plane.
    assert!(
        project
            .boundary_conditions
            .current_loads
            .iter()
            .any(|l| l.return_pad_id.is_some()),
        "expected connector load with return GND pad"
    );

    let gnd_net_id = project
        .nets
        .iter()
        .find(|n| n.name == "GND")
        .expect("GND net")
        .id;
    let ctx = crate::ComputeContext::cpu_only();
    let cfg = crate::IrDropConfig {
        max_iterations: 4000,
        convergence_tol: 1e-4,
        omega: 1.90,
        load_factor: 1.0,
        hotpath_count: 5,
    };
    let res = crate::solve_ir_drop(&ctx, &grid, &cfg, None, None, &CancellationToken::new())
        .expect("high-res IR drop solve");

    let max_gnd_j = (0..grid.cell_count())
        .filter(|&i| grid.copper_mask[i] != 0 && grid.net_id[i] == gnd_net_id)
        .map(|i| res.current_density_a_mm2[i])
        .fold(0.0f32, f32::max);
    assert!(
        max_gnd_j > 0.1,
        "expected non-zero GND return current density from connector return pin, got {max_gnd_j}"
    );
}

#[test]
fn test_ir_drop_unassigned_net_zero_never_shorts_across_board() {
    // Two adjacent NC (net_id = 0) pads touching an NC (net_id = 0) pour with 0 V and 30 V
    // must NEVER conduct through unassigned copper to create a board-wide dead short.
    let src = r#"(kicad_pcb
      (version 20260206)
      (general (thickness 1.6))
      (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user))
      (gr_rect (start 0 0) (end 20 10) (layer "Edge.Cuts"))
      (footprint "Conn"
        (layer "F.Cu")
        (at 5 5)
        (property "Reference" "J1")
        (property "Value" "TEST")
        (pad "1" smd rect (at 0 0) (size 2 2) (layers "F.Cu") (net ""))
        (pad "2" smd rect (at 3 0) (size 2 2) (layers "F.Cu") (net ""))
      )
      (zone
        (net "")
        (layer "F.Cu")
        (polygon (pts (xy 1 1) (xy 19 1) (xy 19 9) (xy 1 9)))
        (filled_polygon (layer "F.Cu") (pts (xy 1 1) (xy 19 1) (xy 19 9) (xy 1 9)))
      )
    )"#;
    let mut project =
        kicad_io::parse_kicad_pcb_str(src, &CancellationToken::new()).expect("parse");
    project.boundary_conditions.voltage_sources.push(pcb_core::VoltageSource {
        name: "NC 0V".into(),
        net_id: 0,
        footprint_id: Some(1),
        pad_id: Some(1),
        voltage_v: 0.0,
        series_resistance_ohm: 0.0,
        enabled: true,
    });
    project.boundary_conditions.voltage_sources.push(pcb_core::VoltageSource {
        name: "NC 30V".into(),
        net_id: 0,
        footprint_id: Some(1),
        pad_id: Some(2),
        voltage_v: 30.0,
        series_resistance_ohm: 0.0,
        enabled: true,
    });

    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        0.5,
        VramBudget {
            budget_bytes: 256 * 1024 * 1024,
        },
        &CancellationToken::new(),
    )
    .expect("build grid");

    let res = crate::solve_ir_drop(
        &crate::ComputeContext::cpu_only(),
        &grid,
        &crate::IrDropConfig::default(),
        None,
        None,
        &CancellationToken::new(),
    )
    .expect("solve ir");

    assert_eq!(
        res.total_joule_power_w, 0.0,
        "net_id=0 cells must never short-circuit across copper"
    );
    assert_eq!(res.max_j_a_mm2, 0.0);
}

#[test]
fn test_probe_gather_plan_matches_evaluate_probes() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let mut grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        0.5,
        VramBudget {
            budget_bytes: 512 * 1024 * 1024,
        },
        &CancellationToken::new(),
    )
    .expect("build grid");
    let field: Vec<f32> = (0..grid.cell_count())
        .map(|i| 25.0 + (i % grid.nx) as f32 * 0.15 + ((i / grid.nx) % grid.ny) as f32 * 0.25)
        .collect();
    grid.copper_mask.fill(1);

    let cx = grid.origin_mm[0] + 0.5 * grid.nx as f32 * grid.cell_size_mm;
    let cy = grid.origin_mm[1] + 0.5 * grid.ny as f32 * grid.cell_size_mm;
    let probes = vec![
        Probe {
            id: 1,
            name: "DiskPeak".into(),
            position_mm: [cx, cy, grid.layer_z_mm[0]],
            radius_mm: 2.5,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::PeakMax,
            enabled: true,
            color: HexColor::from_rgb(255, 0, 0),
        },
        Probe {
            id: 2,
            name: "SubCellBilinear".into(),
            position_mm: [cx + 0.13, cy - 0.17, grid.layer_z_mm[0]],
            radius_mm: 0.05,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::Mean,
            enabled: true,
            color: HexColor::from_rgb(0, 255, 0),
        },
    ];

    let direct = crate::probe_eval::evaluate_probes(&grid, &field, &probes, false);
    let plan = crate::probe_eval::ProbeGatherPlan::build(&grid, &probes, false);
    let gathered: Vec<f32> = plan.flat_indices.iter().map(|&idx| field[idx as usize]).collect();
    let from_plan = plan.evaluate_from_gathered(&gathered);

    assert_eq!(direct.len(), from_plan.len());
    for ((id_a, val_a), (id_b, val_b)) in direct.iter().zip(from_plan.iter()) {
        assert_eq!(id_a, id_b);
        assert!(
            (val_a - val_b).abs() < 1e-12,
            "probe {id_a} mismatch: direct={val_a} vs plan={val_b}"
        );
    }
}

#[test]
fn test_gpu_vs_cpu_rasterizer_parity() {
    let ctx = crate::ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    if !ctx.is_gpu() {
        eprintln!("Skipping GPU rasterizer parity test (no GPU adapter available)");
        return;
    }

    let mut project = pcb_core::PcbProject {
        name: "gpu_raster_parity".into(),
        ..Default::default()
    };
    project.outline.outer = vec![[0.0, 0.0], [20.0, 0.0], [20.0, 12.0], [0.0, 12.0]];
    project.stackup = pcb_core::Stackup::default();
    project.zones.push(pcb_core::CopperZone {
        id: 10,
        net_id: 1,
        net_name: "GND".into(),
        layer_name: "F.Cu".into(),
        outline: vec![[1.0, 1.0], [19.0, 1.0], [19.0, 11.0], [1.0, 11.0]],
        filled_polygons: vec![vec![[1.0, 1.0], [19.0, 1.0], [19.0, 11.0], [1.0, 11.0]]],
        is_keepout: false,
        uuid: String::new(),
    });
    project.segments.push(pcb_core::TraceSegment {
        id: 20,
        net_id: 2,
        layer_name: "F.Cu".into(),
        start_mm: [2.0, 3.0],
        end_mm: [18.0, 9.0],
        width_mm: 1.2,
        uuid: String::new(),
    });
    project.arcs.push(pcb_core::TraceArc {
        id: 21,
        net_id: 2,
        layer_name: "B.Cu".into(),
        start_mm: [3.0, 6.0],
        mid_mm: [10.0, 10.0],
        end_mm: [17.0, 6.0],
        width_mm: 0.8,
        uuid: String::new(),
    });
    project.pads.push(pcb_core::Pad {
        id: 30,
        footprint_id: 1,
        number: "1".into(),
        net_id: 3,
        pos_mm: [5.0, 6.0],
        size_mm: [2.4, 1.4],
        rotation_deg: 30.0,
        shape: pcb_core::PadShape::Rect,
        kind: pcb_core::PadKind::Smd,
        drill_mm: None,
        layers: vec!["F.Cu".into()],
    });
    project.pads.push(pcb_core::Pad {
        id: 31,
        footprint_id: 1,
        number: "2".into(),
        net_id: 3,
        pos_mm: [14.0, 5.0],
        size_mm: [2.2, 1.6],
        rotation_deg: -20.0,
        shape: pcb_core::PadShape::Oval,
        kind: pcb_core::PadKind::ThruHole,
        drill_mm: Some(0.8),
        layers: vec!["*.Cu".into()],
    });
    project.vias.push(pcb_core::Via {
        id: 40,
        net_id: 2,
        pos_mm: [10.0, 6.0],
        size_mm: 0.9,
        drill_mm: 0.4,
        start_layer: "F.Cu".into(),
        end_layer: "B.Cu".into(),
        plating_thickness_mm: 0.025,
        uuid: String::new(),
    });

    let mats = MaterialLibrary::default_engineering();
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };
    let cancel = CancellationToken::new();

    let cpu = SimGrid::build(&project, &mats, 0.2, budget, &cancel).expect("cpu grid");
    let gpu =
        SimGrid::build_with_context(Some(&ctx), &project, &mats, 0.2, budget, &cancel)
            .expect("gpu grid");

    assert_eq!(cpu.nx, gpu.nx);
    assert_eq!(cpu.ny, gpu.ny);
    assert_eq!(cpu.num_layers, gpu.num_layers);

    let n = cpu.cell_count();
    let mut mask_diff = 0usize;
    let mut net_diff = 0usize;
    let mut owner_diff = 0usize;
    let mut thick_diff = 0usize;
    for i in 0..n {
        if cpu.copper_mask[i] != gpu.copper_mask[i] {
            mask_diff += 1;
        }
        if cpu.net_id[i] != gpu.net_id[i] {
            net_diff += 1;
        }
        if cpu.owner_element[i] != gpu.owner_element[i] {
            owner_diff += 1;
        }
        if (cpu.cu_thickness_m[i] - gpu.cu_thickness_m[i]).abs() > 1e-7 {
            thick_diff += 1;
        }
    }

    let max_allowed = (n as f64 * 0.005).ceil() as usize; // <0.5% boundary tie tolerance
    assert!(
        mask_diff <= max_allowed && net_diff <= max_allowed && owner_diff <= max_allowed && thick_diff <= max_allowed,
        "GPU vs CPU rasterizer divergence too high (n={n}, tol={max_allowed}): mask={mask_diff}, net={net_diff}, owner={owner_diff}, thick={thick_diff}"
    );
}

#[test]
fn test_trace_current_a_measurement_accuracy() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        0.2,
        VramBudget {
            budget_bytes: 512 * 1024 * 1024,
        },
        &CancellationToken::new(),
    )
    .expect("build grid");

    let res = crate::solve_ir_drop(
        &crate::ComputeContext::cpu_only(),
        &grid,
        &crate::IrDropConfig::default(),
        None,
        None,
        &CancellationToken::new(),
    )
    .expect("solve ir");

    let mut max_trace_i = 0.0f32;
    let mut trace_count_with_i = 0usize;
    for (eid, m) in &res.element_metrics {
        if matches!(eid, pcb_core::ElementId::Segment(_))
            && let Some(i_a) = m.current_a
            && i_a > 0.05
        {
            trace_count_with_i += 1;
            max_trace_i = max_trace_i.max(i_a);
        }
    }
    assert!(
        trace_count_with_i > 0,
        "expected non-zero current_a on active power traces"
    );
    assert!(
        (0.5..=20.0).contains(&max_trace_i),
        "expected physically plausible trace current on buck demo, got {max_trace_i:.3} A"
    );
}

#[test]
fn test_sim_grid_geometry_fingerprint_and_remap_boundaries_parity() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let mut project =
        kicad_io::parse_kicad_pcb_file(&pcb_path, &CancellationToken::new()).expect("parse demo");
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };
    let mats = MaterialLibrary::default_engineering();
    let cancel = CancellationToken::new();

    let fp_before = SimGrid::geometry_fingerprint(&project, 0.25, budget.budget_bytes);
    let mut cached = SimGrid::build(&project, &mats, 0.25, budget, &cancel).expect("build grid");

    // Mutate only boundary conditions (current load & footprint TDP) — geometry fingerprint must stay identical.
    if let Some(ld) = project.boundary_conditions.current_loads.first_mut() {
        ld.current_a *= 2.0;
    }
    if let Some(fp) = project.footprints.first_mut() {
        fp.power_dissipation_w += 1.5;
    }
    let fp_after = SimGrid::geometry_fingerprint(&project, 0.25, budget.budget_bytes);
    assert_eq!(fp_before, fp_after, "boundary-only edits must not invalidate geometry cache");

    cached.remap_boundaries(&project);
    let fresh = SimGrid::build(&project, &mats, 0.25, budget, &cancel).expect("fresh build");

    assert_eq!(cached.boundaries.dirichlet_cells, fresh.boundaries.dirichlet_cells);
    assert_eq!(cached.boundaries.current_injections, fresh.boundaries.current_injections);
    assert_eq!(cached.boundaries.component_power_w, fresh.boundaries.component_power_w);
}

#[test]
fn test_kcl_current_conservation_along_multisegment_trace() {
    use pcb_core::*;

    let mut project = PcbProject {
        name: "kcl_trace_test".into(),
        stackup: Stackup::default(),
        outline: BoardOutline {
            outer: vec![[0.0, 0.0], [20.0, 0.0], [20.0, 30.0], [0.0, 30.0]],
            ..Default::default()
        },
        nets: vec![Net {
            id: 1,
            name: "+5V".into(),
            hint: NetClassHint::Power,
        }],
        pads: vec![
            Pad {
                id: 1,
                footprint_id: 1,
                number: "1".into(),
                kind: PadKind::Smd,
                shape: PadShape::Rect,
                pos_mm: [5.0, 5.0],
                size_mm: [1.2, 1.2],
                rotation_deg: 0.0,
                drill_mm: None,
                layers: vec!["F.Cu".into()],
                net_id: 1,
            },
            Pad {
                id: 2,
                footprint_id: 2,
                number: "1".into(),
                kind: PadKind::Smd,
                shape: PadShape::Rect,
                pos_mm: [13.0, 25.0],
                size_mm: [1.2, 1.2],
                rotation_deg: 0.0,
                drill_mm: None,
                layers: vec!["F.Cu".into()],
                net_id: 1,
            },
        ],
        segments: vec![
            // Vertical narrow
            TraceSegment {
                id: 1,
                uuid: String::new(),
                start_mm: [5.0, 5.0],
                end_mm: [5.0, 11.0],
                width_mm: 0.25,
                layer_name: "F.Cu".into(),
                net_id: 1,
            },
            // Vertical wider (width change along same trace)
            TraceSegment {
                id: 2,
                uuid: String::new(),
                start_mm: [5.0, 11.0],
                end_mm: [5.0, 15.0],
                width_mm: 0.60,
                layer_name: "F.Cu".into(),
                net_id: 1,
            },
            // Horizontal
            TraceSegment {
                id: 3,
                uuid: String::new(),
                start_mm: [5.0, 15.0],
                end_mm: [9.0, 15.0],
                width_mm: 0.25,
                layer_name: "F.Cu".into(),
                net_id: 1,
            },
            // 45-degree diagonal
            TraceSegment {
                id: 4,
                uuid: String::new(),
                start_mm: [9.0, 15.0],
                end_mm: [13.0, 19.0],
                width_mm: 0.25,
                layer_name: "F.Cu".into(),
                net_id: 1,
            },
            // Vertical into load pad
            TraceSegment {
                id: 5,
                uuid: String::new(),
                start_mm: [13.0, 19.0],
                end_mm: [13.0, 25.0],
                width_mm: 0.30,
                layer_name: "F.Cu".into(),
                net_id: 1,
            },
        ],
        ..Default::default()
    };

    let target_i = 0.50f32;
    project.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "V5".into(),
        net_id: 1,
        footprint_id: Some(1),
        pad_id: Some(1),
        voltage_v: 5.0,
        series_resistance_ohm: 0.0,
        enabled: true,
    });
    project.boundary_conditions.current_loads.push(CurrentLoad {
        name: "Load".into(),
        net_id: 1,
        footprint_id: Some(2),
        pad_id: Some(2),
        return_pad_id: None,
        is_source: false,
        current_a: target_i,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });

    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        0.15,
        VramBudget {
            budget_bytes: 512 * 1024 * 1024,
        },
        &CancellationToken::new(),
    )
    .expect("build grid");

    let res = crate::solve_ir_drop(
        &crate::ComputeContext::cpu_only(),
        &grid,
        &crate::IrDropConfig::default(),
        None,
        None,
        &CancellationToken::new(),
    )
    .expect("solve ir");

    for seg_id in 1..=5u32 {
        let got = res
            .element_metrics
            .get(&ElementId::Segment(seg_id))
            .and_then(|m| m.current_a)
            .unwrap_or_else(|| panic!("missing current_a on segment {seg_id}"));
        let rel_err = (got - target_i).abs() / target_i;
        assert!(
            rel_err < 0.05,
            "KCL violated on segment {seg_id}: expected {target_i:.3} A, got {got:.3} A (rel_err={:.1}%)",
            rel_err * 100.0
        );
    }

    // Verify Current [A] probe readout on the 45-degree diagonal segment
    let probe = Probe {
        id: 1,
        name: "DiagTrace".into(),
        enabled: true,
        position_mm: [11.0, 17.0, grid.layer_z_mm[0]],
        radius_mm: 0.5,
        scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
        aggregation: ProbeAggregation::Mean,
        color: HexColor::from_rgb(0x38, 0xBD, 0xF8),
    };
    let samples = crate::evaluate_probes(&grid, &res.current_a, &[probe], true);
    assert_eq!(samples.len(), 1);
    let probe_i = samples[0].1 as f32;
    assert!(
        (probe_i - target_i).abs() / target_i < 0.05,
        "Current [A] probe mismatch on diagonal trace: expected {target_i:.3} A, got {probe_i:.3} A"
    );
}
