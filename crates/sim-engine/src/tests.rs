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
        pad_to_footprint: std::collections::HashMap::new(),
        footprint_center_cell: Vec::new(),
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
        pad_to_footprint: std::collections::HashMap::new(),
        footprint_center_cell: Vec::new(),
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
        waveform: pcb_core::LoadWaveform::Constant,
        enabled: true,
    });
    project.boundary_conditions.voltage_sources.push(pcb_core::VoltageSource {
        name: "NC 30V".into(),
        net_id: 0,
        footprint_id: Some(1),
        pad_id: Some(2),
        voltage_v: 30.0,
        series_resistance_ohm: 0.0,
        waveform: pcb_core::LoadWaveform::Constant,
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
        waveform: LoadWaveform::Constant,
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

#[test]
fn test_si_value_parser_comprehensive() {
    use crate::mna_extract::{SiUnitKind, parse_si_value};

    let approx = |got: Option<f64>, exp: f64, label: &str| {
        let g = got.unwrap_or_else(|| panic!("failed to parse '{label}'"));
        let rel = (g - exp).abs() / exp.max(1e-18);
        assert!(rel < 1e-6, "'{label}': expected {exp:e}, got {g:e}");
    };

    approx(parse_si_value("10k", SiUnitKind::Ohms), 10e3, "10k");
    approx(parse_si_value("4k7", SiUnitKind::Ohms), 4.7e3, "4k7");
    approx(parse_si_value("10mR_1%", SiUnitKind::Ohms), 0.010, "10mR_1%");
    approx(parse_si_value("1M", SiUnitKind::Ohms), 1e6, "1M");
    approx(parse_si_value("600R@100MHz", SiUnitKind::Ohms), 600.0, "600R@100MHz");
    approx(parse_si_value("0R", SiUnitKind::Ohms), 0.0, "0R");
    approx(parse_si_value("0.1uF_50V", SiUnitKind::Farads), 1e-7, "0.1uF_50V");
    approx(parse_si_value("470uF_10V", SiUnitKind::Farads), 470e-6, "470uF_10V");
    approx(parse_si_value("2.2µF", SiUnitKind::Farads), 2.2e-6, "2.2µF");
    approx(parse_si_value("22pF", SiUnitKind::Farads), 22e-12, "22pF");
    approx(parse_si_value("10uH_8A", SiUnitKind::Henries), 10e-6, "10uH_8A");
    approx(parse_si_value("4u7", SiUnitKind::Henries), 4.7e-6, "4u7");
    approx(parse_si_value("SMBJ33A", SiUnitKind::Volts), 33.0, "SMBJ33A");
    approx(parse_si_value("5V1", SiUnitKind::Volts), 5.1, "5V1");
}

fn make_mna_fp(id: u32, reference: &str, value: &str, sym_lib_id: &str) -> pcb_core::Footprint {
    pcb_core::Footprint {
        id,
        uuid: String::new(),
        reference: reference.into(),
        value: value.into(),
        library_id: sym_lib_id.into(),
        symbol_lib_id: Some(sym_lib_id.into()),
        layer_name: "F.Cu".into(),
        pos_mm: [0.0, 0.0],
        rotation_deg: 0.0,
        pad_ids: Vec::new(),
        courtyard_local_mm: None,
        model_refs: Vec::new(),
        properties: std::collections::BTreeMap::new(),
        power_dissipation_w: 0.0,
        dnp: false,
        model_source: pcb_core::ModelSource::ProceduralIpc,
    }
}

fn make_mna_pad(id: u32, fp_id: u32, num: &str, net_id: u32) -> pcb_core::Pad {
    pcb_core::Pad {
        id,
        footprint_id: fp_id,
        number: num.into(),
        kind: pcb_core::PadKind::Smd,
        shape: pcb_core::PadShape::Rect,
        pos_mm: [0.0, 0.0],
        size_mm: [1.0, 1.0],
        drill_mm: None,
        rotation_deg: 0.0,
        layers: vec!["F.Cu".into()],
        net_id,
    }
}

#[test]
fn test_mna_rc_charging_analytical_accuracy() {
    use pcb_core::*;
    let mut proj = PcbProject {
        name: "rc_test".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "VCAP".into(), hint: NetClassHint::Signal },
        ],
        footprints: vec![
            make_mna_fp(1, "R1", "1k", "Device:R"),
            make_mna_fp(2, "C1", "10uF", "Device:C"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            make_mna_pad(3, 2, "1", 3),
            make_mna_pad(4, 2, "2", 1),
        ],
        ..Default::default()
    };
    proj.footprints[1].properties.insert("ESR".into(), "1mR".into());
    proj.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "VS".into(),
        net_id: 2,
        footprint_id: None,
        pad_id: None,
        voltage_v: 10.0,
        series_resistance_ohm: 0.001,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });

    let cfg = crate::MnaConfig {
        start_from_dc_op: false,
        source_rise_s: 0.0,
        transient_window_s: Some(0.05), // 5 * tau (tau = 10 ms)
        total_duration_s: 0.05,
        max_steps: 1200,
        ..Default::default()
    };
    let res = crate::solve_transient_mna(&proj, &cfg, &CancellationToken::new()).expect("mna rc");
    assert!(res.converged);
    let c_pin = res.circuit_ts.pin(2, "1").expect("C1.1 pin");
    assert!(c_pin.voltage_v.len() > 20, "expected smooth curve points");

    let tau = 1000.0 * 10e-6;
    let mut max_v_err = 0.0f64;
    let mut max_i_err = 0.0f64;
    for &(t, v) in &c_pin.voltage_v {
        if t < 1e-4 {
            continue;
        }
        let v_exp = 10.0 * (1.0 - (-t / tau).exp());
        max_v_err = max_v_err.max((v - v_exp).abs() / 10.0);
    }
    for &(t, i) in &c_pin.current_a {
        if t < 1e-4 {
            continue;
        }
        let i_exp = 0.010 * (-t / tau).exp();
        max_i_err = max_i_err.max((i - i_exp).abs() / 0.010);
    }
    assert!(max_v_err < 0.01, "RC voltage error too high: {:.3}%", max_v_err * 100.0);
    assert!(max_i_err < 0.01, "RC current error too high: {:.3}%", max_i_err * 100.0);
}

#[test]
fn test_mna_rl_inrush_analytical_accuracy() {
    use pcb_core::*;
    let mut proj = PcbProject {
        name: "rl_test".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "MID".into(), hint: NetClassHint::Signal },
        ],
        footprints: vec![
            make_mna_fp(1, "R1", "2R", "Device:R"),
            make_mna_fp(2, "L1", "10mH", "Device:L"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            make_mna_pad(3, 2, "1", 3),
            make_mna_pad(4, 2, "2", 1),
        ],
        ..Default::default()
    };
    proj.footprints[1].properties.insert("DCR".into(), "1mR".into());
    proj.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "VS".into(),
        net_id: 2,
        footprint_id: None,
        pad_id: None,
        voltage_v: 12.0,
        series_resistance_ohm: 0.001,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });

    let cfg = crate::MnaConfig {
        start_from_dc_op: false,
        source_rise_s: 0.0,
        transient_window_s: Some(0.025), // 5 * tau (tau = 5 ms)
        total_duration_s: 0.025,
        max_steps: 1200,
        ..Default::default()
    };
    let res = crate::solve_transient_mna(&proj, &cfg, &CancellationToken::new()).expect("mna rl");
    assert!(res.converged);
    let l_pin = res.circuit_ts.pin(2, "1").expect("L1.1 pin");
    let tau = 10e-3 / 2.0;
    let i_ss = 12.0 / 2.0;
    let mut max_i_err = 0.0f64;
    for &(t, i) in &l_pin.current_a {
        if t < 1e-4 {
            continue;
        }
        let i_exp = i_ss * (1.0 - (-t / tau).exp());
        max_i_err = max_i_err.max((i - i_exp).abs() / i_ss);
    }
    assert!(max_i_err < 0.01, "RL current error too high: {:.3}%", max_i_err * 100.0);
}

#[test]
fn test_mna_underdamped_rlc_ringing_accuracy() {
    use pcb_core::*;
    let r = 1.0f64;
    let l = 100e-6f64;
    let c = 10e-6f64;
    let v0 = 10.0f64;
    let mut proj = PcbProject {
        name: "rlc_ring_test".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "N1".into(), hint: NetClassHint::Signal },
            Net { id: 4, name: "VC".into(), hint: NetClassHint::Signal },
        ],
        footprints: vec![
            make_mna_fp(1, "R1", "1R", "Device:R"),
            make_mna_fp(2, "L1", "100uH", "Device:L"),
            make_mna_fp(3, "C1", "10uF", "Device:C"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            make_mna_pad(3, 2, "1", 3),
            make_mna_pad(4, 2, "2", 4),
            make_mna_pad(5, 3, "1", 4),
            make_mna_pad(6, 3, "2", 1),
        ],
        ..Default::default()
    };
    proj.footprints[1].properties.insert("DCR".into(), "1mR".into());
    proj.footprints[2].properties.insert("ESR".into(), "1mR".into());
    proj.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "VS".into(),
        net_id: 2,
        footprint_id: None,
        pad_id: None,
        voltage_v: v0 as f32,
        series_resistance_ohm: 0.001,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });

    let cfg = crate::MnaConfig {
        start_from_dc_op: false,
        source_rise_s: 0.0,
        transient_window_s: Some(1.0e-3), // 1 ms covers > 5 LC cycles
        total_duration_s: 1.0e-3,
        max_steps: 1200,
        ..Default::default()
    };
    let res = crate::solve_transient_mna(&proj, &cfg, &CancellationToken::new()).expect("mna rlc");
    assert!(res.converged);
    let c_pin = res.circuit_ts.pin(3, "1").expect("C1.1 pin");

    // Analytical underdamped step response: v_C(t) = V0 * (1 - e^{-αt} (cos(ωd t) + (α/ωd) sin(ωd t)))
    let alpha = r / (2.0 * l);
    let w0 = 1.0 / (l * c).sqrt();
    let wd = (w0 * w0 - alpha * alpha).sqrt();
    let exp_peak = v0 * (1.0 + (-alpha * std::f64::consts::PI / wd).exp());
    let got_peak = c_pin
        .voltage_v
        .iter()
        .map(|&(_, v)| v)
        .fold(0.0f64, f64::max);
    let peak_rel_err = (got_peak - exp_peak).abs() / exp_peak;
    assert!(
        peak_rel_err < 0.02,
        "RLC overshoot mismatch (Trapezoidal accuracy): expected {exp_peak:.3} V, got {got_peak:.3} V (err={:.2}%)",
        peak_rel_err * 100.0
    );
}

#[test]
fn test_mna_diode_forward_drop_and_reverse_block() {
    use pcb_core::*;
    let mk_diode_proj = |v_in: f32| {
        let mut p = PcbProject {
            name: "diode_test".into(),
            nets: vec![
                Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
                Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
                Net { id: 3, name: "OUT".into(), hint: NetClassHint::Signal },
            ],
            footprints: vec![
                make_mna_fp(1, "D1", "1N4148", "Device:D"),
                make_mna_fp(2, "R1", "1k", "Device:R"),
            ],
            pads: vec![
                // KiCad Device:D -> pin 1 = K, pin 2 = A
                make_mna_pad(1, 1, "1", 3),
                make_mna_pad(2, 1, "2", 2),
                make_mna_pad(3, 2, "1", 3),
                make_mna_pad(4, 2, "2", 1),
            ],
            ..Default::default()
        };
        p.boundary_conditions.voltage_sources.push(VoltageSource {
            name: "VS".into(),
            net_id: 2,
            footprint_id: None,
            pad_id: None,
            voltage_v: v_in,
            series_resistance_ohm: 0.01,
            waveform: LoadWaveform::Constant,
            enabled: true,
        });
        p
    };

    let cfg = crate::MnaConfig {
        start_from_dc_op: true,
        transient_window_s: Some(1e-3),
        total_duration_s: 1e-3,
        ..Default::default()
    };

    let fwd = crate::solve_transient_mna(&mk_diode_proj(5.0), &cfg, &CancellationToken::new()).expect("fwd");
    let v_out_fwd = fwd.net_voltages_v.get(&3).copied().unwrap_or(0.0);
    assert!(
        (4.1..=4.55).contains(&v_out_fwd),
        "expected ~0.55–0.9 V Si diode forward drop, got V_out={v_out_fwd:.3} V"
    );

    let rev = crate::solve_transient_mna(&mk_diode_proj(-5.0), &cfg, &CancellationToken::new()).expect("rev");
    let v_out_rev = rev.net_voltages_v.get(&3).copied().unwrap_or(0.0);
    assert!(
        v_out_rev.abs() < 0.01,
        "expected reverse-biased diode to block current, got V_out={v_out_rev:.4} V"
    );
}

#[test]
fn test_mna_demo_buck_board_deduplicated_pin_waveforms() {
    let pcb_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../samples/buck_regulator_demo.kicad_pcb");
    let cancel = CancellationToken::new();
    let mut project = kicad_io::parse_kicad_pcb_file(&pcb_path, &cancel).expect("parse demo");
    if let Some((doc, _)) = kicad_io::discover_and_load_schematics_for_pcb(&pcb_path, &cancel).expect("discover") {
        kicad_io::merge_schematic_into_pcb(&doc, &mut project);
    }

    let res = crate::solve_transient_mna(&project, &crate::MnaConfig::default(), &cancel).expect("mna demo");
    assert!(res.converged, "demo buck board MNA should converge");
    assert!(!res.circuit_ts.pins.is_empty(), "expected recorded pin waveforms");
    let l1 = project.footprint_by_ref("L1").expect("L1");
    let l1_pins = res.circuit_ts.pins_for_footprint(l1.id);
    assert_eq!(l1_pins.len(), 2, "L1 should have 2 unique logical pins");
    let c1 = project.footprint_by_ref("C1").expect("C1");
    let c1_p1 = res.circuit_ts.pin(c1.id, "1").expect("C1.1");
    assert!(c1_p1.current_a.len() > 10, "expected transient current curve on C1.1");
    let i_min = c1_p1.current_a.iter().map(|&(_, y)| y).fold(f64::INFINITY, f64::min);
    let i_max = c1_p1.current_a.iter().map(|&(_, y)| y).fold(f64::NEG_INFINITY, f64::max);
    assert!(i_max - i_min > 1e-3, "expected non-flat transient current curve on C1.1 ({i_min}..{i_max})");
}

#[test]
fn test_sparse_lu_matches_dense_and_handles_zero_diag_mna() {
    use crate::sparse_lu::{SparseMatrix, solve_dense_f64, solve_sparse_mna};

    // Build a 64x64 sparse saddle-point MNA matrix: 48 conductance nodes + 16 inductor branch rows
    // with ZERO diagonal entries on the branch rows to verify threshold pivoting stability.
    let n_nodes = 48usize;
    let n_br = 16usize;
    let n = n_nodes + n_br;
    let mut sp = SparseMatrix::new(n);
    let mut dense = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n];

    let mut add = |r: usize, c: usize, v: f64| {
        sp.add(r, c, v);
        dense[r * n + c] += v;
    };

    for (i, rhs_slot) in rhs.iter_mut().enumerate().take(n_nodes) {
        add(i, i, 0.25 + (i as f64) * 0.01);
        if i + 1 < n_nodes {
            let g = 1.5 + ((i * 7) % 5) as f64 * 0.2;
            add(i, i, g);
            add(i + 1, i + 1, g);
            add(i, i + 1, -g);
            add(i + 1, i, -g);
        }
        *rhs_slot = ((i as f64) * 0.37).sin() * 5.0;
    }
    for b in 0..n_br {
        let br = n_nodes + b;
        let na = b * 2;
        let nb = b * 2 + 1;
        add(na, br, 1.0);
        add(br, na, 1.0);
        add(nb, br, -1.0);
        add(br, nb, -1.0);
        // Zero diagonal on even branches to stress pivoting!
        if b % 2 == 1 {
            add(br, br, -0.05);
        }
        rhs[br] = (b as f64) * 0.1 - 0.5;
    }

    let x_sp = solve_sparse_mna(n, &sp, &rhs).expect("sparse LU solve");
    let mut rhs_d = rhs.clone();
    let x_d = solve_dense_f64(n, &mut dense, &mut rhs_d).expect("dense solve");

    let mut max_rel = 0.0f64;
    for i in 0..n {
        let err = (x_sp[i] - x_d[i]).abs() / x_d[i].abs().max(1.0);
        max_rel = max_rel.max(err);
    }
    assert!(
        max_rel < 1e-11,
        "sparse LU diverged from dense solver: max_rel={max_rel:e}"
    );
}

#[test]
fn test_copper_trace_resistance_limits_capacitor_inrush_and_matches_kcl() {
    use pcb_core::*;
    let mut stackup = Stackup {
        layers: vec![StackupLayer {
            id: 0,
            name: "F.Cu".into(),
            kind: LayerKind::Copper,
            thickness_mm: 0.035,
            z_bottom_mm: 1.565,
            z_top_mm: 1.6,
            material_id: "copper".into(),
            color: HexColor::from_rgb(0xE0, 0x5A, 0x5A),
        }],
        total_thickness_mm: 1.6,
    };
    stackup.recompute_z_positions();

    let mut p_c1_1 = make_mna_pad(1, 1, "1", 2);
    p_c1_1.pos_mm = [40.0, 0.0];
    let mut p_c1_2 = make_mna_pad(2, 1, "2", 1);
    p_c1_2.pos_mm = [40.0, 5.0];
    let mut p_src = make_mna_pad(3, 2, "1", 2);
    p_src.pos_mm = [0.0, 0.0];
    let mut p_gnd = make_mna_pad(4, 2, "2", 1);
    p_gnd.pos_mm = [0.0, 5.0];

    // 40 mm × 0.1 mm trace (35 µm Cu) -> R_trace ≈ 0.04 / (5.8e7 * 1e-4 * 3.5e-5) ≈ 0.197 Ω each way
    let mut proj = PcbProject {
        name: "trace_inrush".into(),
        stackup,
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
        ],
        footprints: vec![
            make_mna_fp(1, "C1", "47uF", "Device:C"),
            make_mna_fp(2, "J1", "Conn_01x02", "Connector:Conn"),
        ],
        pads: vec![p_c1_1, p_c1_2, p_src, p_gnd],
        segments: vec![
            TraceSegment { id: 10, uuid: String::new(), start_mm: [0.0, 0.0], end_mm: [20.0, 0.0], width_mm: 0.10, layer_name: "F.Cu".into(), net_id: 2 },
            TraceSegment { id: 11, uuid: String::new(), start_mm: [20.0, 0.0], end_mm: [40.0, 0.0], width_mm: 0.10, layer_name: "F.Cu".into(), net_id: 2 },
            TraceSegment { id: 20, uuid: String::new(), start_mm: [40.0, 5.0], end_mm: [0.0, 5.0], width_mm: 0.10, layer_name: "F.Cu".into(), net_id: 1 },
        ],
        ..Default::default()
    };
    proj.footprints[0].properties.insert("ESR".into(), "0.08R".into());
    proj.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "VIN".into(),
        net_id: 2,
        footprint_id: Some(2),
        pad_id: Some(3),
        voltage_v: 10.0,
        series_resistance_ohm: 0.05,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });
    proj.boundary_conditions.voltage_sources.push(VoltageSource {
        name: "GND".into(),
        net_id: 1,
        footprint_id: Some(2),
        pad_id: Some(4),
        voltage_v: 0.0,
        series_resistance_ohm: 0.0,
        waveform: LoadWaveform::Constant,
        enabled: true,
    });

    let cfg = crate::MnaConfig {
        start_from_dc_op: false,
        source_rise_s: 0.0, // hard step so peak current = V / R_total
        transient_window_s: Some(5e-4),
        total_duration_s: 5e-4,
        ..Default::default()
    };
    let res = crate::solve_transient_mna(&proj, &cfg, &CancellationToken::new()).expect("mna trace inrush");
    assert!(res.converged);

    let r_trace_each = 0.040 / (5.8e7 * 1e-4 * 3.5e-5);
    let r_total = 0.05 + 0.08 + 2.0 * r_trace_each;
    let i_expected_peak = 10.0 / r_total;
    let c1_p1 = res.circuit_ts.pin(1, "1").expect("C1.1");
    let got_peak = c1_p1.current_a.iter().map(|&(_, i)| i.abs()).fold(0.0f64, f64::max);
    let rel_err = (got_peak - i_expected_peak).abs() / i_expected_peak;
    assert!(
        rel_err < 0.05,
        "Expected trace+ESR+src limited peak ~{i_expected_peak:.3} A, got {got_peak:.3} A (err={:.2}%)",
        rel_err * 100.0
    );

    // Every trace segment leading to C1 must match C1.1's exact KCL current waveform.
    for seg_id in [10u32, 11u32] {
        let ew = res.circuit_ts.elements.get(&ElementId::Segment(seg_id)).expect("segment waveform");
        assert_eq!(ew.current_a.len(), c1_p1.current_a.len());
        let max_kcl_err = ew
            .current_a
            .iter()
            .zip(c1_p1.current_a.iter())
            .map(|(&(_, is), &(_, ic))| (is - ic).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_kcl_err < 1e-5,
            "Segment {seg_id} KCL mismatch vs C1.1: {max_kcl_err:e} A"
        );
    }

    // GND return segment carries -I_C1(t) (oriented from C1.2 -> J1.2).
    let gnd_ew = res.circuit_ts.elements.get(&ElementId::Segment(20)).expect("GND return waveform");
    let max_gnd_err = gnd_ew
        .current_a
        .iter()
        .zip(c1_p1.current_a.iter())
        .map(|(&(_, ig), &(_, ic))| (ig - ic).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_gnd_err < 1e-5,
        "GND return segment KCL mismatch: {max_gnd_err:e} A"
    );
}

#[test]
fn test_copper_t_junction_kcl_conservation() {
    use pcb_core::*;
    let mut stackup = Stackup {
        layers: vec![StackupLayer {
            id: 0,
            name: "F.Cu".into(),
            kind: LayerKind::Copper,
            thickness_mm: 0.035,
            z_bottom_mm: 1.565,
            z_top_mm: 1.6,
            material_id: "copper".into(),
            color: HexColor::from_rgb(0xE0, 0x5A, 0x5A),
        }],
        total_thickness_mm: 1.6,
    };
    stackup.recompute_z_positions();

    let mut p_src = make_mna_pad(1, 1, "1", 2);
    p_src.pos_mm = [0.0, 0.0];
    let mut p_c1_1 = make_mna_pad(2, 2, "1", 2);
    p_c1_1.pos_mm = [20.0, 10.0];
    let mut p_c1_2 = make_mna_pad(3, 2, "2", 1);
    p_c1_2.pos_mm = [20.0, 12.0];
    let mut p_c2_1 = make_mna_pad(4, 3, "1", 2);
    p_c2_1.pos_mm = [20.0, -10.0];
    let mut p_c2_2 = make_mna_pad(5, 3, "2", 1);
    p_c2_2.pos_mm = [20.0, -12.0];

    let proj = PcbProject {
        name: "tjunc_test".into(),
        stackup,
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "VIN".into(), hint: NetClassHint::Power },
        ],
        footprints: vec![
            make_mna_fp(1, "J1", "Conn", "Connector:Conn"),
            make_mna_fp(2, "C1", "10uF", "Device:C"),
            make_mna_fp(3, "C2", "22uF", "Device:C"),
        ],
        pads: vec![p_src, p_c1_1, p_c1_2, p_c2_1, p_c2_2],
        segments: vec![
            // Trunk (0,0) -> (10,0)
            TraceSegment { id: 1, uuid: String::new(), start_mm: [0.0, 0.0], end_mm: [10.0, 0.0], width_mm: 0.25, layer_name: "F.Cu".into(), net_id: 2 },
            // Branch 1 (10,0) -> (20,10)
            TraceSegment { id: 2, uuid: String::new(), start_mm: [10.0, 0.0], end_mm: [20.0, 10.0], width_mm: 0.25, layer_name: "F.Cu".into(), net_id: 2 },
            // Branch 2 (10,0) -> (20,-10)
            TraceSegment { id: 3, uuid: String::new(), start_mm: [10.0, 0.0], end_mm: [20.0, -10.0], width_mm: 0.25, layer_name: "F.Cu".into(), net_id: 2 },
        ],
        boundary_conditions: BoundaryConditions {
            voltage_sources: vec![VoltageSource {
                name: "VIN".into(),
                net_id: 2,
                footprint_id: Some(1),
                pad_id: Some(1),
                voltage_v: 5.0,
                series_resistance_ohm: 0.1,
                waveform: LoadWaveform::Constant,
                enabled: true,
            }],
            ..Default::default()
        },
        ..Default::default()
    };

    let res = crate::solve_transient_mna(&proj, &crate::MnaConfig::default(), &CancellationToken::new()).expect("mna tjunc");
    assert!(res.converged);
    let ew_trunk = res.circuit_ts.elements.get(&ElementId::Segment(1)).expect("trunk");
    let ew_b1 = res.circuit_ts.elements.get(&ElementId::Segment(2)).expect("b1");
    let ew_b2 = res.circuit_ts.elements.get(&ElementId::Segment(3)).expect("b2");

    let mut max_err = 0.0f64;
    for ((&(_, it), &(_, i1)), &(_, i2)) in ew_trunk.current_a.iter().zip(ew_b1.current_a.iter()).zip(ew_b2.current_a.iter()) {
        max_err = max_err.max((it - (i1 + i2)).abs());
    }
    assert!(max_err < 1e-5, "T-junction KCL violated: max_err={max_err:e} A");
}

#[test]
fn test_auto_infer_skips_passive_downstream_power_rails() {
    use pcb_core::*;
    let mut proj = PcbProject {
        name: "passive_rails".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "/+VIN_PROT".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "/+VIN_FUSED".into(), hint: NetClassHint::Power },
            Net { id: 4, name: "/+BUCK_OUT".into(), hint: NetClassHint::Power },
            Net { id: 5, name: "/+BUCK_SENSED".into(), hint: NetClassHint::Power },
            Net { id: 6, name: "/SHUNT_P".into(), hint: NetClassHint::Signal },
            Net { id: 7, name: "/SHUNT_N".into(), hint: NetClassHint::Signal },
        ],
        footprints: vec![
            make_mna_fp(1, "F1", "15A", "Device:Fuse"),
            make_mna_fp(2, "L1", "10uH", "Device:L"),
            make_mna_fp(3, "R18", "2mR_2W_LVK25", "Resistor_SMD:R_Shunt_Ohmite_LVK25"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            make_mna_pad(3, 2, "1", 6), // dummy non-power
            make_mna_pad(4, 2, "2", 4),
            make_mna_pad(5, 3, "1", 4),
            make_mna_pad(6, 3, "2", 6),
            make_mna_pad(7, 3, "3", 7),
            make_mna_pad(8, 3, "4", 5),
        ],
        ..Default::default()
    };
    proj.footprints[2].library_id = "Resistor_SMD:R_Shunt_Ohmite_LVK25".into();
    proj.boundary_conditions = BoundaryConditions::auto_infer_defaults(&proj);

    let vs_nets: Vec<u32> = proj
        .boundary_conditions
        .voltage_sources
        .iter()
        .filter(|v| v.enabled && v.voltage_v.abs() > 0.1)
        .map(|v| v.net_id)
        .collect();
    assert!(vs_nets.contains(&2), "expected primary source on /+VIN_PROT");
    assert!(!vs_nets.contains(&3), "/+VIN_FUSED behind F1 must NOT get redundant VoltageSource");
    assert!(vs_nets.contains(&4), "expected primary source on /+BUCK_OUT");
    assert!(!vs_nets.contains(&5), "/+BUCK_SENSED behind R18 must NOT get redundant VoltageSource");
    for vs in &proj.boundary_conditions.voltage_sources {
        if vs.voltage_v.abs() > 0.1 {
            assert!(
                vs.series_resistance_ohm >= 0.04,
                "expected realistic non-zero source R on {}, got {}",
                vs.name,
                vs.series_resistance_ohm
            );
        }
    }

    // Verify 4-terminal Kelvin shunt R18 connects power pins 1 <-> 4 in MNA extraction.
    let circuit = crate::extract_circuit_from_project(&proj);
    let r18 = circuit.components.iter().find(|c| c.reference == "R18").expect("R18 extracted");
    assert_eq!(r18.pins[0].pin_number, "1");
    assert_eq!(r18.pins[1].pin_number, "4");
    assert_eq!(r18.pins[0].net_id, 4);
    assert_eq!(r18.pins[1].net_id, 5);
}

#[test]
fn test_bms_real_board_c16_inrush_and_trace_kcl() {
    let pcb_path = Path::new(r"C:\Users\joki\.gemini\antigravity\scratch\bms_4s_5a\bms_4s_5a.kicad_pcb");
    if !pcb_path.exists() {
        return;
    }
    let cancel = CancellationToken::new();
    let mut project = kicad_io::parse_kicad_pcb_file(pcb_path, &cancel).expect("parse bms pcb");
    if let Some((doc, _)) = kicad_io::discover_and_load_schematics_for_pcb(pcb_path, &cancel).expect("discover sch") {
        kicad_io::merge_schematic_into_pcb(&doc, &mut project);
    }
    // Re-infer defaults so the test reflects freshly imported BMS boards with new rules.
    project.boundary_conditions = pcb_core::BoundaryConditions::auto_infer_defaults(&project);

    let t0 = std::time::Instant::now();
    let res = crate::solve_transient_mna(&project, &crate::MnaConfig::default(), &cancel).expect("mna bms");
    let elapsed = t0.elapsed();
    println!(
        "[bms-mna] {} | {} steps | converged={} | elapsed={:.3}s",
        res.circuit_ts.circuit_summary, res.steps_executed, res.converged, elapsed.as_secs_f64()
    );
    assert!(res.converged, "BMS MNA should converge: {:?}", res.warnings);

    let c16 = project.footprint_by_ref("C16").expect("C16");
    let c16_p1 = res.circuit_ts.pin(c16.id, "1").expect("C16.1");
    let c16_pk = c16_p1.current_a.iter().map(|&(_, i)| i.abs()).fold(0.0f64, f64::max);
    let c16_v_final = c16_p1.voltage_v.last().map(|&(_, v)| v).unwrap_or(0.0);
    println!("[bms-mna] C16.1 peak={c16_pk:.3} A, final_V={c16_v_final:.3} V");

    let r18 = project.footprint_by_ref("R18").expect("R18");
    let r18_p1 = res.circuit_ts.pin(r18.id, "1").expect("R18.1");
    let r18_i_last = r18_p1.current_a.last().map(|&(_, i)| i).unwrap_or(0.0);
    let r18_pk = r18_p1.current_a.iter().map(|&(_, i)| i.abs()).fold(0.0f64, f64::max);
    println!("[bms-mna] R18.1 peak={r18_pk:.3} A, final_I={r18_i_last:.3} A");

    let buck_out_net = project.nets.iter().find(|n| n.name == "/+BUCK_OUT").map(|n| n.id).unwrap_or(0);
    let buck_seg_wfs = project
        .segments
        .iter()
        .filter(|s| s.net_id == buck_out_net)
        .filter(|s| {
            res.circuit_ts
                .elements
                .get(&pcb_core::ElementId::Segment(s.id))
                .is_some_and(|ew| !ew.current_a.is_empty())
        })
        .count();
    let total_cu_wfs = res
        .circuit_ts
        .elements
        .keys()
        .filter(|k| matches!(k, pcb_core::ElementId::Segment(_) | pcb_core::ElementId::Arc(_) | pcb_core::ElementId::Via(_)))
        .count();
    println!("[bms-mna] copper element waveforms: {total_cu_wfs} total, {buck_seg_wfs} on /+BUCK_OUT");
    println!("[bms-mna] warnings: {:?}", res.warnings);
    assert!(c16_pk > 0.05 && c16_pk < 5.0, "C16 peak current unrealistic: {c16_pk:.3} A");
    assert!(r18_pk > 0.05, "expected real current through 4-pin Kelvin shunt R18");
    assert!(total_cu_wfs > 100, "expected transient waveforms on PCB traces/vias");
    assert!(buck_seg_wfs > 0, "expected transient waveforms on /+BUCK_OUT traces");
    let max_s = if cfg!(debug_assertions) { 30.0 } else { 2.0 };
    assert!(elapsed.as_secs_f64() < max_s, "BMS MNA took too long: {:.3}s (limit {max_s}s)", elapsed.as_secs_f64());
}

#[test]
fn test_diode_with_r_series_exact_kcl_no_mega_amp_blowup() {
    use pcb_core::*;
    // Part A: 30 V source (0.05 Ω) -> 0.015 Ω fuse -> forward diode (r_series = 0.12 Ω) -> GND.
    let proj_fwd = PcbProject {
        name: "diode_fwd_rs".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "/VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "/VFUSED".into(), hint: NetClassHint::Power },
        ],
        footprints: vec![
            make_mna_fp(1, "F1", "15A", "Device:Fuse"),
            make_mna_fp(2, "D1", "1N4148", "Device:D"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            // Pin 1 = K (GND), Pin 2 = A (/VFUSED) -> forward biased into GND!
            make_mna_pad(3, 2, "1", 1),
            make_mna_pad(4, 2, "2", 3),
        ],
        boundary_conditions: BoundaryConditions {
            voltage_sources: vec![VoltageSource {
                name: "VIN".into(),
                net_id: 2,
                footprint_id: None,
                pad_id: None,
                voltage_v: 30.0,
                series_resistance_ohm: 0.05,
                waveform: LoadWaveform::Constant,
                enabled: true,
            }],
            ..Default::default()
        },
        ..Default::default()
    };
    let res = crate::solve_transient_mna(
        &proj_fwd,
        &crate::MnaConfig {
            start_from_dc_op: true,
            total_duration_s: 0.01,
            ..Default::default()
        },
        &CancellationToken::new(),
    )
    .expect("mna fwd diode");
    assert!(res.converged, "fwd diode MNA failed: {:?}", res.warnings);
    let i_f = res.circuit_ts.pin(1, "1").unwrap().current_a.last().unwrap().1;
    let i_d = res.circuit_ts.pin(2, "2").unwrap().current_a.last().unwrap().1;
    assert!(
        (i_f - i_d).abs() < 1e-3,
        "KCL violated between F1 ({i_f:.6} A) and D1 ({i_d:.6} A)"
    );
    assert!(
        i_d > 140.0 && i_d < 170.0,
        "expected ~156 A through Rs-limited diode, got {i_d:.3} A"
    );
    assert!(
        res.warnings.iter().any(|w| w.contains("conducting") && w.contains("D1")),
        "expected steady-state diode over-current warning, got {:?}",
        res.warnings
    );

    // Part B: Reverse-biased 15 V Zener at 12 V draws < 1 µA, and at 17 V clamps accurately to KCL.
    let make_zener_proj = |v_in: f32| PcbProject {
        name: "zener_rev".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "/VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "/VZ".into(), hint: NetClassHint::Power },
        ],
        footprints: vec![
            make_mna_fp(1, "R1", "10R", "Device:R"),
            make_mna_fp(2, "DZ1", "BZT52C15", "Device:D_Zener"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 2),
            make_mna_pad(2, 1, "2", 3),
            make_mna_pad(3, 2, "1", 3), // K to /VZ
            make_mna_pad(4, 2, "2", 1), // A to GND
        ],
        boundary_conditions: BoundaryConditions {
            voltage_sources: vec![VoltageSource {
                name: "VIN".into(),
                net_id: 2,
                footprint_id: None,
                pad_id: None,
                voltage_v: v_in,
                series_resistance_ohm: 0.05,
                waveform: LoadWaveform::Constant,
                enabled: true,
            }],
            ..Default::default()
        },
        ..Default::default()
    };
    let r12 = crate::solve_transient_mna(
        &make_zener_proj(12.0),
        &crate::MnaConfig {
            start_from_dc_op: true,
            total_duration_s: 0.005,
            ..Default::default()
        },
        &CancellationToken::new(),
    )
    .expect("zener 12V");
    let iz_12 = r12.circuit_ts.pin(2, "1").unwrap().current_a.last().unwrap().1.abs();
    assert!(iz_12 < 1e-6, "15 V Zener at 12 V should leak < 1 µA, got {iz_12:e} A");

    let r17 = crate::solve_transient_mna(
        &make_zener_proj(17.0),
        &crate::MnaConfig {
            start_from_dc_op: true,
            total_duration_s: 0.005,
            ..Default::default()
        },
        &CancellationToken::new(),
    )
    .expect("zener 17V");
    let ir_17 = r17.circuit_ts.pin(1, "1").unwrap().current_a.last().unwrap().1;
    let iz_17 = r17.circuit_ts.pin(2, "1").unwrap().current_a.last().unwrap().1;
    assert!(
        (ir_17 - iz_17).abs() < 1e-4,
        "Zener KCL violated: R1={ir_17:.6} A vs DZ1={iz_17:.6} A"
    );
    assert!(iz_17 > 0.05 && iz_17 < 0.25, "expected ~0.10-0.15 A clamp, got {iz_17:.4} A");
}

#[test]
fn test_ir_drop_zero_load_zero_drift_gpu_and_cpu() {
    use pcb_core::*;
    let cancel = CancellationToken::new();
    let mats = MaterialLibrary::default_engineering();
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };

    for v_nom in [3.3f32, 30.0f32] {
        let proj = PcbProject {
            name: format!("zero_load_{v_nom}"),
            outline: BoardOutline {
                outer: vec![[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]],
                holes: Vec::new(),
            },
            stackup: Stackup {
                layers: vec![StackupLayer {
                    id: 0,
                    name: "F.Cu".into(),
                    kind: LayerKind::Copper,
                    thickness_mm: 0.035,
                    z_bottom_mm: 1.565,
                    z_top_mm: 1.600,
                    material_id: "copper".into(),
                    color: HexColor::from_rgb(0xC8, 0x75, 0x33),
                }],
                total_thickness_mm: 1.6,
            },
            nets: vec![
                Net { id: 0, name: String::new(), hint: NetClassHint::Signal },
                Net { id: 1, name: "/RAIL".into(), hint: NetClassHint::Power },
            ],
            segments: vec![TraceSegment {
                id: 1,
                uuid: String::new(),
                start_mm: [2.0, 10.0],
                end_mm: [38.0, 10.0],
                width_mm: 2.0,
                layer_name: "F.Cu".into(),
                net_id: 1,
            }],
            pads: vec![Pad {
                id: 1,
                footprint_id: 1,
                number: "1".into(),
                pos_mm: [4.0, 10.0],
                rotation_deg: 0.0,
                size_mm: [2.0, 2.0],
                drill_mm: None,
                shape: PadShape::Rect,
                kind: PadKind::Smd,
                layers: vec!["F.Cu".into()],
                net_id: 1,
            }],
            boundary_conditions: BoundaryConditions {
                voltage_sources: vec![VoltageSource {
                    name: "RAIL".into(),
                    net_id: 1,
                    footprint_id: None,
                    pad_id: Some(1),
                    voltage_v: v_nom,
                    series_resistance_ohm: 0.0,
                    waveform: LoadWaveform::Constant,
                    enabled: true,
                }],
                current_loads: vec![],
                ..Default::default()
            },
            ..Default::default()
        };

        let grid = SimGrid::build(&proj, &mats, 0.25, budget, &cancel).expect("grid");
        let cfg = crate::IrDropConfig {
            max_iterations: 16000,
            omega: 1.92,
            ..Default::default()
        };

        let cpu_ctx = crate::ComputeContext::cpu_only();
        let cpu_res = crate::solve_ir_drop(&cpu_ctx, &grid, &cfg, None, None, &cancel).expect("cpu ir");
        assert!(
            cpu_res.max_drop_mv < 1e-4,
            "CPU zero-load drift at {v_nom} V: max_drop_mv={}",
            cpu_res.max_drop_mv
        );
        assert!(
            cpu_res.max_j_a_mm2 < 1e-4,
            "CPU zero-load phantom J at {v_nom} V: {}",
            cpu_res.max_j_a_mm2
        );
        for (i, &v) in cpu_res.voltage_v.iter().enumerate() {
            if grid.copper_mask[i] != 0 && grid.net_id[i] == 1 {
                assert!((v - v_nom).abs() < 1e-5, "CPU voltage drift: {v} vs {v_nom}");
            }
        }

        let auto_ctx = crate::ComputeContext::init(ComputeBackendPref::AutoGpuThenCpu);
        if auto_ctx.gpu.is_some() {
            let gpu_res =
                crate::solve_ir_drop(&auto_ctx, &grid, &cfg, None, None, &cancel).expect("gpu ir");
            assert!(
                gpu_res.max_drop_mv < 1e-4,
                "GPU zero-load drift at {v_nom} V: max_drop_mv={}",
                gpu_res.max_drop_mv
            );
            assert!(
                gpu_res.max_j_a_mm2 < 1e-4,
                "GPU zero-load phantom J at {v_nom} V: {}",
                gpu_res.max_j_a_mm2
            );
            for (i, &v) in gpu_res.voltage_v.iter().enumerate() {
                if grid.copper_mask[i] != 0 && grid.net_id[i] == 1 {
                    assert!((v - v_nom).abs() < 1e-5, "GPU voltage drift: {v} vs {v_nom}");
                }
            }
        }
    }
}

#[test]
fn test_kicad_sch_lib_symbols_bidirectional_tvs_and_bzt52c() {
    use pcb_core::*;
    let sch = r#"
    (kicad_sch (version 20231120)
      (lib_symbols
        (symbol "Device:D_TVS"
          (property "Description" "Bidirectional transient-voltage-suppression diode")
          (symbol "D_TVS_1_1"
            (pin passive line (at 0 0 0) (length 2.54) (name "A1") (number "1"))
            (pin passive line (at 0 0 0) (length 2.54) (name "A2") (number "2"))
          )
        )
        (symbol "Device:LED_KRGB"
          (property "Description" "RGB LED, cathode/red/green/blue")
          (symbol "LED_KRGB_1_1"
            (pin passive line (at 0 0 0) (length 2.54) (name "K") (number "1"))
            (pin passive line (at 0 0 0) (length 2.54) (name "RA") (number "2"))
            (pin passive line (at 0 0 0) (length 2.54) (name "GA") (number "3"))
            (pin passive line (at 0 0 0) (length 2.54) (name "BA") (number "4"))
          )
        )
      )
      (symbol (lib_id "Device:D_TVS")
        (property "Reference" "D2")
        (property "Value" "SMCJ33A")
      )
      (symbol (lib_id "Device:D_Zener")
        (property "Reference" "D1")
        (property "Value" "BZT52C15")
      )
      (symbol (lib_id "Device:LED_KRGB")
        (property "Reference" "D4")
        (property "Value" "RGB_LED")
      )
    )
    "#;

    let cancel = CancellationToken::new();
    let doc = kicad_io::parse_kicad_sch_str(sch, &cancel).expect("parse sch");
    assert!(doc.lib_symbols.contains_key("Device:D_TVS"));
    assert!(doc.lib_symbols.contains_key("Device:LED_KRGB"));

    let mut proj = PcbProject {
        name: "lib_sym_test".into(),
        nets: vec![
            Net { id: 1, name: "GND".into(), hint: NetClassHint::Ground },
            Net { id: 2, name: "/VIN".into(), hint: NetClassHint::Power },
            Net { id: 3, name: "/LED_R".into(), hint: NetClassHint::Signal },
            Net { id: 4, name: "/LED_G".into(), hint: NetClassHint::Signal },
            Net { id: 5, name: "/LED_B".into(), hint: NetClassHint::Signal },
        ],
        footprints: vec![
            make_mna_fp(1, "D2", "SMCJ33A", "Device:D_TVS"),
            make_mna_fp(2, "D1", "BZT52C15", "Device:D_Zener"),
            make_mna_fp(3, "D4", "RGB_LED", "Device:LED_KRGB"),
        ],
        pads: vec![
            make_mna_pad(1, 1, "1", 1),
            make_mna_pad(2, 1, "2", 2),
            make_mna_pad(3, 2, "1", 2),
            make_mna_pad(4, 2, "2", 1),
            make_mna_pad(5, 3, "1", 1),
            make_mna_pad(6, 3, "2", 3),
            make_mna_pad(7, 3, "3", 4),
            make_mna_pad(8, 3, "4", 5),
        ],
        ..Default::default()
    };

    kicad_io::merge_schematic_into_pcb(&doc, &mut proj);
    let circuit = crate::extract_circuit_from_project(&proj);

    let d2 = circuit.components.iter().find(|c| c.reference == "D2").expect("D2");
    match d2.kind {
        crate::ExtractedKind::Diode { bidirectional, v_br, .. } => {
            assert!(bidirectional, "Device:D_TVS must be modeled as bidirectional");
            assert_eq!(v_br, Some(33.0));
        }
        _ => panic!("expected Diode for D2"),
    }
    assert!(
        circuit.warnings.iter().any(|w| w.contains("D2") && w.contains("SMCJ33A")),
        "expected BOM mismatch warning for D2, got {:?}",
        circuit.warnings
    );

    let d1 = circuit.components.iter().find(|c| c.reference == "D1").expect("D1");
    match d1.kind {
        crate::ExtractedKind::Diode { v_br, .. } => {
            assert_eq!(v_br, Some(15.0), "expected BZT52C15 Vbr = 15 V");
        }
        _ => panic!("expected Diode for D1"),
    }

    let d4 = circuit.components.iter().find(|c| c.reference == "D4").expect("D4");
    match d4.kind {
        crate::ExtractedKind::MultiDiode { common_is_cathode, common_pin_idx, .. } => {
            assert!(common_is_cathode);
            assert_eq!(d4.pins.len(), 4, "RGB LED must keep all 4 pins");
            assert_eq!(d4.pins[common_pin_idx].pin_number, "1");
        }
        _ => panic!("expected MultiDiode for D4"),
    }
}

#[test]
fn test_bms_real_board_full_coupled_sanity() {
    let pcb_path = Path::new(r"C:\Users\joki\.gemini\antigravity\scratch\bms_4s_5a\bms_4s_5a.kicad_pcb");
    if !pcb_path.exists() {
        return;
    }
    let cancel = CancellationToken::new();
    let mut project = kicad_io::parse_kicad_pcb_file(pcb_path, &cancel).expect("parse bms pcb");
    if let Some((doc, _)) = kicad_io::discover_and_load_schematics_for_pcb(pcb_path, &cancel).expect("discover sch") {
        kicad_io::merge_schematic_into_pcb(&doc, &mut project);
    }
    project.boundary_conditions = pcb_core::BoundaryConditions::auto_infer_defaults(&project);

    let mats = pcb_core::MaterialLibrary::default_engineering();
    let ctx = crate::ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    let budget = VramBudget {
        budget_bytes: 512 * 1024 * 1024,
    };
    let grid = SimGrid::build_with_context(
        Some(&ctx),
        &project,
        &mats,
        0.30,
        budget,
        &cancel,
    )
    .expect("bms grid");

    let tcfg = crate::ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            duration_s: 10.0,
            ambient_c: 25.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let res = crate::solve_coupled_thermal_with_mna(
        &ctx,
        &project,
        &grid,
        &tcfg,
        &crate::MnaConfig::default(),
        &[],
        None,
        &cancel,
    )
    .expect("bms coupled solve");

    let mna = res.mna.as_ref().expect("mna present");
    assert!(mna.converged, "BMS MNA should converge: {:?}", mna.warnings);
    assert!(
        mna.warnings.iter().any(|w| w.contains("D2") && w.contains("SMCJ33A")),
        "expected D2 BOM mismatch warning, got {:?}",
        mna.warnings
    );

    let max_pin_i = mna
        .pad_currents_a
        .values()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let d2 = project.footprint_by_ref("D2").expect("D2");
    let d2_i = mna
        .circuit_ts
        .pin(d2.id, "2")
        .and_then(|p| p.current_a.last().map(|&(_, i)| i.abs()))
        .unwrap_or(0.0);
    println!(
        "[bms-coupled] max_pin_i={max_pin_i:.3} A, D2.2={d2_i:e} A, T_max={:.2} °C",
        res.max_temp_c
    );
    assert!(max_pin_i < 10.0, "BMS max pin current unrealistic: {max_pin_i:.3} A");
    assert!(d2_i < 1e-3, "BMS D2 TVS current should be < 1 mA, got {d2_i:e} A");

    let ir = res.last_ir.as_ref().expect("ir present");
    let max_v = ir.voltage_v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let fp_temp_count = ir
        .element_metrics
        .iter()
        .filter(|(k, v)| matches!(k, pcb_core::ElementId::Footprint(_)) && v.temp_c.is_some())
        .count();
    println!(
        "[bms-coupled] max_v={max_v:.4} V, max_drop_mv={:.2}, joule={:.3} W, fp_temp_count={fp_temp_count}",
        ir.max_drop_mv, ir.total_joule_power_w
    );
    assert!(max_v <= 30.05, "IR voltage drifted above supply: {max_v:.4} V");
    assert!(ir.max_drop_mv < 1000.0, "IR drop too large: {:.2} mV", ir.max_drop_mv);
    assert!(
        ir.total_joule_power_w < 10.0,
        "Joule loss unrealistic: {:.3} W",
        ir.total_joule_power_w
    );
    assert!(res.max_temp_c < 100.0, "thermal peak unrealistic: {:.2} °C", res.max_temp_c);
    assert!(fp_temp_count > 0, "expected populated ElementId::Footprint temperatures");
}
