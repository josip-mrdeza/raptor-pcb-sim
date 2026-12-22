mod app;
mod camera;
mod jobs;
mod panels;
mod theme;
mod viewport_3d;

use app::{RaptorApp, locate_demo_board_paths};
use pcb_core::{
    AppPreferences, CancellationToken, HexColor, MaterialLibrary, Probe, ProbeAggregation,
    ProbeScope, load_preferences, save_preferences_atomic,
};
use pcb_mesh3d::{AssemblyOptions, assemble_scene};
use sim_engine::{ComputeContext, SimGrid, ThermalConfig, VramBudget, solve_coupled_thermal};

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,wgpu_core=warn,wgpu_hal=warn,naga=warn".into()),
        )
        .init();

    if std::env::args().any(|a| a == "--smoke-test") {
        if let Err(err) = run_smoke_test() {
            eprintln!("SMOKE TEST FAILED: {err}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Raptor PCB Simulator — KiCad 10 Multiphysics")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 620.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "raptor-pcb-sim",
        options,
        Box::new(|cc| Ok(Box::new(RaptorApp::new(cc)))),
    )
}

/// Headless end-to-end verification exercising compute init, KiCad 10 PCB+SCH loading,
/// 3D assembly + BVH, coupled electro-thermal solve, radius probes, and JSON color/preset I/O.
fn run_smoke_test() -> Result<(), String> {
    let cancel = CancellationToken::new();
    let compute = ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    println!("[smoke] compute backend: {} ({})", compute.short_badge(), compute.capabilities.backend_api);

    let (pcb_path, sch_path) =
        locate_demo_board_paths().ok_or("demo board not found in samples/")?;
    let mut project = kicad_io::parse_kicad_pcb_file(&pcb_path, &cancel)
        .map_err(|e| format!("PCB parse failed: {e}"))?;
    if let Some(sp) = sch_path {
        let sch = kicad_io::parse_kicad_sch_file(&sp, &cancel)
            .map_err(|e| format!("SCH parse failed: {e}"))?;
        let merged = kicad_io::merge_schematic_into_pcb(&sch, &mut project);
        println!("[smoke] merged {merged} schematic symbols");
    }

    let mut prefs = AppPreferences::default();
    let scene = assemble_scene(&project, &prefs.ui_colors, &AssemblyOptions::default(), &cancel)
        .map_err(|e| format!("3D assembly failed: {e}"))?;
    scene.sync_footprint_sources(&mut project);
    let kicad_3d_count = scene
        .instances
        .iter()
        .filter(|i| i.source == pcb_core::ModelSource::ExternalFile)
        .count();
    println!(
        "[smoke] assembled 3D scene: {} layer meshes, {} component instances ({} authentic KiCad 3D)",
        scene.layer_meshes.len(),
        scene.instances.len(),
        kicad_3d_count
    );

    let budget = VramBudget::from_capabilities(&compute.capabilities, prefs.vram_budget_pct);
    let grid = SimGrid::build(
        &project,
        &MaterialLibrary::default_engineering(),
        prefs.sim_defaults.cell_size_mm,
        budget,
        &cancel,
    )
    .map_err(|e| format!("grid build failed: {e}"))?;
    let rails = project
        .nets
        .iter()
        .filter(|n| n.hint != pcb_core::NetClassHint::Signal)
        .count();
    let conns = project.footprints.iter().filter(|f| f.is_connector()).count();
    println!(
        "[smoke] high-res grid: {}×{}×{} ({:.2} mm) | auto-detected {rails} GND/power rails, {conns} connectors, {} pours/planes",
        grid.nx,
        grid.ny,
        grid.num_layers,
        grid.cell_size_mm,
        project.zones.len()
    );

    let q1 = project.footprint_by_ref("Q1").ok_or("missing Q1 in demo")?;
    let probes = vec![Probe {
        id: 1,
        name: "Q1".into(),
        enabled: true,
        position_mm: [q1.pos_mm[0], q1.pos_mm[1], project.stackup.total_thickness_mm],
        radius_mm: 3.5,
        scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
        aggregation: ProbeAggregation::PeakMax,
        color: prefs.ui_colors.probe_color(0),
    }];

    let (tx, rx) = crossbeam_channel::unbounded();
    let cfg = ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            duration_s: 6.0,
            enable_electro_thermal_coupling: true,
            coupling_interval_s: 3.0,
            ..Default::default()
        },
        sample_interval_s: 2.0,
        ..Default::default()
    };
    let res = solve_coupled_thermal(&compute, &grid, &cfg, &probes, Some(&tx), &cancel)
        .map_err(|e| format!("coupled solve failed: {e}"))?;
    drop(tx);
    let frame_count = rx.iter().count();
    let max_drop = res.last_ir.as_ref().map(|r| r.max_drop_mv).unwrap_or(0.0);
    println!(
        "[smoke] coupled solve ok (gpu={}): T={:.1}..{:.1} °C, max_drop={:.1} mV, {} frames streamed",
        res.used_gpu, res.min_temp_c, res.max_temp_c, max_drop, frame_count
    );

    // Verify editable JSON color schema roundtrip in a temporary file.
    let tmp_prefs = std::env::temp_dir().join("raptor_smoke_presets.json");
    prefs.ui_colors.accent_primary = HexColor::from_rgb(0x9D, 0x4E, 0xDD);
    prefs.save_named_preset("Smoke Preset");
    save_preferences_atomic(&tmp_prefs, &prefs).map_err(|e| e.to_string())?;
    let loaded = load_preferences(&tmp_prefs).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp_prefs);
    if loaded.ui_colors.accent_primary != HexColor::from_rgb(0x9D, 0x4E, 0xDD) {
        return Err("color schema hex roundtrip mismatch".into());
    }
    println!("[smoke] JSON color schema & preset roundtrip ok");
    Ok(())
}
