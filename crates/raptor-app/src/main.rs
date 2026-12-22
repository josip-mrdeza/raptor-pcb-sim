mod app;
mod camera;
mod jobs;
mod live_sync;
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

    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--smoke-pcb") {
        let Some(pcb_arg) = args.get(pos + 1) else {
            eprintln!("Usage: raptor-app --smoke-pcb <path-to-.kicad_pcb> [--cell-mm 0.2] [--duration 30] [--sample-dt 5.0] [--ambient 25] [--vram-pct 90] [--stream]");
            std::process::exit(1);
        };
        let parse_f32_flag = |flag: &str| -> Option<f32> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .and_then(|s| s.parse::<f32>().ok())
        };
        let parse_u32_flag = |flag: &str| -> Option<u32> {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .and_then(|s| s.parse::<u32>().ok())
        };
        let cell_mm = parse_f32_flag("--cell-mm");
        let duration_s = parse_f32_flag("--duration").unwrap_or(30.0);
        let sample_dt = parse_f32_flag("--sample-dt").unwrap_or(5.0);
        let ambient_c = parse_f32_flag("--ambient").unwrap_or(25.0);
        let vram_pct = parse_u32_flag("--vram-pct").unwrap_or(90);
        let stream = args.iter().any(|a| a == "--stream");
        if let Err(err) = run_smoke_pcb(
            std::path::Path::new(pcb_arg),
            cell_mm,
            duration_s,
            sample_dt,
            ambient_c,
            vram_pct,
            stream,
        ) {
            eprintln!("SMOKE PCB FAILED: {err}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "--smoke-test") {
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
    } else if let Ok(Some((sch, files))) =
        kicad_io::discover_and_load_schematics_for_pcb(&pcb_path, &cancel)
    {
        let merged = kicad_io::merge_schematic_into_pcb(&sch, &mut project);
        println!(
            "[smoke] auto-loaded {} schematic sheet(s), merged {merged} symbols",
            files.len()
        );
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
    let grid = SimGrid::build_with_context(
        Some(&compute),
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
    let res = sim_engine::solve_coupled_thermal_with_mna(
        &compute,
        &project,
        &grid,
        &cfg,
        &sim_engine::MnaConfig::default(),
        &probes,
        Some(&tx),
        &cancel,
    )
    .map_err(|e| format!("coupled MNA+thermal solve failed: {e}"))?;
    drop(tx);
    let frame_count = rx.iter().count();
    let max_drop = res.last_ir.as_ref().map(|r| r.max_drop_mv).unwrap_or(0.0);
    let mna_pins = res
        .mna
        .as_ref()
        .map(|m| m.circuit_ts.pins.len())
        .unwrap_or(0);
    println!(
        "[smoke] coupled MNA+thermal solve ok (gpu={}): T={:.1}..{:.1} °C, max_drop={:.1} mV, {mna_pins} pin graphs, {} frames streamed",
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

/// Headless diagnostic run against any user `.kicad_pcb` (with optional sibling `.kicad_sch`),
/// reporting stackup order, parsed nets, connectors, boundary conditions, and per-net electro-thermal telemetry.
fn run_smoke_pcb(
    pcb_path: &std::path::Path,
    cell_mm_override: Option<f32>,
    duration_s: f32,
    sample_dt: f32,
    ambient_c: f32,
    vram_pct: u32,
    stream: bool,
) -> Result<(), String> {
    let cancel = CancellationToken::new();
    let compute = ComputeContext::init(pcb_core::ComputeBackendPref::AutoGpuThenCpu);
    println!(
        "[pcb-diag] compute: {} ({})",
        compute.short_badge(),
        compute.capabilities.backend_api
    );

    let mut project = kicad_io::parse_kicad_pcb_file(pcb_path, &cancel)
        .map_err(|e| format!("PCB parse failed: {e}"))?;
    if let Ok(Some((sch, files))) =
        kicad_io::discover_and_load_schematics_for_pcb(pcb_path, &cancel)
    {
        let merged = kicad_io::merge_schematic_into_pcb(&sch, &mut project);
        println!(
            "[pcb-diag] auto-loaded {} schematic sheet(s), merged {merged} symbols",
            files.len()
        );
    }

    let cu_layers: Vec<String> = project
        .stackup
        .copper_layers()
        .iter()
        .map(|l| format!("{} (z={:.3}..{:.3} mm)", l.name, l.z_bottom_mm, l.z_top_mm))
        .collect();
    println!("[pcb-diag] kicad_version={} stackup: {}", project.kicad_version, cu_layers.join(" | "));
    let rail_count = project
        .nets
        .iter()
        .filter(|n| n.hint != pcb_core::NetClassHint::Signal)
        .count();
    println!(
        "[pcb-diag] nets={} (rails={}), footprints={}, pads={}, segments={}, vias={}, zones={}",
        project.nets.len().saturating_sub(1),
        rail_count,
        project.footprints.len(),
        project.pads.len(),
        project.segments.len(),
        project.vias.len(),
        project.zones.len()
    );

    println!("[pcb-diag] connectors:");
    for fp in project.footprints.iter().filter(|f| f.is_connector()) {
        let pins: Vec<String> = project
            .pads
            .iter()
            .filter(|p| p.footprint_id == fp.id)
            .map(|p| {
                let nname = project.net_name(p.net_id);
                format!("P{}:{}", p.number, if nname.is_empty() { "NC" } else { nname })
            })
            .collect();
        println!("  {} ({}): {}", fp.reference, fp.value, pins.join(", "));
    }

    println!("[pcb-diag] auto-inferred voltage sources:");
    for vs in &project.boundary_conditions.voltage_sources {
        let pad_lbl = vs
            .pad_id
            .and_then(|pid| project.pads.iter().find(|p| p.id == pid))
            .map(|p| {
                let r = project
                    .footprints
                    .iter()
                    .find(|f| f.id == p.footprint_id)
                    .map(|f| f.reference.as_str())
                    .unwrap_or("?");
                format!("{r}.{}", p.number)
            })
            .unwrap_or_else(|| "net".into());
        println!(
            "  V: {} | net={} (#{}) | pad={} | {:.2} V",
            vs.name,
            project.net_name(vs.net_id),
            vs.net_id,
            pad_lbl,
            vs.voltage_v
        );
    }
    println!("[pcb-diag] auto-inferred current loads:");
    for ld in &project.boundary_conditions.current_loads {
        let pad_lbl = ld
            .pad_id
            .and_then(|pid| project.pads.iter().find(|p| p.id == pid))
            .map(|p| {
                let r = project
                    .footprints
                    .iter()
                    .find(|f| f.id == p.footprint_id)
                    .map(|f| f.reference.as_str())
                    .unwrap_or("?");
                format!("{r}.{}", p.number)
            })
            .unwrap_or_else(|| "net".into());
        let ret_lbl = ld
            .return_pad_id
            .and_then(|pid| project.pads.iter().find(|p| p.id == pid))
            .map(|p| {
                let r = project
                    .footprints
                    .iter()
                    .find(|f| f.id == p.footprint_id)
                    .map(|f| f.reference.as_str())
                    .unwrap_or("?");
                format!("{r}.{}", p.number)
            })
            .unwrap_or_else(|| "-".into());
        println!(
            "  I: {} | net={} (#{}) | pad={} -> ret={} | {:.2} A",
            ld.name,
            project.net_name(ld.net_id),
            ld.net_id,
            pad_lbl,
            ret_lbl,
            ld.current_a
        );
    }

    let prefs = AppPreferences::default();
    let cell_mm = cell_mm_override.unwrap_or(prefs.sim_defaults.cell_size_mm);
    let budget = VramBudget::from_capabilities(&compute.capabilities, vram_pct);
    let t_raster = std::time::Instant::now();
    let grid = SimGrid::build_with_context(
        Some(&compute),
        &project,
        &MaterialLibrary::default_engineering(),
        cell_mm,
        budget,
        &cancel,
    )
    .map_err(|e| format!("grid build failed: {e}"))?;
    let raster_s = t_raster.elapsed().as_secs_f64();
    for w in &grid.warnings {
        println!("[pcb-diag] WARNING: {w}");
    }
    println!(
        "[pcb-diag] grid: {}×{}×{} ({:.2} mm), via_links={}, raster_time={:.3} s",
        grid.nx,
        grid.ny,
        grid.num_layers,
        grid.cell_size_mm,
        grid.via_links.len(),
        raster_s
    );

    let cfg = ThermalConfig {
        env: pcb_core::ThermalEnvironment {
            ambient_c,
            duration_s,
            enable_electro_thermal_coupling: true,
            coupling_interval_s: 5.0,
            ..Default::default()
        },
        sample_interval_s: sample_dt,
        gpu_substep_batch: 128,
        ..Default::default()
    };
    let (stream_tx, stream_rx) = if stream {
        let (tx, rx) = crossbeam_channel::unbounded();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let probes = if stream {
        vec![Probe {
            id: 1,
            name: "Center".into(),
            position_mm: [
                grid.origin_mm[0] + 0.5 * grid.nx as f32 * grid.cell_size_mm,
                grid.origin_mm[1] + 0.5 * grid.ny as f32 * grid.cell_size_mm,
                grid.layer_z_mm[0],
            ],
            radius_mm: 2.5,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::PeakMax,
            enabled: true,
            color: HexColor::from_rgb(255, 160, 0),
        }]
    } else {
        Vec::new()
    };
    let t_solve = std::time::Instant::now();
    let res = solve_coupled_thermal(&compute, &grid, &cfg, &probes, stream_tx.as_ref(), &cancel)
        .map_err(|e| format!("coupled solve failed: {e}"))?;
    let solve_s = t_solve.elapsed().as_secs_f64();
    drop(stream_tx);
    if let Some(rx) = stream_rx {
        let mut total_frames = 0usize;
        let mut full_heatmaps = 0usize;
        while let Ok(snap) = rx.try_recv() {
            total_frames += 1;
            if snap.heatmap_dirty {
                full_heatmaps += 1;
            }
        }
        println!(
            "[pcb-diag] streamed {total_frames} graph frames ({full_heatmaps} full heatmap readbacks) in {solve_s:.2} s"
        );
    } else {
        println!("[pcb-diag] headless solve time: {solve_s:.2} s");
    }
    let ir = res.last_ir.as_ref().ok_or("missing IR result")?;
    println!(
        "[pcb-diag] coupled solve (gpu={}, iters={}, residual={:.2e}): T={:.2}..{:.2} °C | max_drop={:.2} mV | max_J={:.2} A/mm² | total_joule={:.3} W",
        res.used_gpu,
        ir.iterations,
        ir.residual,
        res.min_temp_c,
        res.max_temp_c,
        ir.max_drop_mv,
        ir.max_j_a_mm2,
        ir.total_joule_power_w
    );

    // Per-rail summary
    println!("[pcb-diag] per-rail telemetry:");
    for net in project
        .nets
        .iter()
        .filter(|n| n.hint != pcb_core::NetClassHint::Signal)
    {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        let mut dmax = 0.0f32;
        let mut jmax = 0.0f32;
        let mut tmax = f32::NEG_INFINITY;
        let mut p_mw = 0.0f32;
        let mut cells = 0usize;
        for i in 0..grid.cell_count() {
            if grid.copper_mask[i] != 0 && grid.net_id[i] == net.id {
                cells += 1;
                vmin = vmin.min(ir.voltage_v[i]);
                vmax = vmax.max(ir.voltage_v[i]);
                dmax = dmax.max(ir.voltage_drop_mv[i]);
                jmax = jmax.max(ir.current_density_a_mm2[i]);
                tmax = tmax.max(res.final_temp_c[i]);
                p_mw += ir.joule_power_w[i] * 1000.0;
            }
        }
        if cells > 0 {
            println!(
                "  {:<16} | V={:6.3}..{:6.3} V | drop={:7.2} mV | max_J={:6.2} A/mm² | P={:7.2} mW | Tmax={:5.2} °C | cells={}",
                net.name, vmin, vmax, dmax, jmax, p_mw, tmax, cells
            );
        }
    }
    Ok(())
}
