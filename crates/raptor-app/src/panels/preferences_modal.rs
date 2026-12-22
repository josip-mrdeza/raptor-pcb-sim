use crate::app::{PrefsTab, RaptorApp};
use crate::theme::{color32_to_hex, hex_to_color32};
use egui::{RichText, ScrollArea, Ui};
use pcb_core::{ColormapKind, ComputeBackendPref, HexColor, UiColorSchema};

pub fn draw_preferences_modal(app: &mut RaptorApp, ctx: &egui::Context) {
    if !app.show_prefs {
        return;
    }

    let mut open = app.show_prefs;
    egui::Window::new("Preferences & JSON Presets")
        .open(&mut open)
        .default_width(640.0)
        .default_height(520.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut app.prefs_tab, PrefsTab::ThemeColors, "Theme & Colors");
                ui.selectable_value(&mut app.prefs_tab, PrefsTab::Presets, "JSON Presets");
                ui.selectable_value(&mut app.prefs_tab, PrefsTab::ComputeSolver, "Compute & Solver");
            });
            ui.separator();

            ScrollArea::vertical().max_height(400.0).show(ui, |ui| match app.prefs_tab {
                PrefsTab::ThemeColors => draw_theme_colors_tab(app, ui, ctx),
                PrefsTab::Presets => draw_presets_tab(app, ui, ctx),
                PrefsTab::ComputeSolver => draw_compute_tab(app, ui, ctx),
            });

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Save Preferences JSON").clicked() {
                    app.save_prefs();
                }
                if ui.button("Reload JSON from Disk").clicked() {
                    app.reload_prefs(ctx);
                }
                ui.label(
                    RichText::new(format!(
                        "{} ({})",
                        app.presets_path.display(),
                        if app.is_portable_prefs {
                            "portable"
                        } else {
                            "user config fallback"
                        }
                    ))
                    .small(),
                );
            });
        });

    app.show_prefs = open;
}

fn draw_theme_colors_tab(app: &mut RaptorApp, ui: &mut Ui, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        ui.label("Built-in Schema:");
        for &name in UiColorSchema::builtin_names() {
            if ui
                .selectable_label(app.prefs.active_theme_name == name, name)
                .clicked()
                && let Some(schema) = UiColorSchema::builtin_by_name(name)
            {
                app.prefs.ui_colors = schema;
                app.prefs.active_theme_name = name.to_string();
                crate::theme::apply_theme(ctx, &app.prefs.ui_colors);
            }
        }
    });
    ui.label(
        RichText::new("All colors are stored as editable hex strings inside raptor_presets.json.")
            .small(),
    );
    ui.separator();

    let mut changed = false;
    let edit_color = |ui: &mut Ui, label: &str, color: &mut HexColor, changed: &mut bool| {
        ui.horizontal(|ui| {
            let mut c32 = hex_to_color32(*color);
            if ui.color_edit_button_srgba(&mut c32).changed() {
                *color = color32_to_hex(c32);
                *changed = true;
            }
            ui.label(label);
            ui.label(RichText::new(color.to_hex_string()).monospace().small());
        });
    };

    ui.columns(2, |cols| {
        cols[0].label(RichText::new("UI Surfaces & Accents").strong());
        edit_color(&mut cols[0], "Primary Background", &mut app.prefs.ui_colors.bg_primary, &mut changed);
        edit_color(&mut cols[0], "Panel Background", &mut app.prefs.ui_colors.bg_panel, &mut changed);
        edit_color(&mut cols[0], "Card Background", &mut app.prefs.ui_colors.bg_card, &mut changed);
        edit_color(&mut cols[0], "Hover Fill", &mut app.prefs.ui_colors.bg_hover, &mut changed);
        edit_color(&mut cols[0], "Subtle Border", &mut app.prefs.ui_colors.border_subtle, &mut changed);
        edit_color(&mut cols[0], "Primary Accent", &mut app.prefs.ui_colors.accent_primary, &mut changed);
        edit_color(&mut cols[0], "Active Accent", &mut app.prefs.ui_colors.accent_active, &mut changed);
        edit_color(&mut cols[0], "Secondary Accent", &mut app.prefs.ui_colors.accent_secondary, &mut changed);
        edit_color(&mut cols[0], "Selection Fill", &mut app.prefs.ui_colors.selection_bg, &mut changed);

        cols[1].label(RichText::new("Text, Status & Viewport").strong());
        edit_color(&mut cols[1], "Text Primary", &mut app.prefs.ui_colors.text_primary, &mut changed);
        edit_color(&mut cols[1], "Text Secondary", &mut app.prefs.ui_colors.text_secondary, &mut changed);
        edit_color(&mut cols[1], "Text Muted", &mut app.prefs.ui_colors.text_muted, &mut changed);
        edit_color(&mut cols[1], "Success", &mut app.prefs.ui_colors.status_success, &mut changed);
        edit_color(&mut cols[1], "Warning", &mut app.prefs.ui_colors.status_warning, &mut changed);
        edit_color(&mut cols[1], "Error", &mut app.prefs.ui_colors.status_error, &mut changed);
        edit_color(&mut cols[1], "Viewport Top", &mut app.prefs.ui_colors.viewport_bg_top, &mut changed);
        edit_color(&mut cols[1], "Viewport Bottom", &mut app.prefs.ui_colors.viewport_bg_bottom, &mut changed);
    });

    ui.separator();
    ui.label(RichText::new("PCB Layer Colors (Rebuild 3D to apply)").strong());
    ui.horizontal_wrapped(|ui| {
        for (layer_name, hex) in &mut app.prefs.ui_colors.layer_colors {
            let mut c32 = hex_to_color32(*hex);
            if ui.color_edit_button_srgba(&mut c32).changed() {
                *hex = color32_to_hex(c32);
                changed = true;
            }
            ui.label(layer_name);
        }
    });

    ui.separator();
    ui.label(RichText::new("Scientific Heatmap Colormap").strong());
    ui.horizontal(|ui| {
        for &cm in ColormapKind::ALL {
            if ui
                .selectable_value(&mut app.prefs.visual_settings.colormap, cm, cm.label())
                .changed()
            {
                app.refresh_heatmap_texture();
            }
        }
    });

    if changed {
        crate::theme::apply_theme(ctx, &app.prefs.ui_colors);
    }
}

fn draw_presets_tab(app: &mut RaptorApp, ui: &mut Ui, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        ui.label("Preset Name:");
        ui.text_edit_singleline(&mut app.new_preset_name);
        if ui.button("Save Current as Preset").clicked() && !app.new_preset_name.trim().is_empty() {
            let name = app.new_preset_name.trim().to_string();
            app.prefs.save_named_preset(name.clone());
            app.save_prefs();
            app.status_msg = format!("Saved preset '{name}'");
        }
    });
    ui.separator();

    let names: Vec<String> = app.prefs.presets.keys().cloned().collect();
    let mut load_name = None;
    let mut del_name = None;
    for name in names {
        ui.horizontal(|ui| {
            ui.label(RichText::new(&name).strong());
            if ui.small_button("Load").clicked() {
                load_name = Some(name.clone());
            }
            if ui.small_button("Delete").clicked() {
                del_name = Some(name.clone());
            }
        });
    }
    if let Some(n) = load_name {
        app.prefs.apply_named_preset(&n);
        crate::theme::apply_theme(ctx, &app.prefs.ui_colors);
        app.refresh_heatmap_texture();
        app.status_msg = format!("Loaded preset '{n}'");
    }
    if let Some(n) = del_name {
        app.prefs.delete_named_preset(&n);
        app.save_prefs();
        app.status_msg = format!("Deleted preset '{n}'");
    }

    ui.separator();
    ui.horizontal(|ui| {
        if ui.button("Import JSON File…").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("JSON", &["json"])
                .pick_file()
        {
            match pcb_core::load_preferences(&path) {
                Ok(p) => {
                    app.prefs = p;
                    crate::theme::apply_theme(ctx, &app.prefs.ui_colors);
                    app.status_msg = format!("Imported preferences from {}", path.display());
                }
                Err(e) => app.status_msg = format!("Import failed: {e}"),
            }
        }
        if ui.button("Export JSON File…").clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_file_name("raptor_presets.json")
                .add_filter("JSON", &["json"])
                .save_file()
        {
            match pcb_core::save_preferences_atomic(&path, &app.prefs) {
                Ok(()) => app.status_msg = format!("Exported preferences to {}", path.display()),
                Err(e) => app.status_msg = format!("Export failed: {e}"),
            }
        }
        if ui.button("Reset Defaults").clicked() {
            app.prefs = pcb_core::AppPreferences::default();
            crate::theme::apply_theme(ctx, &app.prefs.ui_colors);
            app.status_msg = "Reset preferences to defaults".into();
        }
    });
}

fn draw_compute_tab(app: &mut RaptorApp, ui: &mut Ui, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        ui.label("Compute Backend:");
        egui::ComboBox::from_id_salt("backend_pref")
            .selected_text(app.prefs.compute_backend.label())
            .width(230.0)
            .show_ui(ui, |ui| {
                for &pref in ComputeBackendPref::ALL {
                    if ui
                        .selectable_value(&mut app.prefs.compute_backend, pref, pref.label())
                        .changed()
                    {
                        app.reinit_compute();
                    }
                }
            });
    });
    ui.label(
        RichText::new(format!(
            "Active: {} ({})",
            app.compute.capabilities.device_name, app.compute.capabilities.backend_api
        ))
        .small(),
    );

    ui.add(egui::Slider::new(&mut app.prefs.vram_budget_pct, 10..=90).text("VRAM Cap [%]"));
    ui.add(egui::Slider::new(&mut app.prefs.sim_defaults.cell_size_mm, 0.05..=2.0).text("Grid Cell [mm]"));
    if let Some(proj) = &app.project {
        let (mn, mx) = proj.board_bounds_mm();
        let dx = app.prefs.sim_defaults.cell_size_mm.max(0.05);
        let nx = ((mx[0] - mn[0]) / dx).ceil() as usize;
        let ny = ((mx[1] - mn[1]) / dx).ceil() as usize;
        let nl = proj.copper_layer_count().max(1);
        ui.label(
            RichText::new(format!("Est. Grid: {nx}×{ny}×{nl} ({} cells)", nx * ny * nl)).small(),
        );
    }
    ui.add(egui::Slider::new(&mut app.prefs.sim_defaults.thermal_duration_s, 2.0..=180.0).text("Thermal Duration [s]"));
    ui.add(egui::Slider::new(&mut app.prefs.sim_defaults.thermal_ambient_c, -20.0..=85.0).text("Ambient [°C]"));
    ui.add(egui::Slider::new(&mut app.prefs.sim_defaults.sample_interval_s, 0.1..=5.0).text("Graph Sample dt [s]"));
    ui.checkbox(
        &mut app.prefs.sim_defaults.enable_electro_thermal_coupling,
        "2-Way Electro-Thermal Coupling (σ(T))",
    );
    ui.separator();
    ui.label(RichText::new("Transient RLC Circuit Solver (MNA)").strong());
    ui.checkbox(
        &mut app.prefs.sim_defaults.mna_start_from_dc_op,
        "Start from DC Operating Point (pre-charged steady state)",
    )
    .on_hover_text("Unchecked = Zero-State Inrush so RC/RL/LC startup curves appear immediately.");
    ui.add(
        egui::Slider::new(&mut app.prefs.sim_defaults.mna_source_rise_us, 0.0..=500.0)
            .text("Source Rise Time [µs]"),
    );
    ui.add(
        egui::Slider::new(&mut app.prefs.sim_defaults.mna_transient_window_ms, 0.0..=500.0)
            .text("RLC Window [ms] (0 = Auto)"),
    );
    ui.separator();
    ui.label(RichText::new("KiCad 3D Model Search Paths").strong());
    let mut del_idx = None;
    for (idx, p) in app.prefs.kicad_3d_search_paths.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.text_edit_singleline(p);
            if ui.small_button("×").clicked() {
                del_idx = Some(idx);
            }
        });
    }
    if let Some(i) = del_idx {
        app.prefs.kicad_3d_search_paths.remove(i);
    }
    ui.horizontal(|ui| {
        if ui.small_button("+ Add Path").clicked() {
            app.prefs.kicad_3d_search_paths.push(String::new());
        }
        if ui.small_button("Browse Folder…").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            app.prefs
                .kicad_3d_search_paths
                .push(dir.to_string_lossy().to_string());
        }
        if ui.small_button("Auto-Detect KiCad").clicked() {
            let found = pcb_core::discover_kicad_3d_search_paths();
            app.status_msg = format!("Discovered {} KiCad 3D search path(s).", found.len());
            app.prefs.kicad_3d_search_paths = found;
        }
        if ui.small_button("Rebuild 3D").clicked() {
            app.rebuild_scene(ctx);
        }
    });
}
