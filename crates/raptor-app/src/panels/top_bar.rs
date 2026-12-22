use crate::app::RaptorApp;
use crate::camera::CameraPreset;
use crate::panels::status_bar::format_eta;
use crate::theme::hex_to_color32;
use egui::{Color32, RichText, Ui};
use sim_engine::all_solvers;

pub fn draw_top_bar(app: &mut RaptorApp, ui: &mut Ui) {
    let accent = hex_to_color32(app.prefs.ui_colors.accent_primary);
    let accent_sec = hex_to_color32(app.prefs.ui_colors.accent_secondary);
    let text_muted = hex_to_color32(app.prefs.ui_colors.text_muted);
    let ok_col = hex_to_color32(app.prefs.ui_colors.status_success);
    let err_col = hex_to_color32(app.prefs.ui_colors.status_error);

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("RAPTOR PCB SIM")
                .strong()
                .size(15.0)
                .color(accent_sec),
        );
        ui.separator();

        if ui.button("Open PCB").clicked() {
            app.dialog_open_pcb(ui.ctx());
        }
        if ui.button("Attach .kicad_sch").clicked() {
            app.dialog_attach_sch(ui.ctx());
        }
        if ui.button("Demo Board").clicked() {
            app.load_demo_board(ui.ctx());
        }

        ui.separator();

        // Solver selector (Phase 1 active + Phase 2/3 roadmap slots)
        egui::ComboBox::from_id_salt("solver_selector")
            .selected_text(app.active_solver.meta().name)
            .width(245.0)
            .show_ui(ui, |ui| {
                for meta in all_solvers() {
                    let label = if meta.available {
                        meta.name.to_string()
                    } else {
                        format!("{} (planned)", meta.name)
                    };
                    let resp = ui.add_enabled(
                        meta.available,
                        egui::Button::selectable(app.active_solver == meta.id, label),
                    );
                    if resp.clicked() && meta.available {
                        app.active_solver = meta.id;
                    }
                    if meta.description.len() > 1 {
                        resp.on_hover_text(meta.description);
                    }
                }
            });

        if app.jobs.is_busy() {
            if ui
                .button(RichText::new("Cancel (Esc)").strong().color(err_col))
                .clicked()
            {
                app.jobs.cancel_active();
            }
            if let Some(prog) = &app.jobs.progress {
                let pct = (prog.fraction * 100.0).clamp(0.0, 100.0);
                let eta = format_eta(prog.eta_seconds);
                ui.label(
                    RichText::new(format!("{pct:.0}% • {eta}"))
                        .monospace()
                        .small()
                        .color(accent_sec),
                )
                .on_hover_text(format!("{} — {}", prog.stage, prog.detail));
            }
        } else {
            let can_run = app.project.is_some();
            if ui
                .add_enabled(
                    can_run,
                    egui::Button::new(RichText::new("▶ Run Sim").strong().color(Color32::BLACK))
                        .fill(accent),
                )
                .clicked()
            {
                app.start_simulation(ui.ctx());
            }
        }

        ui.separator();

        ui.toggle_value(&mut app.probe_place_mode, "⊕ Place Probe")
            .on_hover_text("Click anywhere on the 3D PCB to drop a radius-filtered probe");
        ui.toggle_value(&mut app.prefs.visual_settings.auto_ghost_on_heatmap, "Ghost Heatmap");

        if ui.small_button("Iso").clicked() {
            app.apply_camera_preset(CameraPreset::Iso);
        }
        if ui.small_button("Top").clicked() {
            app.apply_camera_preset(CameraPreset::Top);
        }
        if ui.small_button("Bot").clicked() {
            app.apply_camera_preset(CameraPreset::Bottom);
        }
        if ui.small_button("Front").clicked() {
            app.apply_camera_preset(CameraPreset::Front);
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Preferences").clicked() {
                app.show_prefs = !app.show_prefs;
            }
            let badge_col = if app.compute.is_gpu() { ok_col } else { text_muted };
            ui.label(RichText::new(app.compute.short_badge()).small().color(badge_col));
        });
    });
}
