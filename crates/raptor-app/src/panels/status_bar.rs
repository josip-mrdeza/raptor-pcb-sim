use crate::app::RaptorApp;
use crate::theme::hex_to_color32;
use egui::{ProgressBar, RichText, Ui};

pub fn draw_status_bar(app: &mut RaptorApp, ui: &mut Ui) {
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);
    let err = hex_to_color32(app.prefs.ui_colors.status_error);

    ui.horizontal(|ui| {
        ui.label(RichText::new(&app.status_msg).small());

        if let Some(prog) = &app.jobs.progress {
            ui.separator();
            ui.add(
                ProgressBar::new(prog.fraction)
                    .desired_width(180.0)
                    .text(format!("{} — {}", prog.stage, prog.detail)),
            );
            if ui
                .small_button(RichText::new("Cancel").color(err))
                .clicked()
            {
                app.jobs.cancel_active();
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("{:.0} FPS", app.fps_smooth))
                    .monospace()
                    .small()
                    .color(muted),
            );
            if let Some(p) = app.hovered_world_mm {
                ui.separator();
                ui.label(
                    RichText::new(format!("({:.1}, {:.1}, {:.1}) mm", p[0], p[1], p[2]))
                        .monospace()
                        .small()
                        .color(muted),
                );
            }
        });
    });
}
