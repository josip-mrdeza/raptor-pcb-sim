use crate::app::RaptorApp;
use crate::theme::hex_to_color32;
use egui::{ProgressBar, RichText, Ui};

/// Formats an optional ETA in seconds as a concise human-readable `EST` badge.
pub fn format_eta(eta_seconds: Option<f32>) -> String {
    let Some(secs) = eta_seconds.filter(|s| s.is_finite() && *s >= 0.0) else {
        return "EST --".to_string();
    };
    if secs < 0.5 {
        return "EST <1s".to_string();
    }
    let total_s = secs.ceil() as u64;
    if total_s < 60 {
        format!("EST {total_s}s")
    } else if total_s < 3600 {
        let m = total_s / 60;
        let s = total_s % 60;
        format!("EST {m}m {s:02}s")
    } else {
        let h = total_s / 3600;
        let m = (total_s % 3600) / 60;
        format!("EST {h}h {m:02}m")
    }
}

pub fn draw_status_bar(app: &mut RaptorApp, ui: &mut Ui) {
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);
    let accent_active = hex_to_color32(app.prefs.ui_colors.accent_active);
    let err = hex_to_color32(app.prefs.ui_colors.status_error);

    ui.horizontal(|ui| {
        if let Some(prog) = &app.jobs.progress {
            let frac = prog.fraction.clamp(0.0, 1.0);
            let pct = frac * 100.0;
            let eta = format_eta(prog.eta_seconds);
            ui.add(
                ProgressBar::new(frac)
                    .desired_width(185.0)
                    .desired_height(15.0)
                    .fill(accent_active)
                    .animate(true)
                    .text(RichText::new(format!("{pct:.0}%  •  {eta}")).small().monospace()),
            )
            .on_hover_text(format!("{} ({pct:.1}%)\n{}\n{eta}", prog.stage, prog.detail));

            if ui
                .small_button(RichText::new("Cancel").small().color(err))
                .clicked()
            {
                app.jobs.cancel_active();
            }
            ui.separator();
        }

        // Right-aligned FPS & 3D hover coordinates first in a nested right-to-left layout,
        // leaving the remaining width for a clean truncated status label that never overlaps.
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
            ui.separator();
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(&app.status_msg).small()).truncate());
            });
        });
    });
}
