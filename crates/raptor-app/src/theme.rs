use egui::{Color32, Context, CornerRadius, Shadow, Stroke, Vec2, Visuals};
use pcb_core::{HexColor, UiColorSchema};

/// Converts a portable `HexColor` token to `egui::Color32`.
#[inline]
pub fn hex_to_color32(c: HexColor) -> Color32 {
    let [r, g, b, a] = c.to_rgba_u8();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Converts an `egui::Color32` back into a `HexColor` token for JSON persistence.
#[inline]
pub fn color32_to_hex(c: Color32) -> HexColor {
    HexColor::from_rgba(c.r(), c.g(), c.b(), c.a())
}

/// Applies the user-editable `UiColorSchema` live to `egui::Context` with Material Design 3
/// Dark geometry (8 px card rounding, crisp 1 px strokes, comfortable spacing).
pub fn apply_theme(ctx: &Context, schema: &UiColorSchema) {
    let bg_primary = hex_to_color32(schema.bg_primary);
    let bg_panel = hex_to_color32(schema.bg_panel);
    let bg_card = hex_to_color32(schema.bg_card);
    let bg_hover = hex_to_color32(schema.bg_hover);
    let border = hex_to_color32(schema.border_subtle);
    let accent = hex_to_color32(schema.accent_primary);
    let accent_active = hex_to_color32(schema.accent_active);
    let accent_sec = hex_to_color32(schema.accent_secondary);
    let selection_bg = hex_to_color32(schema.selection_bg);
    let text_primary = hex_to_color32(schema.text_primary);
    let text_secondary = hex_to_color32(schema.text_secondary);
    let warn = hex_to_color32(schema.status_warning);
    let err = hex_to_color32(schema.status_error);

    let mut v = Visuals::dark();
    v.dark_mode = true;
    v.override_text_color = Some(text_primary);
    v.weak_text_color = Some(text_secondary);
    v.panel_fill = bg_panel;
    v.window_fill = bg_card;
    v.extreme_bg_color = bg_primary;
    v.faint_bg_color = bg_card;
    v.text_edit_bg_color = Some(bg_primary);
    v.hyperlink_color = accent_sec;
    v.warn_fg_color = warn;
    v.error_fg_color = err;
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.window_stroke = Stroke::new(1.0, border);
    v.window_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    v.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 12,
        spread: 0,
        color: Color32::from_black_alpha(100),
    };

    v.selection.bg_fill = selection_bg;
    v.selection.stroke = Stroke::new(1.0, accent);

    // Widget state styling
    v.widgets.noninteractive.bg_fill = bg_panel;
    v.widgets.noninteractive.weak_bg_fill = bg_panel;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, border);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, text_primary);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    v.widgets.inactive.bg_fill = bg_card;
    v.widgets.inactive.weak_bg_fill = bg_card;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, border);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, text_primary);
    v.widgets.inactive.corner_radius = CornerRadius::same(6);

    v.widgets.hovered.bg_fill = bg_hover;
    v.widgets.hovered.weak_bg_fill = bg_hover;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, accent);
    v.widgets.hovered.fg_stroke = Stroke::new(1.2, text_primary);
    v.widgets.hovered.corner_radius = CornerRadius::same(6);

    v.widgets.active.bg_fill = accent_active;
    v.widgets.active.weak_bg_fill = accent_active;
    v.widgets.active.bg_stroke = Stroke::new(1.2, accent_sec);
    v.widgets.active.fg_stroke = Stroke::new(1.4, text_primary);
    v.widgets.active.corner_radius = CornerRadius::same(6);

    v.widgets.open.bg_fill = bg_hover;
    v.widgets.open.weak_bg_fill = bg_hover;
    v.widgets.open.bg_stroke = Stroke::new(1.0, accent);
    v.widgets.open.fg_stroke = Stroke::new(1.0, accent_sec);
    v.widgets.open.corner_radius = CornerRadius::same(6);

    ctx.set_visuals(v);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = Vec2::new(8.0, 6.0);
        s.spacing.button_padding = Vec2::new(10.0, 5.0);
        s.spacing.window_margin = egui::Margin::same(12);
        s.spacing.indent = 16.0;
    });
}
