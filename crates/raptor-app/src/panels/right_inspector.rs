use crate::app::{GraphTabMode, PinGraphMetric, RaptorApp, RightTab};
use crate::theme::hex_to_color32;
use egui::{Color32, RichText, ScrollArea, Stroke, Ui};
use egui_plot::{Corner, Legend, Line, Plot, PlotPoints};
use pcb_core::{
    ElementId, ElementWaveform, FieldQuantity, PinWaveform, downsample_lttb, export_csv,
    export_pin_csv,
};

pub fn draw_right_inspector(app: &mut RaptorApp, ui: &mut Ui) {
    let accent = hex_to_color32(app.prefs.ui_colors.accent_primary);

    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut app.right_tab,
            RightTab::TimeGraphs,
            RichText::new("📈 Time Graphs").strong(),
        );
        ui.selectable_value(
            &mut app.right_tab,
            RightTab::Inspector,
            RichText::new("🔍 Inspector").strong(),
        );
    });
    ui.separator();

    match app.right_tab {
        RightTab::TimeGraphs => draw_time_graphs_tab(app, ui, accent),
        RightTab::Inspector => draw_inspector_tab(app, ui, accent),
    }
}

fn draw_time_graphs_tab(app: &mut RaptorApp, ui: &mut Ui, accent: egui::Color32) {
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);

    // Mode toggle: spatial Probes vs. expanded Selected Element Pin Graphs
    ui.horizontal(|ui| {
        ui.selectable_value(&mut app.graph_tab_mode, GraphTabMode::Probes, "📍 Probes");
        ui.selectable_value(
            &mut app.graph_tab_mode,
            GraphTabMode::SelectedElement,
            "🔌 Selected Element",
        );
    });
    ui.separator();

    if app.graph_tab_mode == GraphTabMode::SelectedElement {
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_selected_element_graphs(app, ui, accent, muted, 155.0, false);
            });
        return;
    }

    ui.horizontal(|ui| {
        ui.label("Field:");
        egui::ComboBox::from_id_salt("graph_qty")
            .selected_text(format!(
                "{} [{}]",
                app.active_field.label(),
                app.active_field.unit()
            ))
            .width(175.0)
            .show_ui(ui, |ui| {
                for &q in FieldQuantity::ALL {
                    if ui
                        .selectable_value(
                            &mut app.active_field,
                            q,
                            format!("{} [{}]", q.label(), q.unit()),
                        )
                        .changed()
                    {
                        app.show_heatmap_overlay = true;
                        app.refresh_heatmap_texture();
                    }
                }
            });
    });

    ui.horizontal(|ui| {
        if ui.small_button("Export CSV").clicked() {
            let csv = export_csv(&app.time_series, &app.probes);
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name("raptor_probe_timeseries.csv")
                .add_filter("CSV", &["csv"])
                .save_file()
            {
                match std::fs::write(&path, csv) {
                    Ok(()) => app.status_msg = format!("Exported CSV to {}", path.display()),
                    Err(e) => app.status_msg = format!("CSV export failed: {e}"),
                }
            }
        }
        if ui.small_button("Clear").clicked() {
            app.time_series.clear();
        }
        if app.circuit_ts.electrical_transient_end_s > 0.0 {
            ui.toggle_value(&mut app.pin_graph_zoom_transient, "RLC Zoom")
                .on_hover_text("Toggle between the RLC electrical transient window and full simulation duration");
        }
    });

    if !app.circuit_ts.circuit_summary.is_empty() {
        ui.label(
            RichText::new(format!("MNA: {}", app.circuit_ts.circuit_summary))
                .small()
                .color(muted),
        );
    }

    let qty = app.active_field;
    let plot_h = (ui.available_height() * 0.56).clamp(200.0, 420.0);
    let t_cap = (app.pin_graph_zoom_transient
        && app.circuit_ts.electrical_transient_end_s > 0.0
        && matches!(qty, FieldQuantity::CurrentA | FieldQuantity::VoltageV))
    .then_some(app.circuit_ts.electrical_transient_end_s);
    let max_t = t_cap.unwrap_or_else(|| {
        app.probes
            .iter()
            .filter(|p| p.enabled)
            .filter_map(|p| app.time_series.get(p.id, qty).last().map(|&(t, _)| t))
            .fold(0.0f64, f64::max)
    });
    let (t_scale, t_unit) = time_axis_scale(max_t);

    Plot::new("raptor_probe_time_plot")
        .height(plot_h)
        .legend(Legend::default().position(Corner::LeftTop))
        .x_axis_label(format!("Time [{t_unit}]"))
        .y_axis_label(format!("{} [{}]", qty.label(), qty.unit()))
        .show(ui, |plot_ui| {
            for probe in &app.probes {
                if !probe.enabled {
                    continue;
                }
                let raw = app.time_series.get(probe.id, qty);
                if raw.is_empty() {
                    continue;
                }
                let pts = filter_and_scale(raw, t_cap, t_scale);
                let color = hex_to_color32(probe.color);
                plot_ui.line(
                    Line::new(
                        format!("{} ({:.1}mm)", probe.name, probe.radius_mm),
                        pts,
                    )
                    .color(color)
                    .width(2.2),
                );
            }
        });

    ui.separator();
    ui.label(RichText::new("Live Probe Readouts").strong().color(accent));

    ScrollArea::vertical().show(ui, |ui| {
        if app.probes.is_empty() {
            ui.label(RichText::new("No probes placed.").small().color(muted));
            return;
        }
        for probe in &app.probes {
            let color = hex_to_color32(probe.color);
            let latest = app.time_series.latest_value(probe.id, qty);
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(rect, 2.0, color);
                let val_str = latest
                    .map(|v| format!("{v:.3} {}", qty.unit()))
                    .unwrap_or_else(|| "—".to_string());
                ui.label(format!("{}:", probe.name));
                ui.label(
                    RichText::new(val_str)
                        .monospace()
                        .strong()
                        .color(if probe.enabled { color } else { muted }),
                );
            });
        }

        ui.separator();
        ui.label(RichText::new("Heatmap Layer").small().color(muted));
        let layer_count = app
            .project
            .as_ref()
            .map(|p| p.copper_layer_count().max(1))
            .unwrap_or(1);
        if ui
            .add(
                egui::Slider::new(&mut app.heatmap_layer_idx, 0..=layer_count - 1)
                    .prefix("Copper Layer "),
            )
            .changed()
        {
            app.refresh_heatmap_texture();
        }
        ui.painter().hline(
            ui.max_rect().x_range(),
            ui.cursor().top(),
            Stroke::new(0.5, muted.linear_multiply(0.3)),
        );
    });
}

fn draw_inspector_tab(app: &mut RaptorApp, ui: &mut Ui, accent: egui::Color32) {
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);

    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        let Some(selected) = app.selected else {
            ui.label(
                RichText::new("Click any component, pad, trace, via, zone, or probe in the 3D viewport to inspect all properties and live simulation metrics.")
                    .color(muted),
            );
            draw_boundary_summary(app, ui, accent);
            return;
        };

        ui.label(
            RichText::new(format!("{} — {:?}", selected.category_label(), selected))
                .strong()
                .color(accent),
        );
        ui.separator();

        // Live simulated telemetry for selected element
        if let Some(m) = app.element_metrics.get(&selected) {
            ui.group(|ui| {
                ui.label(RichText::new("Simulation Readouts").strong());
                if let Some(t) = m.temp_c {
                    ui.label(format!("Peak Temp: {t:.2} °C"));
                }
                if let Some(v) = m.voltage_v {
                    ui.label(format!("Voltage: {v:.4} V"));
                }
                if let Some(dv) = m.voltage_drop_mv {
                    ui.label(format!("Voltage Drop: {dv:.2} mV"));
                }
                if let Some(i_a) = m.current_a {
                    if i_a.abs() >= 1.0 {
                        ui.label(format!("Current: {i_a:.3} A"));
                    } else {
                        ui.label(format!("Current: {:.1} mA", i_a * 1000.0));
                    }
                }
                if let Some(pk) = m.peak_current_a
                    && pk > m.current_a.unwrap_or(0.0).abs() * 1.15 + 0.005
                {
                    if pk >= 1.0 {
                        ui.label(format!("Peak Transient: {pk:.3} A"));
                    } else {
                        ui.label(format!("Peak Transient: {:.1} mA", pk * 1000.0));
                    }
                }
                if let Some(j) = m.current_density_a_mm2 {
                    ui.label(format!("Current Density: {j:.2} A/mm²"));
                }
                if let Some(p) = m.power_loss_mw {
                    ui.label(format!("Power Loss: {p:.3} mW"));
                }
            });
        }

        // Interactive deduplicated pin/element waveform graphs right inside Inspector
        draw_selected_element_graphs(app, ui, accent, muted, 115.0, true);

        // Editable element properties
        match selected {
            ElementId::Footprint(fid) => {
                // Show extracted MNA electrical model badge before borrowing mutably
                let model_badge = app.project.as_ref().and_then(|proj| {
                    proj.footprints
                        .iter()
                        .find(|f| f.id == fid)
                        .and_then(|fp| sim_engine::describe_footprint_electrical_model(proj, fp))
                });
                if let Some(badge) = model_badge {
                    ui.label(RichText::new(format!("Model: {badge}")).small().color(accent));
                }
                if let Some(fp) = app
                    .project
                    .as_mut()
                    .and_then(|p| p.footprints.iter_mut().find(|f| f.id == fid))
                {
                    egui::Grid::new("fp_props").num_columns(2).show(ui, |ui| {
                        ui.label("Reference");
                        ui.label(RichText::new(&fp.reference).strong());
                        ui.end_row();
                        ui.label("Value");
                        ui.text_edit_singleline(&mut fp.value);
                        ui.end_row();
                        if let Some(sym) = &fp.symbol_lib_id {
                            ui.label("Symbol");
                            ui.label(sym);
                            ui.end_row();
                        }
                        ui.label("Footprint");
                        ui.label(&fp.library_id);
                        ui.end_row();
                        ui.label("Layer");
                        ui.label(&fp.layer_name);
                        ui.end_row();
                        ui.label("Position [mm]");
                        ui.label(format!("({:.2}, {:.2})", fp.pos_mm[0], fp.pos_mm[1]));
                        ui.end_row();
                        ui.label("Rotation [°]");
                        ui.label(format!("{:.1}", fp.rotation_deg));
                        ui.end_row();
                        ui.label("3D Model Source");
                        ui.label(fp.model_source.badge());
                        ui.end_row();
                        ui.label("TDP Power [W]");
                        ui.add(egui::DragValue::new(&mut fp.power_dissipation_w).speed(0.05).range(0.0..=100.0));
                        ui.end_row();
                        // Inline electrical parasitic / MOSFET state overrides for MNA transient runs
                        let ref_pfx: String = fp
                            .reference
                            .chars()
                            .take_while(|c| c.is_ascii_alphabetic())
                            .collect::<String>()
                            .to_ascii_uppercase();
                        let sym_low = fp.symbol_lib_id.as_deref().unwrap_or("").to_ascii_lowercase();
                        let param_key = if ref_pfx == "C" || sym_low.starts_with("device:c") {
                            Some(("ESR [Ω]", "ESR"))
                        } else if ref_pfx == "L"
                            || ref_pfx == "FB"
                            || sym_low.starts_with("device:l")
                            || sym_low.contains("ferrite")
                        {
                            Some(("DCR [Ω]", "DCR"))
                        } else if ref_pfx == "Q" || sym_low.contains("transistor_fet") {
                            Some(("Rds_on [Ω]", "Rds_on"))
                        } else {
                            None
                        };
                        if let Some((lbl, key)) = param_key {
                            ui.label(lbl);
                            let mut val = fp.properties.get(key).cloned().unwrap_or_default();
                            if ui.text_edit_singleline(&mut val).changed() {
                                if val.trim().is_empty() {
                                    fp.properties.remove(key);
                                } else {
                                    fp.properties.insert(key.to_string(), val);
                                }
                            }
                            ui.end_row();
                        }
                        if ref_pfx == "Q" || sym_low.contains("transistor_fet") {
                            ui.label("Gate Mode");
                            let cur_state = fp
                                .properties
                                .get("Sim.State")
                                .map(|s| s.to_ascii_uppercase())
                                .unwrap_or_else(|| "AUTO".to_string());
                            let mut sel = cur_state.clone();
                            egui::ComboBox::from_id_salt(("mosfet_state", fid))
                                .selected_text(&sel)
                                .width(90.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut sel, "AUTO".to_string(), "AUTO");
                                    ui.selectable_value(&mut sel, "ON".to_string(), "ON");
                                    ui.selectable_value(&mut sel, "OFF".to_string(), "OFF");
                                });
                            if sel != cur_state {
                                if sel == "AUTO" {
                                    fp.properties.remove("Sim.State");
                                } else {
                                    fp.properties.insert("Sim.State".to_string(), sel);
                                }
                            }
                            ui.end_row();
                        }
                        ui.label("DNP");
                        ui.checkbox(&mut fp.dnp, "");
                        ui.end_row();
                    });
                    if !fp.properties.is_empty() {
                        ui.separator();
                        ui.label(RichText::new("Custom KiCad Properties").strong());
                        for (k, v) in &fp.properties {
                            ui.label(format!("{k}: {v}"));
                        }
                    }
                }
                // Pins & Attach Source / Load table for the selected footprint
                let fp_pins: Vec<(u32, String, u32, String)> = app
                    .project
                    .as_ref()
                    .map(|p| {
                        p.pads
                            .iter()
                            .filter(|pd| pd.footprint_id == fid)
                            .map(|pd| (pd.id, pd.number.clone(), pd.net_id, p.net_name(pd.net_id).to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let fp_ref = app
                    .project
                    .as_ref()
                    .and_then(|p| p.footprints.iter().find(|f| f.id == fid))
                    .map(|f| f.reference.clone())
                    .unwrap_or_default();
                if !fp_pins.is_empty() {
                    ui.separator();
                    ui.label(RichText::new("Pins & Attach Source / Load").strong());
                    let mut attach_v = None;
                    let mut attach_i = None;
                    for (pad_id, num, net_id, net_name) in &fp_pins {
                        ui.horizontal(|ui| {
                            ui.label(format!("Pin {num}: {net_name}"));
                            if ui.small_button("+V").clicked() {
                                let v = pcb_core::guess_rail_voltage(net_name).unwrap_or(5.0);
                                attach_v = Some((*net_id, *pad_id, v, format!("{fp_ref}.{num} {net_name}")));
                            }
                            if ui.small_button("+I").clicked() {
                                attach_i = Some((*net_id, *pad_id, format!("{fp_ref}.{num} {net_name}")));
                            }
                        });
                    }
                    if let Some((nid, pid, v, name)) = attach_v {
                        app.attach_voltage_source(nid, Some(fid), Some(pid), v, name);
                    }
                    if let Some((nid, pid, name)) = attach_i {
                        let ret = app.project.as_ref().and_then(|p| {
                            p.pads
                                .iter()
                                .find(|pd| {
                                    pd.footprint_id == fid
                                        && pd.id != pid
                                        && p.nets
                                            .iter()
                                            .find(|n| n.id == pd.net_id)
                                            .is_some_and(|n| n.hint == pcb_core::NetClassHint::Ground)
                                })
                                .map(|pd| pd.id)
                        });
                        app.attach_current_load(nid, Some(fid), Some(pid), ret, false, 1.0, name);
                    }
                }
            }
            ElementId::Segment(sid) => {
                if let Some(proj) = &app.project
                    && let Some(seg) = proj.segments.iter().find(|s| s.id == sid)
                {
                    ui.label(format!("Layer: {}", seg.layer_name));
                    ui.label(format!("Net: {} (#{})", proj.net_name(seg.net_id), seg.net_id));
                    ui.label(format!("Width: {:.3} mm", seg.width_mm));
                    ui.label(format!("Length: {:.3} mm", seg.length_mm()));
                    ui.label(format!("Start: ({:.2}, {:.2})", seg.start_mm[0], seg.start_mm[1]));
                    ui.label(format!("End: ({:.2}, {:.2})", seg.end_mm[0], seg.end_mm[1]));
                }
            }
            ElementId::Via(vid) => {
                if let Some(proj) = &app.project
                    && let Some(v) = proj.vias.iter().find(|v| v.id == vid)
                {
                    ui.label(format!("Net: {} (#{})", proj.net_name(v.net_id), v.net_id));
                    ui.label(format!("Span: {} → {}", v.start_layer, v.end_layer));
                    ui.label(format!("Pad / Drill: {:.3} / {:.3} mm", v.size_mm, v.drill_mm));
                    ui.label(format!("Plating: {:.3} mm", v.plating_thickness_mm));
                    ui.label(format!("Position: ({:.2}, {:.2})", v.pos_mm[0], v.pos_mm[1]));
                }
            }
            ElementId::Pad(pid) => {
                let mut attach_v = None;
                let mut attach_i = None;
                if let Some(proj) = &app.project
                    && let Some(p) = proj.pads.iter().find(|p| p.id == pid)
                {
                    let nname = proj.net_name(p.net_id).to_string();
                    ui.label(format!("Pad #: {}", p.number));
                    ui.label(format!("Net: {nname} (#{})", p.net_id));
                    ui.label(format!("Size: {:.2} × {:.2} mm", p.size_mm[0], p.size_mm[1]));
                    ui.label(format!("Layers: {}", p.layers.join(", ")));
                    ui.horizontal(|ui| {
                        if ui.button("+ Attach Voltage Source").clicked() {
                            let v = pcb_core::guess_rail_voltage(&nname).unwrap_or(5.0);
                            attach_v = Some((p.net_id, p.footprint_id, v, format!("Pad {} ({nname})", p.number)));
                        }
                        if ui.button("+ Attach Current Source/Load").clicked() {
                            attach_i = Some((p.net_id, p.footprint_id, format!("Pad {} ({nname})", p.number)));
                        }
                    });
                }
                if let Some((nid, fid, v, name)) = attach_v {
                    app.attach_voltage_source(nid, Some(fid), Some(pid), v, name);
                }
                if let Some((nid, fid, name)) = attach_i {
                    app.attach_current_load(nid, Some(fid), Some(pid), None, false, 1.0, name);
                }
            }
            ElementId::Zone(zid) => {
                if let Some(proj) = &app.project
                    && let Some(z) = proj.zones.iter().find(|z| z.id == zid)
                {
                    let hint = proj
                        .nets
                        .iter()
                        .find(|n| n.id == z.net_id)
                        .map(|n| format!("{:?}", n.hint))
                        .unwrap_or_else(|| "Signal".to_string());
                    ui.label(format!("Layer: {}", z.layer_name));
                    ui.label(format!("Net: {} (#{}) [{hint}]", z.net_name, z.net_id));
                    ui.label(format!("Copper Area: {:.1} mm²", z.area_mm2()));
                    ui.label(format!("Filled Polygons: {}", z.filled_polygons.len()));
                    let mut vis = !app.hidden_zones.contains(&zid);
                    if ui.checkbox(&mut vis, "Visible in 3D").changed() {
                        if vis {
                            app.hidden_zones.remove(&zid);
                        } else {
                            app.hidden_zones.insert(zid);
                        }
                    }
                }
            }
            ElementId::Probe(pid) => {
                if let Some(p) = app.probes.iter_mut().find(|p| p.id == pid) {
                    ui.text_edit_singleline(&mut p.name);
                    ui.add(egui::Slider::new(&mut p.radius_mm, 0.2..=15.0).text("Radius [mm]"));
                    ui.label(format!(
                        "Pos: ({:.2}, {:.2}, {:.2}) mm",
                        p.position_mm[0], p.position_mm[1], p.position_mm[2]
                    ));
                    ui.label(format!("Scope: {}", p.scope.label()));
                }
            }
            ElementId::BoardSubstrate => {
                if let Some(proj) = &app.project {
                    ui.label(format!("Board: {}", proj.name));
                    ui.label(format!("KiCad Version: {}", proj.kicad_version));
                    ui.label(format!("Thickness: {:.3} mm", proj.stackup.total_thickness_mm));
                    ui.label(format!("Copper Layers: {}", proj.copper_layer_count()));
                    ui.label(format!("Embedded Files: {}", proj.embedded_assets.len()));
                }
            }
            ElementId::Arc(aid) => {
                if let Some(proj) = &app.project
                    && let Some(arc) = proj.arcs.iter().find(|a| a.id == aid)
                {
                    ui.label(format!("Layer: {}", arc.layer_name));
                    ui.label(format!("Net: {} (#{})", proj.net_name(arc.net_id), arc.net_id));
                    ui.label(format!("Width: {:.3} mm", arc.width_mm));
                    ui.label(format!("Start: ({:.2}, {:.2})", arc.start_mm[0], arc.start_mm[1]));
                    ui.label(format!("Mid: ({:.2}, {:.2})", arc.mid_mm[0], arc.mid_mm[1]));
                    ui.label(format!("End: ({:.2}, {:.2})", arc.end_mm[0], arc.end_mm[1]));
                }
            }
        }

        ui.separator();
        draw_boundary_summary(app, ui, accent);
    });
}

fn draw_boundary_summary(app: &mut RaptorApp, ui: &mut Ui, accent: egui::Color32) {
    let Some(proj) = app.project.as_mut() else {
        return;
    };
    ui.label(RichText::new("Boundary Conditions").strong().color(accent));
    let mut del_vs = None;
    let mut del_ld = None;
    for (idx, vs) in proj
        .boundary_conditions
        .voltage_sources
        .iter_mut()
        .enumerate()
    {
        ui.horizontal(|ui| {
            ui.checkbox(&mut vs.enabled, "");
            ui.label(&vs.name);
            ui.add(egui::DragValue::new(&mut vs.voltage_v).speed(0.1).suffix(" V"));
            if ui.small_button("×").clicked() {
                del_vs = Some(idx);
            }
        });
    }
    for (idx, ld) in proj
        .boundary_conditions
        .current_loads
        .iter_mut()
        .enumerate()
    {
        ui.horizontal(|ui| {
            ui.checkbox(&mut ld.enabled, "");
            if ui
                .small_button(if ld.is_source { "Src" } else { "Sink" })
                .clicked()
            {
                ld.is_source = !ld.is_source;
            }
            ui.label(&ld.name);
            ui.add(egui::DragValue::new(&mut ld.current_a).speed(0.1).range(0.0..=100.0).suffix(" A"));
            if ui.small_button("×").clicked() {
                del_ld = Some(idx);
            }
        });
    }
    if let Some(i) = del_vs {
        proj.boundary_conditions.voltage_sources.remove(i);
    }
    if let Some(i) = del_ld {
        proj.boundary_conditions.current_loads.remove(i);
    }
}

/// Computes human-readable time axis unit & scale factor for RLC µs/ms or thermal s curves.
fn time_axis_scale(max_t_s: f64) -> (f64, &'static str) {
    if max_t_s > 0.0 && max_t_s < 0.01 {
        (1e6, "µs")
    } else if max_t_s > 0.0 && max_t_s < 2.0 {
        (1e3, "ms")
    } else {
        (1.0, "s")
    }
}

fn filter_and_scale(pts: &[(f64, f64)], t_max: Option<f64>, t_scale: f64) -> PlotPoints<'static> {
    let sliced: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|&(t, y)| y.is_finite() && t_max.is_none_or(|m| t <= m * 1.001))
        .collect();
    let reduced = downsample_lttb(&sliced, 600);
    reduced
        .into_iter()
        .map(|(t, y)| [t * t_scale, y])
        .collect()
}

fn draw_selected_element_graphs(
    app: &mut RaptorApp,
    ui: &mut Ui,
    accent: Color32,
    muted: Color32,
    plot_h: f32,
    show_expand_btn: bool,
) {
    let Some(selected) = app.selected else {
        ui.label(
            RichText::new("Click any component, pad, trace, via, or zone in the 3D viewport to view its waveforms.")
                .small()
                .color(muted),
        );
        return;
    };

    if app.circuit_ts.is_empty() {
        ui.label(
            RichText::new("Run a simulation (Coupled MNA RLC or Transient RLC Circuit) to view pin & element graphs.")
                .small()
                .color(muted),
        );
        return;
    }

    match selected {
        ElementId::Footprint(fid) => {
            let pins: Vec<PinWaveform> = app
                .circuit_ts
                .pins_for_footprint(fid)
                .into_iter()
                .cloned()
                .collect();
            if pins.is_empty() {
                // Fall back to footprint-level thermal/power element waveform if present.
                if let Some(ew) = app.circuit_ts.elements.get(&selected).cloned() {
                    draw_pin_metric_controls(app, ui);
                    draw_element_waveform_plot(
                        ui,
                        &ew,
                        "Component",
                        app.pin_graph_metric,
                        plot_h,
                        app.circuit_ts.electrical_transient_end_s,
                        app.pin_graph_zoom_transient,
                        accent,
                        muted,
                    );
                } else {
                    ui.label(
                        RichText::new("No electrical RLC model or pin waveforms recorded for this component.")
                            .small()
                            .color(muted),
                    );
                }
                return;
            }

            let fp_ref = pins[0].reference.clone();
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{fp_ref} — Pin Graphs ({} unique)", pins.len()))
                        .strong()
                        .color(accent),
                );
                if show_expand_btn && ui.small_button("Expand").clicked() {
                    app.graph_tab_mode = GraphTabMode::SelectedElement;
                    app.right_tab = RightTab::TimeGraphs;
                }
                if ui.small_button("Export CSV").clicked() {
                    let refs: Vec<&PinWaveform> = pins.iter().collect();
                    let csv = export_pin_csv(&refs);
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name(format!("{fp_ref}_pins.csv"))
                        .add_filter("CSV", &["csv"])
                        .save_file()
                    {
                        match std::fs::write(&path, csv) {
                            Ok(()) => app.status_msg = format!("Exported pin CSV to {}", path.display()),
                            Err(e) => app.status_msg = format!("Pin CSV export failed: {e}"),
                        }
                    }
                }
            });

            draw_pin_metric_controls(app, ui);

            let t_cap = (app.pin_graph_zoom_transient && app.circuit_ts.electrical_transient_end_s > 0.0)
                .then_some(app.circuit_ts.electrical_transient_end_s);
            let max_t = t_cap.unwrap_or_else(|| {
                pins.iter()
                    .flat_map(|p| p.voltage_v.last().map(|&(t, _)| t))
                    .fold(0.0f64, f64::max)
            });
            let (t_scale, t_unit) = time_axis_scale(max_t);
            let link_id = egui::Id::unique(("pin_graphs_link", fid));

            for pw in &pins {
                draw_single_pin_plot(
                    ui,
                    pw,
                    app.pin_graph_metric,
                    t_cap,
                    t_scale,
                    t_unit,
                    plot_h,
                    link_id,
                    accent,
                    muted,
                );
            }
        }
        ElementId::Pad(pid) => {
            let pad_info = app.project.as_ref().and_then(|proj| {
                let p = proj.pads.iter().find(|pd| pd.id == pid)?;
                let fp_ref = proj
                    .footprints
                    .iter()
                    .find(|f| f.id == p.footprint_id)
                    .map(|f| f.reference.clone())
                    .unwrap_or_default();
                Some((p.footprint_id, p.number.clone(), fp_ref))
            });
            if let Some((fid, pin_num, fp_ref)) = pad_info {
                let mut inspect_fp = false;
                ui.horizontal(|ui| {
                    if ui.small_button(format!("Inspect {fp_ref} (All Pins)")).clicked() {
                        inspect_fp = true;
                    }
                });
                if inspect_fp {
                    app.selected = Some(ElementId::Footprint(fid));
                    return;
                }
                if let Some(pw) = app.circuit_ts.pin(fid, &pin_num).cloned() {
                    draw_pin_metric_controls(app, ui);
                    let t_cap = (app.pin_graph_zoom_transient && app.circuit_ts.electrical_transient_end_s > 0.0)
                        .then_some(app.circuit_ts.electrical_transient_end_s);
                    let max_t = t_cap.unwrap_or_else(|| pw.voltage_v.last().map(|&(t, _)| t).unwrap_or(0.0));
                    let (t_scale, t_unit) = time_axis_scale(max_t);
                    let link_id = egui::Id::unique(("pin_graph_single", fid));
                    draw_single_pin_plot(
                        ui,
                        &pw,
                        app.pin_graph_metric,
                        t_cap,
                        t_scale,
                        t_unit,
                        plot_h,
                        link_id,
                        accent,
                        muted,
                    );
                } else {
                    ui.label(RichText::new("No MNA waveform recorded for this pad's pin.").small().color(muted));
                }
            }
        }
        _ => {
            if let Some(ew) = app.circuit_ts.elements.get(&selected).cloned() {
                draw_pin_metric_controls(app, ui);
                draw_element_waveform_plot(
                    ui,
                    &ew,
                    selected.category_label(),
                    app.pin_graph_metric,
                    plot_h,
                    app.circuit_ts.electrical_transient_end_s,
                    app.pin_graph_zoom_transient,
                    accent,
                    muted,
                );
            } else {
                ui.label(
                    RichText::new("No waveform recorded for the selected element.")
                        .small()
                        .color(muted),
                );
            }
        }
    }
}

fn draw_pin_metric_controls(app: &mut RaptorApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.selectable_value(&mut app.pin_graph_metric, PinGraphMetric::CurrentA, "I [A]");
        ui.selectable_value(&mut app.pin_graph_metric, PinGraphMetric::VoltageV, "V [V]");
        ui.selectable_value(&mut app.pin_graph_metric, PinGraphMetric::PowerW, "P [W]");
        ui.selectable_value(&mut app.pin_graph_metric, PinGraphMetric::VoltageAndCurrent, "V & I");
        if app.circuit_ts.electrical_transient_end_s > 0.0 {
            ui.toggle_value(&mut app.pin_graph_zoom_transient, "RLC Zoom")
                .on_hover_text("Zoom to electrical RLC startup transient vs. full simulation duration");
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_single_pin_plot(
    ui: &mut Ui,
    pw: &PinWaveform,
    metric: PinGraphMetric,
    t_cap: Option<f64>,
    t_scale: f64,
    t_unit: &str,
    plot_h: f32,
    link_id: egui::Id,
    accent: Color32,
    muted: Color32,
) {
    let dup_badge = if pw.pad_count > 1 {
        format!(" · {} pads merged", pw.pad_count)
    } else {
        String::new()
    };
    let header = format!("Pin {} ({}){dup_badge}", pw.pin_number, pw.net_name);
    ui.horizontal(|ui| {
        ui.label(RichText::new(header).small().strong());
        if let Some(&(_, i_last)) = pw.current_a.last() {
            ui.label(RichText::new(format!("{i_last:.3} A")).small().monospace().color(muted));
        }
        if let Some(&(_, v_last)) = pw.voltage_v.last() {
            ui.label(RichText::new(format!("{v_last:.2} V")).small().monospace().color(muted));
        }
    });

    let y_label = match metric {
        PinGraphMetric::CurrentA => "I [A]",
        PinGraphMetric::VoltageV => "V [V]",
        PinGraphMetric::PowerW => "P [W]",
        PinGraphMetric::VoltageAndCurrent => "V / A",
    };

    let plot_id = format!("pin_plot_{}_{}", pw.footprint_id, pw.pin_number);
    Plot::new(plot_id)
        .height(plot_h)
        .link_axis(link_id, [true, false])
        .link_cursor(link_id, [true, false])
        .legend(Legend::default().position(Corner::RightTop))
        .x_axis_label(format!("Time [{t_unit}]"))
        .y_axis_label(y_label)
        .show(ui, |plot_ui| match metric {
            PinGraphMetric::CurrentA => {
                let pts = filter_and_scale(&pw.current_a, t_cap, t_scale);
                plot_ui.line(Line::new("Current [A]", pts).color(Color32::from_rgb(0x38, 0xBD, 0xF8)).width(2.0));
            }
            PinGraphMetric::VoltageV => {
                let pts = filter_and_scale(&pw.voltage_v, t_cap, t_scale);
                plot_ui.line(Line::new("Voltage [V]", pts).color(accent).width(2.0));
            }
            PinGraphMetric::PowerW => {
                let pts = filter_and_scale(&pw.power_w, t_cap, t_scale);
                plot_ui.line(Line::new("Power [W]", pts).color(Color32::from_rgb(0xFB, 0x92, 0x3C)).width(2.0));
            }
            PinGraphMetric::VoltageAndCurrent => {
                let v_pts = filter_and_scale(&pw.voltage_v, t_cap, t_scale);
                let i_pts = filter_and_scale(&pw.current_a, t_cap, t_scale);
                plot_ui.line(Line::new("Voltage [V]", v_pts).color(accent).width(2.0));
                plot_ui.line(Line::new("Current [A]", i_pts).color(Color32::from_rgb(0x38, 0xBD, 0xF8)).width(2.0));
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn draw_element_waveform_plot(
    ui: &mut Ui,
    ew: &ElementWaveform,
    label: &str,
    metric: PinGraphMetric,
    plot_h: f32,
    t_elec: f64,
    zoom_transient: bool,
    accent: Color32,
    muted: Color32,
) {
    let has_elec = !ew.current_a.is_empty() || !ew.voltage_v.is_empty() || !ew.power_w.is_empty();
    let t_cap = (zoom_transient && t_elec > 0.0 && has_elec).then_some(t_elec);
    let max_t = t_cap.unwrap_or_else(|| {
        ew.temp_c
            .last()
            .or_else(|| ew.power_w.last())
            .or_else(|| ew.current_a.last())
            .or_else(|| ew.voltage_v.last())
            .map(|&(t, _)| t)
            .unwrap_or(0.0)
    });
    let (t_scale, t_unit) = time_axis_scale(max_t);
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{label} Waveforms")).small().strong());
        if let Some(&(_, i_last)) = ew.current_a.last() {
            ui.label(RichText::new(format!("{i_last:.3} A")).small().monospace().color(muted));
        }
        if let Some(&(_, v_last)) = ew.voltage_v.last() {
            ui.label(RichText::new(format!("{v_last:.2} V")).small().monospace().color(muted));
        }
    });
    if ew.voltage_v.is_empty() && ew.current_a.is_empty() && ew.power_w.is_empty() && ew.temp_c.is_empty() {
        ui.label(RichText::new("No samples available.").small().color(muted));
        return;
    }
    let y_label = match metric {
        PinGraphMetric::CurrentA => "I [A]",
        PinGraphMetric::VoltageV => "V [V]",
        PinGraphMetric::PowerW => "P [W]",
        PinGraphMetric::VoltageAndCurrent => "V / A",
    };
    Plot::new(format!("elem_wf_{label}"))
        .height(plot_h)
        .legend(Legend::default().position(Corner::RightTop))
        .x_axis_label(format!("Time [{t_unit}]"))
        .y_axis_label(y_label)
        .show(ui, |plot_ui| {
            match metric {
                PinGraphMetric::CurrentA => {
                    if !ew.current_a.is_empty() {
                        plot_ui.line(
                            Line::new("Current [A]", filter_and_scale(&ew.current_a, t_cap, t_scale))
                                .color(Color32::from_rgb(0x38, 0xBD, 0xF8))
                                .width(2.0),
                        );
                    }
                }
                PinGraphMetric::VoltageV => {
                    if !ew.voltage_v.is_empty() {
                        plot_ui.line(
                            Line::new("Voltage [V]", filter_and_scale(&ew.voltage_v, t_cap, t_scale))
                                .color(accent)
                                .width(2.0),
                        );
                    }
                }
                PinGraphMetric::PowerW => {
                    if !ew.power_w.is_empty() {
                        plot_ui.line(
                            Line::new("Power [W]", filter_and_scale(&ew.power_w, t_cap, t_scale))
                                .color(Color32::from_rgb(0xFB, 0x92, 0x3C))
                                .width(2.0),
                        );
                    }
                }
                PinGraphMetric::VoltageAndCurrent => {
                    if !ew.voltage_v.is_empty() {
                        plot_ui.line(
                            Line::new("Voltage [V]", filter_and_scale(&ew.voltage_v, t_cap, t_scale))
                                .color(accent)
                                .width(2.0),
                        );
                    }
                    if !ew.current_a.is_empty() {
                        plot_ui.line(
                            Line::new("Current [A]", filter_and_scale(&ew.current_a, t_cap, t_scale))
                                .color(Color32::from_rgb(0x38, 0xBD, 0xF8))
                                .width(2.0),
                        );
                    }
                }
            }
            if t_cap.is_none() && !ew.temp_c.is_empty() {
                plot_ui.line(
                    Line::new("Temp [°C]", filter_and_scale(&ew.temp_c, None, t_scale))
                        .color(Color32::from_rgb(0xFB, 0x71, 0x85))
                        .width(2.0),
                );
            }
        });
}
