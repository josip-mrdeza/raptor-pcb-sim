use crate::app::RaptorApp;
use crate::theme::{color32_to_hex, hex_to_color32};
use egui::{RichText, ScrollArea, Ui};
use pcb_core::{ElementId, Probe, ProbeAggregation, ProbeScope};

pub fn draw_left_hierarchy(app: &mut RaptorApp, ui: &mut Ui) {
    let accent = hex_to_color32(app.prefs.ui_colors.accent_primary);
    let warn = hex_to_color32(app.prefs.ui_colors.status_warning);
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);

    ui.horizontal(|ui| {
        ui.label(RichText::new("Explorer").strong());
        ui.text_edit_singleline(&mut app.hierarchy_filter);
    });
    ui.separator();

    let filter = app.hierarchy_filter.to_ascii_lowercase();

    ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        // 1. Layers
        ui.collapsing(RichText::new("Layers").strong().color(accent), |ui| {
            let mut layer_names = vec!["Substrate".to_string(), "Vias".to_string()];
            if let Some(proj) = &app.project {
                for l in proj.stackup.copper_layers() {
                    layer_names.push(l.name.clone());
                }
            }
            for name in layer_names {
                if !filter.is_empty() && !name.to_ascii_lowercase().contains(&filter) {
                    continue;
                }
                let mut visible = !app.hidden_layers.contains(&name);
                let swatch = hex_to_color32(app.prefs.ui_colors.layer_color(&name));
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, 2.0, swatch);
                    if ui.checkbox(&mut visible, &name).changed() {
                        if visible {
                            app.hidden_layers.remove(&name);
                        } else {
                            app.hidden_layers.insert(name);
                        }
                    }
                });
            }
            ui.checkbox(&mut app.prefs.visual_settings.show_components, "3D Components");
            ui.checkbox(&mut app.prefs.visual_settings.show_probes, "3D Probes");
        });

        // 2. Probes
        ui.collapsing(
            RichText::new(format!("Probes ({})", app.probes.len()))
                .strong()
                .color(accent),
            |ui| {
                if ui.small_button("+ Add Probe at Board Center").clicked() {
                    let center = app
                        .project
                        .as_ref()
                        .map(|p| p.board_center_mm())
                        .unwrap_or([30.0, -20.0, 1.6]);
                    app.add_probe_at([center[0], center[1], 1.62]);
                }

                let mut to_remove = None;
                let layer_count = app
                    .project
                    .as_ref()
                    .map(|p| p.copper_layer_count().max(1))
                    .unwrap_or(1);

                for probe in &mut app.probes {
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            let mut c32 = hex_to_color32(probe.color);
                            if ui.color_edit_button_srgba(&mut c32).changed() {
                                probe.color = color32_to_hex(c32);
                            }
                            ui.checkbox(&mut probe.enabled, "");
                            let is_sel = app.selected == Some(ElementId::Probe(probe.id));
                            if ui
                                .selectable_label(is_sel, RichText::new(&probe.name).strong())
                                .clicked()
                            {
                                app.selected = Some(ElementId::Probe(probe.id));
                                app.camera.focus_point(probe.position_mm, 34.0);
                            }
                            if ui.small_button("×").clicked() {
                                to_remove = Some(probe.id);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("r [mm]");
                            ui.add(egui::Slider::new(&mut probe.radius_mm, 0.2..=12.0));
                        });
                        ui.horizontal(|ui| {
                            let is_sphere = matches!(probe.scope, ProbeScope::Sphere3D);
                            if ui.small_button(if is_sphere { "3D Sphere" } else { "Layer Disk" }).clicked() {
                                probe.scope = if is_sphere {
                                    ProbeScope::LayerDisk { copper_layer_idx: 0 }
                                } else {
                                    ProbeScope::Sphere3D
                                };
                            }
                            if let ProbeScope::LayerDisk { copper_layer_idx } = &mut probe.scope {
                                ui.add(egui::DragValue::new(copper_layer_idx).range(0..=layer_count - 1).prefix("L"));
                            }
                        });
                        egui::ComboBox::from_id_salt(("probe_agg", probe.id))
                            .selected_text(probe.aggregation.label())
                            .width(120.0)
                            .show_ui(ui, |ui| {
                                for &agg in ProbeAggregation::ALL {
                                    ui.selectable_value(&mut probe.aggregation, agg, agg.label());
                                }
                            });
                    });
                }

                if let Some(pid) = to_remove {
                    app.probes.retain(|p| p.id != pid);
                    app.time_series.remove_probe(pid);
                    if app.selected == Some(ElementId::Probe(pid)) {
                        app.selected = None;
                    }
                }
            },
        );

        // 3. Hotpaths (Critical Bottlenecks)
        ui.collapsing(
            RichText::new(format!("Hotpaths ({})", app.hotpaths.len()))
                .strong()
                .color(warn),
            |ui| {
                if app.hotpaths.is_empty() {
                    ui.label(RichText::new("Run simulation to detect current hotpaths.").small().color(muted));
                } else {
                    for hp in &app.hotpaths {
                        let txt = format!(
                            "#{} {} | {:.1} A/mm² | {:.1} mV",
                            hp.rank, hp.layer_name, hp.current_density_a_mm2, hp.voltage_drop_mv
                        );
                        if ui.selectable_label(false, txt).clicked() {
                            if let Some(eid) = hp.element_id {
                                app.selected = Some(eid);
                            }
                            app.camera.focus_point(hp.position_mm, 26.0);
                        }
                    }
                }
            },
        );

        // 4. Components
        let fp_list: Vec<_> = app
            .project
            .as_ref()
            .map(|p| {
                p.footprints
                    .iter()
                    .filter(|f| {
                        filter.is_empty()
                            || f.reference.to_ascii_lowercase().contains(&filter)
                            || f.value.to_ascii_lowercase().contains(&filter)
                    })
                    .map(|f| (f.id, f.reference.clone(), f.value.clone(), f.model_source.badge()))
                    .collect()
            })
            .unwrap_or_default();

        ui.collapsing(
            RichText::new(format!("Components ({})", fp_list.len()))
                .strong()
                .color(accent),
            |ui| {
                for (id, r, v, badge) in fp_list {
                    let is_sel = app.selected == Some(ElementId::Footprint(id));
                    let label = format!("{r}  {v}  [{badge}]");
                    if ui.selectable_label(is_sel, label).clicked() {
                        app.selected = Some(ElementId::Footprint(id));
                        if let Some(fp) = app.project.as_ref().and_then(|p| p.footprints.iter().find(|f| f.id == id)) {
                            let z = app.project.as_ref().map(|p| p.stackup.total_thickness_mm).unwrap_or(1.6);
                            app.camera.focus_point([fp.pos_mm[0], fp.pos_mm[1], z], 32.0);
                        }
                    }
                }
            },
        );

        // 5. Nets
        let net_list: Vec<_> = app
            .project
            .as_ref()
            .map(|p| {
                p.nets
                    .iter()
                    .filter(|n| !n.name.is_empty())
                    .filter(|n| filter.is_empty() || n.name.to_ascii_lowercase().contains(&filter))
                    .map(|n| (n.id, n.name.clone()))
                    .collect()
            })
            .unwrap_or_default();

        ui.collapsing(
            RichText::new(format!("Nets ({})", net_list.len()))
                .strong()
                .color(accent),
            |ui| {
                for (nid, name) in net_list {
                    let src_badge = app
                        .project
                        .as_ref()
                        .and_then(|p| {
                            p.boundary_conditions
                                .voltage_sources
                                .iter()
                                .find(|vs| vs.net_id == nid)
                                .map(|vs| format!(" ({:.1}V)", vs.voltage_v))
                        })
                        .unwrap_or_default();
                    ui.label(format!("{name}{src_badge}"));
                }
            },
        );
    });
}

#[allow(dead_code)]
fn _keep_probe_import(_: Probe) {}
