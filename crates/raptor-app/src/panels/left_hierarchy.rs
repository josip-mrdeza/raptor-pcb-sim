use crate::app::RaptorApp;
use crate::theme::{color32_to_hex, hex_to_color32};
use egui::{CollapsingHeader, RichText, ScrollArea, Ui};
use pcb_core::{
    ElementId, LoadWaveform, NetClassHint, ProbeAggregation, ProbeScope, classify_power_label,
    guess_rail_voltage,
};

pub fn draw_left_hierarchy(app: &mut RaptorApp, ui: &mut Ui) {
    let accent = hex_to_color32(app.prefs.ui_colors.accent_primary);
    let warn = hex_to_color32(app.prefs.ui_colors.status_warning);
    let ok = hex_to_color32(app.prefs.ui_colors.status_success);
    let muted = hex_to_color32(app.prefs.ui_colors.text_muted);

    ui.horizontal(|ui| {
        ui.label(RichText::new("Explorer").strong());
        ui.text_edit_singleline(&mut app.hierarchy_filter);
    });
    ui.separator();

    let filter = app.hierarchy_filter.to_ascii_lowercase();

    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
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
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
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
                ui.checkbox(&mut app.show_source_markers, "3D Source Markers");
                ui.checkbox(&mut app.show_trace_currents, "Trace Current Callouts");
            });

            // 2. Auto-Detected Power Rails & Pours / Planes (default open)
            draw_power_rails_and_pours(app, ui, &filter, accent, ok, warn, muted);

            // 3. Connectors & Attached Voltage/Current Sources (default open)
            draw_connectors_and_sources(app, ui, &filter, accent, ok, warn, muted);

            // 4. Probes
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
                                if ui
                                    .small_button(if is_sphere { "3D Sphere" } else { "Layer Disk" })
                                    .clicked()
                                {
                                    probe.scope = if is_sphere {
                                        ProbeScope::LayerDisk { copper_layer_idx: 0 }
                                    } else {
                                        ProbeScope::Sphere3D
                                    };
                                }
                                if let ProbeScope::LayerDisk { copper_layer_idx } = &mut probe.scope
                                {
                                    ui.add(
                                        egui::DragValue::new(copper_layer_idx)
                                            .range(0..=layer_count - 1)
                                            .prefix("L"),
                                    );
                                }
                            });
                            egui::ComboBox::from_id_salt(("probe_agg", probe.id))
                                .selected_text(probe.aggregation.label())
                                .width(120.0)
                                .show_ui(ui, |ui| {
                                    for &agg in ProbeAggregation::ALL {
                                        ui.selectable_value(
                                            &mut probe.aggregation,
                                            agg,
                                            agg.label(),
                                        );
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

            // 5. Hotpaths (Critical Bottlenecks)
            ui.collapsing(
                RichText::new(format!("Hotpaths ({})", app.hotpaths.len()))
                    .strong()
                    .color(warn),
                |ui| {
                    if app.hotpaths.is_empty() {
                        ui.label(
                            RichText::new("Run simulation to detect current hotpaths.")
                                .small()
                                .color(muted),
                        );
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

            // 6. Components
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
                        .map(|f| {
                            (
                                f.id,
                                f.reference.clone(),
                                f.value.clone(),
                                f.model_source.badge(),
                            )
                        })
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
                            if let Some(fp) = app
                                .project
                                .as_ref()
                                .and_then(|p| p.footprints.iter().find(|f| f.id == id))
                            {
                                let z = app
                                    .project
                                    .as_ref()
                                    .map(|p| p.stackup.total_thickness_mm)
                                    .unwrap_or(1.6);
                                app.camera.focus_point([fp.pos_mm[0], fp.pos_mm[1], z], 32.0);
                            }
                        }
                    }
                },
            );

            // 7. All Nets
            let net_list: Vec<_> = app
                .project
                .as_ref()
                .map(|p| {
                    p.nets
                        .iter()
                        .filter(|n| !n.name.is_empty())
                        .filter(|n| {
                            filter.is_empty() || n.name.to_ascii_lowercase().contains(&filter)
                        })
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
                                    .find(|vs| vs.net_id == nid && vs.enabled)
                                    .map(|vs| format!(" ({:.1}V)", vs.voltage_v))
                            })
                            .unwrap_or_default();
                        ui.label(format!("{name}{src_badge}"));
                    }
                },
            );
        });
}

struct RailSnapshot {
    net_id: u32,
    name: String,
    hint: NetClassHint,
    voltage_v: Option<f32>,
    has_active_src: bool,
    load_count: usize,
    zones: Vec<(u32, String, f32, bool, [f32; 3])>, // (zone_id, layer, area_mm2, is_plane, focus_xyz)
}

fn draw_power_rails_and_pours(
    app: &mut RaptorApp,
    ui: &mut Ui,
    filter: &str,
    accent: egui::Color32,
    _ok: egui::Color32,
    warn: egui::Color32,
    muted: egui::Color32,
) {
    let rails: Vec<RailSnapshot> = app
        .project
        .as_ref()
        .map(|proj| {
            let (bmin, bmax) = proj.board_bounds_mm();
            let board_area = ((bmax[0] - bmin[0]) * (bmax[1] - bmin[1])).max(1.0);
            let mut list: Vec<RailSnapshot> = Vec::new();
            for net in &proj.nets {
                if net.name.is_empty() {
                    continue;
                }
                let net_zones: Vec<_> = proj
                    .zones
                    .iter()
                    .filter(|z| !z.is_keepout && z.net_id == net.id)
                    .map(|z| {
                        let area = z.area_mm2();
                        let is_plane = area >= board_area * 0.40;
                        let c = z.center_mm();
                        let z_mm = proj.stackup.z_mid_for_copper(&z.layer_name);
                        (z.id, z.layer_name.clone(), area, is_plane, [c[0], c[1], z_mm])
                    })
                    .collect();
                if net.hint == NetClassHint::Signal && net_zones.is_empty() {
                    continue;
                }
                if !filter.is_empty() && !net.name.to_ascii_lowercase().contains(filter) {
                    continue;
                }
                let active_vs = proj
                    .boundary_conditions
                    .voltage_sources
                    .iter()
                    .find(|v| v.net_id == net.id && v.enabled);
                let load_count = proj
                    .boundary_conditions
                    .current_loads
                    .iter()
                    .filter(|l| l.net_id == net.id && l.enabled)
                    .count();
                list.push(RailSnapshot {
                    net_id: net.id,
                    name: net.name.clone(),
                    hint: net.hint,
                    voltage_v: active_vs
                        .map(|v| v.voltage_v)
                        .or_else(|| guess_rail_voltage(&net.name)),
                    has_active_src: active_vs.is_some(),
                    load_count,
                    zones: net_zones,
                });
            }
            // Sort: Ground first, then Power rails by voltage descending, then other poured nets.
            list.sort_by(|a, b| {
                let rank = |h: NetClassHint| match h {
                    NetClassHint::Ground => 0u8,
                    NetClassHint::Power => 1u8,
                    NetClassHint::Signal => 2u8,
                };
                rank(a.hint).cmp(&rank(b.hint)).then_with(|| {
                    b.voltage_v
                        .unwrap_or(0.0)
                        .partial_cmp(&a.voltage_v.unwrap_or(0.0))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            });
            list
        })
        .unwrap_or_default();

    let mut pending_attach_v: Option<(u32, f32, String)> = None;
    let mut pending_attach_i: Option<(u32, String)> = None;

    CollapsingHeader::new(
        RichText::new(format!("Power Rails & Pours ({})", rails.len()))
            .strong()
            .color(accent),
    )
    .default_open(true)
    .show(ui, |ui| {
        if rails.is_empty() {
            ui.label(
                RichText::new("No GND/power rails or copper pours detected.")
                    .small()
                    .color(muted),
            );
            return;
        }

        let gnd_col = egui::Color32::from_rgb(0x56, 0xB4, 0xE9);
        let pwr_col = warn;

        for rail in &rails {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    // Rail-level checkbox toggles all pours belonging to this rail
                    if !rail.zones.is_empty() {
                        let any_visible = rail
                            .zones
                            .iter()
                            .any(|(zid, ..)| !app.hidden_zones.contains(zid));
                        let mut vis = any_visible;
                        if ui
                            .checkbox(&mut vis, "")
                            .on_hover_text("Toggle all pours/planes for this rail")
                            .changed()
                        {
                            for (zid, ..) in &rail.zones {
                                if vis {
                                    app.hidden_zones.remove(zid);
                                } else {
                                    app.hidden_zones.insert(*zid);
                                }
                            }
                        }
                    }

                    let (badge_txt, badge_col) = match rail.hint {
                        NetClassHint::Ground => ("GND 0.0V".to_string(), gnd_col),
                        NetClassHint::Power => {
                            let v = rail.voltage_v.unwrap_or(5.0);
                            (format!("PWR {v:+.1}V"), pwr_col)
                        }
                        NetClassHint::Signal => ("POUR".to_string(), muted),
                    };

                    let cat = classify_power_label(&rail.name, rail.hint, rail.voltage_v);
                    let hl_rgba = cat
                        .map(|c| c.color_rgba())
                        .unwrap_or([0.75, 0.52, 0.99, 1.0]);
                    let hl_c32 = egui::Color32::from_rgb(
                        (hl_rgba[0] * 255.0).round() as u8,
                        (hl_rgba[1] * 255.0).round() as u8,
                        (hl_rgba[2] * 255.0).round() as u8,
                    );
                    let is_net_hl = app.highlighted_net_ids.contains_key(&rail.net_id)
                        || cat.is_some_and(|c| app.highlighted_power_labels.contains(&c));

                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("●")
                                    .small()
                                    .color(if is_net_hl { hl_c32 } else { muted }),
                            )
                            .fill(if is_net_hl {
                                hl_c32.linear_multiply(0.25)
                            } else {
                                egui::Color32::TRANSPARENT
                            })
                            .stroke(egui::Stroke::new(
                                1.0,
                                if is_net_hl { hl_c32 } else { muted.linear_multiply(0.4) },
                            )),
                        )
                        .on_hover_text("Highlight this rail's traces, pads, vias & pours in 3D")
                        .clicked()
                    {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            app.highlighted_net_ids.entry(rail.net_id)
                        {
                            e.insert(hl_rgba);
                        } else {
                            app.highlighted_net_ids.remove(&rail.net_id);
                        }
                    }

                    ui.label(RichText::new(&rail.name).strong());
                    ui.label(RichText::new(badge_txt).small().monospace().color(badge_col));

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("+I")
                            .on_hover_text("Attach current load/source to this rail")
                            .clicked()
                        {
                            pending_attach_i = Some((rail.net_id, rail.name.clone()));
                        }
                        if ui
                            .small_button("+V")
                            .on_hover_text("Attach voltage source to this rail")
                            .clicked()
                        {
                            let v = rail.voltage_v.unwrap_or(if rail.hint == NetClassHint::Ground {
                                0.0
                            } else {
                                5.0
                            });
                            pending_attach_v = Some((rail.net_id, v, rail.name.clone()));
                        }
                    });
                });

                if rail.has_active_src || rail.load_count > 0 {
                    let mut tags = Vec::new();
                    if rail.has_active_src {
                        tags.push("V-src active".to_string());
                    }
                    if rail.load_count > 0 {
                        tags.push(format!("{} I-load(s)", rail.load_count));
                    }
                    ui.label(RichText::new(tags.join(" · ")).small().color(muted));
                }

                // Nested pours / planes
                for (zid, lname, area, is_plane, focus_xyz) in &rail.zones {
                    ui.horizontal(|ui| {
                        ui.add_space(10.0);
                        let mut z_vis = !app.hidden_zones.contains(zid);
                        if ui.checkbox(&mut z_vis, "").changed() {
                            if z_vis {
                                app.hidden_zones.remove(zid);
                            } else {
                                app.hidden_zones.insert(*zid);
                            }
                        }
                        let swatch = hex_to_color32(app.prefs.ui_colors.layer_color(lname));
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                        ui.painter().rect_filled(rect, 2.0, swatch);
                        let kind = if *is_plane { "Plane" } else { "Pour" };
                        let is_sel = app.selected == Some(ElementId::Zone(*zid));
                        let label = format!("{lname} {kind} ({area:.0} mm²)");
                        if ui.selectable_label(is_sel, RichText::new(label).small()).clicked() {
                            app.selected = Some(ElementId::Zone(*zid));
                            app.camera.focus_point(*focus_xyz, 48.0);
                        }
                    });
                }
            });
        }
    });

    if let Some((nid, v, name)) = pending_attach_v {
        let pad = app
            .project
            .as_ref()
            .and_then(|p| p.pads.iter().find(|pd| pd.net_id == nid).cloned());
        app.attach_voltage_source(
            nid,
            pad.as_ref().map(|p| p.footprint_id),
            pad.as_ref().map(|p| p.id),
            v,
            format!("{name} Source"),
        );
    }
    if let Some((nid, name)) = pending_attach_i {
        let pad = app
            .project
            .as_ref()
            .and_then(|p| p.pads.iter().find(|pd| pd.net_id == nid).cloned());
        app.attach_current_load(
            nid,
            pad.as_ref().map(|p| p.footprint_id),
            pad.as_ref().map(|p| p.id),
            None,
            false,
            1.0,
            format!("{name} Load"),
        );
    }
}

struct ConnPinSnap {
    pad_id: u32,
    number: String,
    net_id: u32,
    net_name: String,
    hint: NetClassHint,
}

struct ConnSnap {
    fp_id: u32,
    reference: String,
    value: String,
    pos_xyz: [f32; 3],
    pins: Vec<ConnPinSnap>,
}

fn draw_connectors_and_sources(
    app: &mut RaptorApp,
    ui: &mut Ui,
    filter: &str,
    accent: egui::Color32,
    ok: egui::Color32,
    warn: egui::Color32,
    muted: egui::Color32,
) {
    let conns: Vec<ConnSnap> = app
        .project
        .as_ref()
        .map(|proj| {
            let z_top = proj.stackup.total_thickness_mm;
            proj.footprints
                .iter()
                .filter(|f| f.is_connector())
                .filter(|f| {
                    filter.is_empty()
                        || f.reference.to_ascii_lowercase().contains(filter)
                        || f.value.to_ascii_lowercase().contains(filter)
                })
                .map(|f| {
                    let pins = proj
                        .pads
                        .iter()
                        .filter(|p| p.footprint_id == f.id)
                        .map(|p| {
                            let net = proj.nets.iter().find(|n| n.id == p.net_id);
                            ConnPinSnap {
                                pad_id: p.id,
                                number: p.number.clone(),
                                net_id: p.net_id,
                                net_name: net.map(|n| n.name.clone()).unwrap_or_default(),
                                hint: net.map(|n| n.hint).unwrap_or(NetClassHint::Signal),
                            }
                        })
                        .collect();
                    let z = if f.layer_name == "B.Cu" { 0.0 } else { z_top };
                    ConnSnap {
                        fp_id: f.id,
                        reference: f.reference.clone(),
                        value: f.value.clone(),
                        pos_xyz: [f.pos_mm[0], f.pos_mm[1], z],
                        pins,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let mut add_vs: Option<(u32, u32, u32, f32, String)> = None;
    let mut add_ld: Option<(u32, u32, u32, Option<u32>, String)> = None;
    let mut remove_vs: Option<usize> = None;
    let mut remove_ld: Option<usize> = None;

    CollapsingHeader::new(
        RichText::new(format!("Connectors & Sources ({})", conns.len()))
            .strong()
            .color(accent),
    )
    .default_open(true)
    .show(ui, |ui| {
        if conns.is_empty() {
            ui.label(
                RichText::new("No connectors detected (J*, P*, CN*, TerminalBlock...).")
                    .small()
                    .color(muted),
            );
        }

        for conn in &conns {
            ui.group(|ui| {
                let is_sel = app.selected == Some(ElementId::Footprint(conn.fp_id));
                let title = format!("{} — {}", conn.reference, conn.value);
                if ui
                    .selectable_label(is_sel, RichText::new(title).strong())
                    .clicked()
                {
                    app.selected = Some(ElementId::Footprint(conn.fp_id));
                    app.camera.focus_point(conn.pos_xyz, 28.0);
                }

                // First GND pin on this connector serves as default return pin for current loads
                let default_ret_pad = conn
                    .pins
                    .iter()
                    .find(|p| p.hint == NetClassHint::Ground)
                    .map(|p| p.pad_id);

                for pin in &conn.pins {
                    ui.horizontal(|ui| {
                        let net_lbl = if pin.net_name.is_empty() {
                            "NC"
                        } else {
                            &pin.net_name
                        };
                        let pin_col = match pin.hint {
                            NetClassHint::Ground => egui::Color32::from_rgb(0x56, 0xB4, 0xE9),
                            NetClassHint::Power => warn,
                            NetClassHint::Signal => muted,
                        };
                        ui.label(RichText::new(format!("Pin {}: {net_lbl}", pin.number)).small().color(pin_col));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("+I")
                                .on_hover_text("Attach current load/source to this pin")
                                .clicked()
                            {
                                let ret = default_ret_pad.filter(|&rp| rp != pin.pad_id);
                                add_ld = Some((
                                    pin.net_id,
                                    conn.fp_id,
                                    pin.pad_id,
                                    ret,
                                    format!("{}.{} {net_lbl}", conn.reference, pin.number),
                                ));
                            }
                            if ui
                                .small_button("+V")
                                .on_hover_text("Attach voltage source to this pin")
                                .clicked()
                            {
                                let v = guess_rail_voltage(&pin.net_name).unwrap_or(5.0);
                                add_vs = Some((
                                    pin.net_id,
                                    conn.fp_id,
                                    pin.pad_id,
                                    v,
                                    format!("{}.{} {net_lbl}", conn.reference, pin.number),
                                ));
                            }
                        });
                    });
                }

                // Inline editable attached Voltage Sources on this connector
                if let Some(proj) = app.project.as_mut() {
                    let conn_pin_options: Vec<(u32, String)> = conn
                        .pins
                        .iter()
                        .map(|p| (p.pad_id, format!("Pin {} ({})", p.number, p.net_name)))
                        .collect();

                    for (idx, vs) in proj
                        .boundary_conditions
                        .voltage_sources
                        .iter_mut()
                        .enumerate()
                    {
                        if vs.footprint_id != Some(conn.fp_id) {
                            continue;
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut vs.enabled, "");
                            ui.label(RichText::new("V").small().strong().color(warn));
                            ui.add(egui::DragValue::new(&mut vs.voltage_v).speed(0.1).suffix(" V"));
                            ui.add(
                                egui::DragValue::new(&mut vs.series_resistance_ohm)
                                    .speed(0.01)
                                    .range(0.0..=100.0)
                                    .suffix(" Ω"),
                            );
                            if ui.small_button("×").clicked() {
                                remove_vs = Some(idx);
                            }
                        });
                    }

                    // Inline editable attached Current Loads / Sources on this connector
                    for (idx, ld) in proj
                        .boundary_conditions
                        .current_loads
                        .iter_mut()
                        .enumerate()
                    {
                        if ld.footprint_id != Some(conn.fp_id) {
                            continue;
                        }
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut ld.enabled, "");
                            let (tag, col) = if ld.is_source {
                                ("Src", ok)
                            } else {
                                ("Sink", egui::Color32::from_rgb(0xF8, 0x80, 0x40))
                            };
                            if ui
                                .small_button(RichText::new(tag).color(col))
                                .on_hover_text("Toggle between Current Sink (Load) and Current Source")
                                .clicked()
                            {
                                ld.is_source = !ld.is_source;
                            }
                            ui.add(
                                egui::DragValue::new(&mut ld.current_a)
                                    .speed(0.1)
                                    .range(0.0..=100.0)
                                    .suffix(" A"),
                            );
                            if ui.small_button("×").clicked() {
                                remove_ld = Some(idx);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.add_space(18.0);
                            if ui.small_button(ld.waveform.label()).clicked() {
                                ld.waveform = match ld.waveform {
                                    LoadWaveform::Constant => LoadWaveform::Ramp { t_rise_s: 1e-3 },
                                    LoadWaveform::Ramp { .. } => LoadWaveform::Step { t_on_s: 2.0 },
                                    LoadWaveform::Step { .. } => LoadWaveform::Pulse {
                                        period_s: 4.0,
                                        duty: 0.5,
                                    },
                                    LoadWaveform::Pulse { .. } => LoadWaveform::Sine {
                                        freq_hz: 1000.0,
                                        offset: 0.0,
                                    },
                                    LoadWaveform::Sine { .. } => LoadWaveform::Constant,
                                };
                            }
                            if conn_pin_options.len() >= 2 {
                                let ret_text = ld
                                    .return_pad_id
                                    .and_then(|rp| {
                                        conn_pin_options
                                            .iter()
                                            .find(|(id, _)| *id == rp)
                                            .map(|(_, s)| s.clone())
                                    })
                                    .unwrap_or_else(|| "No ret".to_string());
                                egui::ComboBox::from_id_salt(("ret_pin", idx))
                                    .selected_text(ret_text)
                                    .width(88.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut ld.return_pad_id, None, "None");
                                        for (pid, lbl) in &conn_pin_options {
                                            if Some(*pid) != ld.pad_id {
                                                ui.selectable_value(
                                                    &mut ld.return_pad_id,
                                                    Some(*pid),
                                                    lbl,
                                                );
                                            }
                                        }
                                    });
                            }
                        });
                    }
                }
            });
        }

        // Also show any sources/loads attached outside connectors
        let conn_ids: std::collections::HashSet<u32> = conns.iter().map(|c| c.fp_id).collect();
        let has_other = app.project.as_ref().is_some_and(|p| {
            p.boundary_conditions
                .voltage_sources
                .iter()
                .any(|v| v.footprint_id.is_none_or(|fid| !conn_ids.contains(&fid)))
                || p.boundary_conditions
                    .current_loads
                    .iter()
                    .any(|l| l.footprint_id.is_none_or(|fid| !conn_ids.contains(&fid)))
        });
        if has_other && let Some(proj) = app.project.as_mut() {
            ui.group(|ui| {
                ui.label(RichText::new("Board / Other Sources").small().strong().color(muted));
                for (idx, vs) in proj
                    .boundary_conditions
                    .voltage_sources
                    .iter_mut()
                    .enumerate()
                {
                    if vs.footprint_id.is_some_and(|fid| conn_ids.contains(&fid)) {
                        continue;
                    }
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut vs.enabled, "");
                        ui.label(RichText::new(&vs.name).small());
                        ui.add(egui::DragValue::new(&mut vs.voltage_v).speed(0.1).suffix(" V"));
                        if ui.small_button("×").clicked() {
                            remove_vs = Some(idx);
                        }
                    });
                }
                for (idx, ld) in proj
                    .boundary_conditions
                    .current_loads
                    .iter_mut()
                    .enumerate()
                {
                    if ld.footprint_id.is_some_and(|fid| conn_ids.contains(&fid)) {
                        continue;
                    }
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut ld.enabled, "");
                        let tag = if ld.is_source { "Src" } else { "Sink" };
                        if ui.small_button(tag).clicked() {
                            ld.is_source = !ld.is_source;
                        }
                        ui.label(RichText::new(&ld.name).small());
                        ui.add(
                            egui::DragValue::new(&mut ld.current_a)
                                .speed(0.1)
                                .range(0.0..=100.0)
                                .suffix(" A"),
                        );
                        if ui.small_button("×").clicked() {
                            remove_ld = Some(idx);
                        }
                    });
                }
            });
        }
    });

    if let Some((nid, fid, pid, v, name)) = add_vs {
        app.attach_voltage_source(nid, Some(fid), Some(pid), v, name);
    }
    if let Some((nid, fid, pid, ret, name)) = add_ld {
        app.attach_current_load(nid, Some(fid), Some(pid), ret, false, 1.0, name);
    }
    if let Some(idx) = remove_vs
        && let Some(proj) = app.project.as_mut()
        && idx < proj.boundary_conditions.voltage_sources.len()
    {
        proj.boundary_conditions.voltage_sources.remove(idx);
    }
    if let Some(idx) = remove_ld
        && let Some(proj) = app.project.as_mut()
        && idx < proj.boundary_conditions.current_loads.len()
    {
        proj.boundary_conditions.current_loads.remove(idx);
    }
}
