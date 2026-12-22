use crate::KicadIoError;
use crate::embedded::parse_embedded_files;
use crate::sexpr::{SExpr, parse_sexpr};
use pcb_core::{
    BoardOutline, BoundaryConditions, CancellationToken, CopperZone, Footprint, LayerKind,
    ModelRef, ModelSource, Net, Pad, PadKind, PadShape, PcbProject, Stackup, StackupLayer,
    TraceArc, TraceSegment, UiColorSchema, Via,
};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

/// Maps between KiCad 7–9 integer net IDs and KiCad 10 string-only net names `(net "/GND")`.
#[derive(Default)]
struct NetTable {
    by_id: BTreeMap<u32, Net>,
    by_name: HashMap<String, u32>,
    next_id: u32,
}

impl NetTable {
    fn new() -> Self {
        Self {
            by_id: BTreeMap::new(),
            by_name: HashMap::new(),
            next_id: 1,
        }
    }

    fn register_id_name(&mut self, id: u32, name: &str) {
        if id == 0 {
            return;
        }
        let clean = name.trim();
        self.next_id = self.next_id.max(id.saturating_add(1));
        self.by_id
            .entry(id)
            .and_modify(|existing| {
                if existing.name.is_empty() && !clean.is_empty() {
                    existing.name = clean.to_string();
                    existing.hint = Net::classify_name(clean);
                }
            })
            .or_insert_with(|| Net {
                id,
                name: clean.to_string(),
                hint: Net::classify_name(clean),
            });
        if !clean.is_empty() {
            self.by_name.entry(clean.to_string()).or_insert(id);
        }
    }

    fn intern_name(&mut self, name: &str) -> u32 {
        let clean = name.trim();
        if clean.is_empty() {
            return 0;
        }
        if let Some(&id) = self.by_name.get(clean) {
            return id;
        }
        while self.by_id.contains_key(&self.next_id) || self.next_id == 0 {
            self.next_id = self.next_id.saturating_add(1);
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.by_id.insert(
            id,
            Net {
                id,
                name: clean.to_string(),
                hint: Net::classify_name(clean),
            },
        );
        self.by_name.insert(clean.to_string(), id);
        id
    }

    /// Resolves a `(net ...)` child node supporting:
    /// - KiCad 7–9 pad: `(net <id:u32> "<name>")`
    /// - KiCad 7–9 segment/arc/via/zone: `(net <id:u32>)`
    /// - KiCad 10 (version 2026+): `(net "<name>")` with no integer net IDs
    fn resolve_child(&mut self, parent: &SExpr, fallback_name: Option<&str>) -> u32 {
        let Some(net_node) = parent.find_child("net") else {
            return fallback_name.map(|n| self.intern_name(n)).unwrap_or(0);
        };
        let Some(items) = net_node.as_list() else {
            return 0;
        };
        if let Some(id) = items.get(1).and_then(SExpr::as_u32) {
            let name = items
                .get(2)
                .and_then(SExpr::as_text)
                .or(fallback_name)
                .unwrap_or("");
            if id != 0 {
                self.register_id_name(id, name);
            }
            return id;
        }
        if let Some(name) = items.get(1).and_then(SExpr::as_text) {
            return self.intern_name(name);
        }
        fallback_name.map(|n| self.intern_name(n)).unwrap_or(0)
    }

    fn net_name(&self, id: u32) -> &str {
        self.by_id.get(&id).map(|n| n.name.as_str()).unwrap_or("")
    }

    fn into_vec(self) -> Vec<Net> {
        let mut nets = Vec::with_capacity(self.by_id.len() + 1);
        nets.push(Net {
            id: 0,
            name: String::new(),
            hint: pcb_core::NetClassHint::Signal,
        });
        nets.extend(self.by_id.into_values());
        nets
    }
}

/// Physical stackup sort key for KiCad copper layer names:
/// `F.Cu` first, `In1.Cu..In30.Cu` in numeric order, `B.Cu` last.
/// Required for KiCad 10 where `B.Cu` has numeric ID `2` < `In1.Cu` (`4`).
fn copper_layer_physical_order(name: &str, file_order: usize) -> (u8, u32, usize) {
    if name == "F.Cu" {
        (0, 0, file_order)
    } else if name == "B.Cu" {
        (2, u32::MAX, file_order)
    } else if let Some(rest) = name.strip_prefix("In").and_then(|s| s.strip_suffix(".Cu"))
        && let Ok(idx) = rest.parse::<u32>()
    {
        (1, idx, file_order)
    } else {
        (1, 1000 + file_order as u32, file_order)
    }
}

/// Converts KiCad coordinates `(x, y)` (Y-down) into right-handed world mm (Y-up).
#[inline]
fn kicad_to_world_xy(x: f32, y: f32) -> [f32; 2] {
    [x, -y]
}

/// Parses a KiCad 7–10 `.kicad_pcb` file from disk.
pub fn parse_kicad_pcb_file(
    path: &Path,
    cancel: &CancellationToken,
) -> Result<PcbProject, KicadIoError> {
    cancel.check()?;
    let text = fs::read_to_string(path).map_err(|source| KicadIoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut project = parse_kicad_pcb_str(&text, cancel)?;
    project.source_pcb_path = Some(path.to_path_buf());
    if project.name.is_empty()
        && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
    {
        project.name = stem.to_string();
    }
    Ok(project)
}

/// Parses a KiCad 7–10 `.kicad_pcb` string into the canonical `PcbProject` IR.
pub fn parse_kicad_pcb_str(
    input: &str,
    cancel: &CancellationToken,
) -> Result<PcbProject, KicadIoError> {
    let root = parse_sexpr(input, cancel)?;
    if root.tag() != Some("kicad_pcb") {
        return Err(KicadIoError::InvalidFormat(format!(
            "expected root tag 'kicad_pcb', found {:?}",
            root.tag()
        )));
    }

    let mut project = PcbProject {
        kicad_version: root
            .child_arg_text("version")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0),
        generator: root.child_arg_text("generator").unwrap_or("").to_string(),
        generator_version: root
            .child_arg_text("generator_version")
            .unwrap_or("")
            .to_string(),
        ..Default::default()
    };

    let colors = UiColorSchema::material_dark_purple();

    // 1. Parse embedded_files (KiCad 9/10 ZSTD+Base64).
    project.embedded_assets = parse_embedded_files(&root, &mut project.warnings);

    // 2. Parse copper layers & physical stackup.
    let board_thickness = root
        .find_child("general")
        .and_then(|g| g.child_arg_f32("thickness"))
        .unwrap_or(1.6);
    project.stackup = parse_stackup(&root, board_thickness, &colors);

    // 3. Parse top-level nets (KiCad 7–9); KiCad 10 interns string-only `(net "/Name")` inline.
    let mut net_table = NetTable::new();
    for net_node in root.children_with_tag("net") {
        let Some(items) = net_node.as_list() else {
            continue;
        };
        if let (Some(id), Some(name)) = (
            items.get(1).and_then(SExpr::as_u32),
            items.get(2).and_then(SExpr::as_text),
        ) {
            net_table.register_id_name(id, name);
        }
    }

    // 4. Parse Edge.Cuts outline.
    project.outline = parse_board_outline(&root, &mut project.warnings);

    // 5. Parse footprints & pads.
    cancel.check()?;
    let mut next_pad_id = 1u32;
    for (fp_idx, fp_node) in root.children_with_tag("footprint").enumerate() {
        if fp_idx & 63 == 0 {
            cancel.check()?;
        }
        let fp_id = fp_idx as u32 + 1;
        let (fp, pads) = parse_footprint(fp_node, fp_id, &mut next_pad_id, &mut net_table);
        project.footprints.push(fp);
        project.pads.extend(pads);
    }

    // 6. Parse trace segments.
    cancel.check()?;
    for (idx, seg_node) in root.children_with_tag("segment").enumerate() {
        if idx & 511 == 0 {
            cancel.check()?;
        }
        if let (Some([sx, sy]), Some([ex, ey])) = (seg_node.child_xy("start"), seg_node.child_xy("end")) {
            let width_mm = seg_node.child_arg_f32("width").unwrap_or(0.25);
            let layer_name = seg_node
                .child_arg_text("layer")
                .unwrap_or("F.Cu")
                .to_string();
            let net_id = net_table.resolve_child(seg_node, None);
            let uuid = seg_node.child_arg_text("uuid").unwrap_or("").to_string();
            project.segments.push(TraceSegment {
                id: idx as u32 + 1,
                uuid,
                start_mm: kicad_to_world_xy(sx, sy),
                end_mm: kicad_to_world_xy(ex, ey),
                width_mm,
                layer_name,
                net_id,
            });
        }
    }

    // 7. Parse trace arcs.
    for (idx, arc_node) in root.children_with_tag("arc").enumerate() {
        if let (Some([sx, sy]), Some([mx, my]), Some([ex, ey])) = (
            arc_node.child_xy("start"),
            arc_node.child_xy("mid"),
            arc_node.child_xy("end"),
        ) {
            let net_id = net_table.resolve_child(arc_node, None);
            project.arcs.push(TraceArc {
                id: idx as u32 + 1,
                uuid: arc_node.child_arg_text("uuid").unwrap_or("").to_string(),
                start_mm: kicad_to_world_xy(sx, sy),
                mid_mm: kicad_to_world_xy(mx, my),
                end_mm: kicad_to_world_xy(ex, ey),
                width_mm: arc_node.child_arg_f32("width").unwrap_or(0.25),
                layer_name: arc_node
                    .child_arg_text("layer")
                    .unwrap_or("F.Cu")
                    .to_string(),
                net_id,
            });
        }
    }

    // 8. Parse vias.
    for (idx, via_node) in root.children_with_tag("via").enumerate() {
        if let Some([vx, vy]) = via_node.child_xy("at") {
            let size_mm = via_node.child_arg_f32("size").unwrap_or(0.6);
            let drill_mm = via_node.child_arg_f32("drill").unwrap_or(0.3);
            let (start_layer, end_layer) = via_node
                .find_child("layers")
                .and_then(SExpr::as_list)
                .map(|items| {
                    let s = items
                        .get(1)
                        .and_then(SExpr::as_text)
                        .unwrap_or("F.Cu")
                        .to_string();
                    let e = items
                        .get(2)
                        .and_then(SExpr::as_text)
                        .unwrap_or("B.Cu")
                        .to_string();
                    (s, e)
                })
                .unwrap_or_else(|| ("F.Cu".to_string(), "B.Cu".to_string()));
            let net_id = net_table.resolve_child(via_node, None);
            project.vias.push(Via {
                id: idx as u32 + 1,
                uuid: via_node.child_arg_text("uuid").unwrap_or("").to_string(),
                pos_mm: kicad_to_world_xy(vx, vy),
                size_mm,
                drill_mm,
                start_layer,
                end_layer,
                net_id,
                plating_thickness_mm: 0.025, // 25 µm standard IPC-6012 Class 2 barrel plating
            });
        }
    }

    // 9. Parse copper zones (grouping multi-layer filled_polygons by layer).
    let mut next_zone_id = 1u32;
    for zone_node in root.children_with_tag("zone") {
        let raw_net_name = zone_node.child_arg_text("net_name").unwrap_or("");
        let net_id = net_table.resolve_child(
            zone_node,
            if raw_net_name.is_empty() {
                None
            } else {
                Some(raw_net_name)
            },
        );
        let net_name = if !raw_net_name.is_empty() {
            raw_net_name.to_string()
        } else {
            net_table.net_name(net_id).to_string()
        };
        let default_layer = zone_node
            .child_arg_text("layer")
            .or_else(|| {
                zone_node
                    .find_child("layers")
                    .and_then(SExpr::as_list)
                    .and_then(|l| l.get(1))
                    .and_then(SExpr::as_text)
            })
            .unwrap_or("F.Cu")
            .to_string();
        let is_keepout = zone_node.find_child("keepout").is_some();
        let uuid = zone_node.child_arg_text("uuid").unwrap_or("").to_string();

        let outline = zone_node
            .find_child("polygon")
            .map(parse_pts_xy)
            .unwrap_or_default();

        let mut by_layer: BTreeMap<String, Vec<Vec<[f32; 2]>>> = BTreeMap::new();
        for filled in zone_node.children_with_tag("filled_polygon") {
            let poly = parse_pts_xy(filled);
            if poly.len() >= 3 {
                let fl = filled
                    .child_arg_text("layer")
                    .unwrap_or(&default_layer)
                    .to_string();
                by_layer.entry(fl).or_default().push(poly);
            }
        }

        if by_layer.is_empty() {
            project.zones.push(CopperZone {
                id: next_zone_id,
                uuid,
                net_id,
                net_name,
                layer_name: default_layer,
                is_keepout,
                outline,
                filled_polygons: Vec::new(),
            });
            next_zone_id += 1;
        } else {
            for (layer_name, filled_polygons) in by_layer {
                project.zones.push(CopperZone {
                    id: next_zone_id,
                    uuid: uuid.clone(),
                    net_id,
                    net_name: net_name.clone(),
                    layer_name,
                    is_keepout,
                    outline: outline.clone(),
                    filled_polygons,
                });
                next_zone_id += 1;
            }
        }
    }

    // Finalize interned nets before boundary auto-inference.
    project.nets = net_table.into_vec();

    // Fallback outline if Edge.Cuts was empty.
    if project.outline.outer.is_empty() {
        let (min_xy, max_xy) = project.board_bounds_mm();
        let pad = 2.0;
        project.outline.outer = vec![
            [min_xy[0] - pad, min_xy[1] - pad],
            [max_xy[0] + pad, min_xy[1] - pad],
            [max_xy[0] + pad, max_xy[1] + pad],
            [min_xy[0] - pad, max_xy[1] + pad],
        ];
        project
            .warnings
            .push("No Edge.Cuts outline found; synthesized bounding-box board outline.".into());
    }

    project.boundary_conditions = BoundaryConditions::auto_infer_defaults(&project);
    Ok(project)
}

fn parse_stackup(root: &SExpr, total_thickness_mm: f32, colors: &UiColorSchema) -> Stackup {
    let mut copper_names: Vec<(u32, String)> = Vec::new();
    if let Some(layers_node) = root.find_child("layers") {
        for item in layers_node.as_list().unwrap_or(&[]).iter().skip(1) {
            if let Some(arr) = item.as_list()
                && let (Some(id), Some(name), Some(kind)) = (
                    arr.first().and_then(SExpr::as_u32),
                    arr.get(1).and_then(SExpr::as_text),
                    arr.get(2).and_then(SExpr::as_text),
                )
                && (kind == "signal" || kind == "power" || kind == "mixed" || kind == "jumper")
                && name.ends_with(".Cu")
            {
                copper_names.push((id, name.to_string()));
            }
        }
    }
    let mut indexed_copper: Vec<(usize, u32, String)> = copper_names
        .into_iter()
        .enumerate()
        .map(|(idx, (id, name))| (idx, id, name))
        .collect();
    indexed_copper.sort_by_key(|(idx, _, name)| copper_layer_physical_order(name, *idx));
    let mut copper_names: Vec<(u32, String)> = indexed_copper
        .into_iter()
        .map(|(_, id, name)| (id, name))
        .collect();

    let mut stackup = Stackup::default();
    if let Some(setup_stackup) = root
        .find_child("setup")
        .and_then(|s| s.find_child("stackup"))
    {
        for (idx, layer_node) in setup_stackup.children_with_tag("layer").enumerate() {
            let name = layer_node.first_arg_text().unwrap_or("").to_string();
            let ltype = layer_node.child_arg_text("type").unwrap_or("");
            let thickness = layer_node
                .child_arg_f32("thickness")
                .unwrap_or_else(|| if ltype == "copper" { 0.035 } else { 0.2 });

            let (kind, material_id, color) = match ltype {
                "copper" => (
                    LayerKind::Copper,
                    "copper".to_string(),
                    colors.layer_color(&name),
                ),
                "core" | "prepreg" => (
                    LayerKind::Dielectric,
                    "fr4".to_string(),
                    colors.layer_color("Substrate"),
                ),
                "Top Solder Mask" | "Bottom Solder Mask" => (
                    LayerKind::SolderMask,
                    "soldermask".to_string(),
                    colors.layer_color("Soldermask"),
                ),
                "Top Silk Screen" | "Bottom Silk Screen" => (
                    LayerKind::Silkscreen,
                    "soldermask".to_string(),
                    colors.layer_color("Silkscreen"),
                ),
                _ => continue,
            };

            let id = copper_names
                .iter()
                .find(|(_, n)| n == &name)
                .map(|(id, _)| *id)
                .unwrap_or(100 + idx as u32);

            stackup.layers.push(StackupLayer {
                id,
                name,
                kind,
                thickness_mm: thickness.max(0.005),
                z_bottom_mm: 0.0,
                z_top_mm: 0.0,
                material_id,
                color,
            });
        }
    }

    // Synthesize stackup if `(setup (stackup ...))` was absent.
    if stackup.copper_layers().is_empty() {
        if copper_names.is_empty() {
            copper_names = vec![(0, "F.Cu".to_string()), (31, "B.Cu".to_string())];
        }
        let cu_t = 0.035f32;
        let diel_count = copper_names.len().saturating_sub(1).max(1);
        let diel_t = ((total_thickness_mm - cu_t * copper_names.len() as f32) / diel_count as f32)
            .max(0.1);
        for (i, (id, name)) in copper_names.iter().enumerate() {
            stackup.layers.push(StackupLayer {
                id: *id,
                name: name.clone(),
                kind: LayerKind::Copper,
                thickness_mm: cu_t,
                z_bottom_mm: 0.0,
                z_top_mm: 0.0,
                material_id: "copper".to_string(),
                color: colors.layer_color(name),
            });
            if i + 1 < copper_names.len() {
                stackup.layers.push(StackupLayer {
                    id: 200 + i as u32,
                    name: format!("dielectric {}", i + 1),
                    kind: LayerKind::Dielectric,
                    thickness_mm: diel_t,
                    z_bottom_mm: 0.0,
                    z_top_mm: 0.0,
                    material_id: "fr4".to_string(),
                    color: colors.layer_color("Substrate"),
                });
            }
        }
    }

    stackup.recompute_z_positions();
    stackup
}

fn parse_footprint(
    fp_node: &SExpr,
    fp_id: u32,
    next_pad_id: &mut u32,
    net_table: &mut NetTable,
) -> (Footprint, Vec<Pad>) {
    let library_id = fp_node.first_arg_text().unwrap_or("Unknown").to_string();
    let layer_name = fp_node
        .child_arg_text("layer")
        .unwrap_or("F.Cu")
        .to_string();
    let uuid = fp_node.child_arg_text("uuid").unwrap_or("").to_string();
    let (fx, fy, frot) = fp_node.child_xya("at").unwrap_or((0.0, 0.0, 0.0));
    let pos_mm = kicad_to_world_xy(fx, fy);

    let mut reference = String::new();
    let mut value = String::new();
    let mut properties = BTreeMap::new();
    let mut power_dissipation_w = 0.0f32;
    let mut dnp = false;

    // KiCad 8/9/10 uses `(property "Key" "Value" ...)`.
    for prop in fp_node.children_with_tag("property") {
        let Some(items) = prop.as_list() else {
            continue;
        };
        if let (Some(k), Some(v)) = (items.get(1).and_then(SExpr::as_text), items.get(2).and_then(SExpr::as_text)) {
            if k == "Reference" {
                reference = v.to_string();
            } else if k == "Value" {
                value = v.to_string();
            } else {
                if (k.eq_ignore_ascii_case("power")
                    || k.eq_ignore_ascii_case("tdp")
                    || k.eq_ignore_ascii_case("sim.powerw"))
                    && let Some(w) = parse_watts(v)
                {
                    power_dissipation_w = w;
                }
                properties.insert(k.to_string(), v.to_string());
            }
        }
    }

    // Legacy KiCad 6/7 `(fp_text reference "R1" ...)` fallback.
    if reference.is_empty() || value.is_empty() {
        for ft in fp_node.children_with_tag("fp_text") {
            let Some(items) = ft.as_list() else {
                continue;
            };
            if let (Some(kind), Some(text)) = (items.get(1).and_then(SExpr::as_text), items.get(2).and_then(SExpr::as_text)) {
                if kind == "reference" && reference.is_empty() {
                    reference = text.to_string();
                } else if kind == "value" && value.is_empty() {
                    value = text.to_string();
                }
            }
        }
    }

    if let Some(attr) = fp_node.find_child("attr").and_then(SExpr::as_list) {
        dnp = attr.iter().any(|n| n.as_text() == Some("dnp"));
    }

    // Courtyard bounding box in footprint local world frame (KiCad Y negated).
    let mut crt_min = [f32::INFINITY, f32::INFINITY];
    let mut crt_max = [f32::NEG_INFINITY, f32::NEG_INFINITY];
    for child in fp_node.as_list().unwrap_or(&[]) {
        if let Some(tag @ ("fp_line" | "fp_rect")) = child.tag() {
            let layer = child.child_arg_text("layer").unwrap_or("");
            if layer.ends_with(".CrtYd") {
                if let (Some(s), Some(e)) = (child.child_xy("start"), child.child_xy("end")) {
                    for p in [kicad_to_world_xy(s[0], s[1]), kicad_to_world_xy(e[0], e[1])] {
                        crt_min[0] = crt_min[0].min(p[0]);
                        crt_min[1] = crt_min[1].min(p[1]);
                        crt_max[0] = crt_max[0].max(p[0]);
                        crt_max[1] = crt_max[1].max(p[1]);
                    }
                } else if tag == "fp_rect" {
                    // Already covered above when start/end exist.
                }
            }
        }
    }
    let courtyard_local_mm = if crt_min[0].is_finite() {
        Some((crt_min, crt_max))
    } else {
        None
    };

    // Parse 3D model references.
    let mut model_refs = Vec::new();
    for m in fp_node.children_with_tag("model") {
        let Some(path) = m.first_arg_text() else {
            continue;
        };
        let xyz = |tag: &str, default: [f32; 3]| -> [f32; 3] {
            m.find_child(tag)
                .and_then(|c| c.find_child("xyz"))
                .and_then(SExpr::as_list)
                .map(|items| {
                    [
                        items.get(1).and_then(SExpr::as_f32).unwrap_or(default[0]),
                        items.get(2).and_then(SExpr::as_f32).unwrap_or(default[1]),
                        items.get(3).and_then(SExpr::as_f32).unwrap_or(default[2]),
                    ]
                })
                .unwrap_or(default)
        };
        // Check for legacy KiCad 5 `(at (xyz ...))` (in inches -> convert to mm) when `(offset ...)` is absent.
        let offset_mm = if m.find_child("offset").is_some() {
            xyz("offset", [0.0, 0.0, 0.0])
        } else if m.find_child("at").is_some() {
            let v = xyz("at", [0.0, 0.0, 0.0]);
            [v[0] * 25.4, v[1] * 25.4, v[2] * 25.4]
        } else {
            [0.0, 0.0, 0.0]
        };
        model_refs.push(ModelRef {
            path: path.to_string(),
            offset_mm,
            scale: xyz("scale", [1.0, 1.0, 1.0]),
            rotate_deg: xyz("rotate", [0.0, 0.0, 0.0]),
        });
    }

    // Parse pads and transform local coordinates into board world space (KiCad CCW rotation -> Y-negated).
    let mut pads = Vec::new();
    let mut pad_ids = Vec::new();
    let rad = frot.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();

    for p_node in fp_node.children_with_tag("pad") {
        let Some(items) = p_node.as_list() else {
            continue;
        };
        let number = items
            .get(1)
            .and_then(SExpr::as_text)
            .unwrap_or("")
            .to_string();
        let kind = match items.get(2).and_then(SExpr::as_text).unwrap_or("smd") {
            "thru_hole" => PadKind::ThruHole,
            "np_thru_hole" => PadKind::NpThruHole,
            "connect" => PadKind::Connect,
            _ => PadKind::Smd,
        };
        let shape = match items.get(3).and_then(SExpr::as_text).unwrap_or("rect") {
            "roundrect" => PadShape::RoundRect,
            "circle" => PadShape::Circle,
            "oval" => PadShape::Oval,
            "custom" => PadShape::Polygon,
            _ => PadShape::Rect,
        };

        let (lx, ly, prot) = p_node.child_xya("at").unwrap_or((0.0, 0.0, 0.0));
        // KiCad rotates footprint coordinates CCW in Y-down screen space:
        // x' = fx + lx * cos(a) + ly * sin(a)
        // y' = fy - lx * sin(a) + ly * cos(a)
        let bx = fx + lx * cos_r + ly * sin_r;
        let by = fy - lx * sin_r + ly * cos_r;
        let pad_world_xy = kicad_to_world_xy(bx, by);

        let size_mm = p_node.child_xy("size").unwrap_or([1.0, 1.0]);
        let drill_mm = p_node
            .find_child("drill")
            .and_then(SExpr::as_list)
            .and_then(|d| {
                d.iter()
                    .skip(1)
                    .find_map(SExpr::as_f32)
            });

        let layers = p_node
            .find_child("layers")
            .and_then(SExpr::as_list)
            .map(|arr| {
                arr.iter()
                    .skip(1)
                    .filter_map(|n| n.as_text().map(str::to_string))
                    .collect()
            })
            .unwrap_or_else(|| vec![layer_name.clone()]);

        let net_id = net_table.resolve_child(p_node, None);

        let pid = *next_pad_id;
        *next_pad_id += 1;
        pad_ids.push(pid);
        pads.push(Pad {
            id: pid,
            footprint_id: fp_id,
            number,
            kind,
            shape,
            pos_mm: pad_world_xy,
            size_mm,
            drill_mm,
            rotation_deg: prot,
            layers,
            net_id,
        });
    }

    let fp = Footprint {
        id: fp_id,
        uuid,
        reference,
        value,
        library_id,
        symbol_lib_id: None,
        layer_name,
        pos_mm,
        rotation_deg: frot,
        pad_ids,
        courtyard_local_mm,
        model_refs,
        properties,
        power_dissipation_w,
        dnp,
        model_source: ModelSource::ProceduralIpc,
    };
    (fp, pads)
}

fn parse_board_outline(root: &SExpr, warnings: &mut Vec<String>) -> BoardOutline {
    let mut segments: Vec<([f32; 2], [f32; 2])> = Vec::new();

    for node in root.as_list().unwrap_or(&[]) {
        let Some(tag) = node.tag() else { continue };
        if !matches!(tag, "gr_line" | "gr_rect" | "gr_arc" | "gr_poly") {
            continue;
        }
        if node.child_arg_text("layer") != Some("Edge.Cuts") {
            continue;
        }
        match tag {
            "gr_rect" => {
                if let (Some(s), Some(e)) = (node.child_xy("start"), node.child_xy("end")) {
                    let a = kicad_to_world_xy(s[0], s[1]);
                    let c = kicad_to_world_xy(e[0], e[1]);
                    let (min_x, max_x) = (a[0].min(c[0]), a[0].max(c[0]));
                    let (min_y, max_y) = (a[1].min(c[1]), a[1].max(c[1]));
                    return BoardOutline {
                        outer: vec![
                            [min_x, min_y],
                            [max_x, min_y],
                            [max_x, max_y],
                            [min_x, max_y],
                        ],
                        holes: Vec::new(),
                    };
                }
            }
            "gr_poly" => {
                let pts = parse_pts_xy(node);
                if pts.len() >= 3 {
                    return BoardOutline {
                        outer: pts,
                        holes: Vec::new(),
                    };
                }
            }
            "gr_line" => {
                if let (Some(s), Some(e)) = (node.child_xy("start"), node.child_xy("end")) {
                    segments.push((kicad_to_world_xy(s[0], s[1]), kicad_to_world_xy(e[0], e[1])));
                }
            }
            "gr_arc" => {
                if let (Some(s), Some(m), Some(e)) = (
                    node.child_xy("start"),
                    node.child_xy("mid"),
                    node.child_xy("end"),
                ) {
                    let pts = discretize_arc_3pt(
                        kicad_to_world_xy(s[0], s[1]),
                        kicad_to_world_xy(m[0], m[1]),
                        kicad_to_world_xy(e[0], e[1]),
                        8,
                    );
                    for w in pts.windows(2) {
                        segments.push((w[0], w[1]));
                    }
                }
            }
            _ => {}
        }
    }

    if segments.is_empty() {
        return BoardOutline::default();
    }

    // Chain disconnected Edge.Cuts segments into closed polygons.
    let mut unused = vec![true; segments.len()];
    let mut loops: Vec<Vec<[f32; 2]>> = Vec::new();
    let tol2 = 0.05f32 * 0.05f32;

    for i in 0..segments.len() {
        if !unused[i] {
            continue;
        }
        unused[i] = false;
        let mut poly = vec![segments[i].0, segments[i].1];
        loop {
            let cur = *poly.last().unwrap();
            let mut found = None;
            for (j, &(a, b)) in segments.iter().enumerate() {
                if !unused[j] {
                    continue;
                }
                if dist2(cur, a) <= tol2 {
                    found = Some((j, b));
                    break;
                }
                if dist2(cur, b) <= tol2 {
                    found = Some((j, a));
                    break;
                }
            }
            if let Some((j, next_pt)) = found {
                unused[j] = false;
                poly.push(next_pt);
                if dist2(next_pt, poly[0]) <= tol2 && poly.len() >= 4 {
                    poly.pop();
                    break;
                }
            } else {
                break;
            }
        }
        if poly.len() >= 3 {
            loops.push(poly);
        }
    }

    if loops.is_empty() {
        warnings.push("Could not form closed loop from Edge.Cuts segments.".into());
        return BoardOutline::default();
    }

    // Largest area loop is outer contour; smaller ones are cutouts.
    loops.sort_by(|a, b| {
        polygon_abs_area(b)
            .partial_cmp(&polygon_abs_area(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut outer = loops.remove(0);
    if signed_area(&outer) < 0.0 {
        outer.reverse();
    }
    BoardOutline {
        outer,
        holes: loops,
    }
}

fn parse_pts_xy(parent: &SExpr) -> Vec<[f32; 2]> {
    let mut out = Vec::new();
    if let Some(pts_node) = parent.find_child("pts") {
        for xy in pts_node.children_with_tag("xy") {
            if let Some(items) = xy.as_list()
                && let (Some(x), Some(y)) = (items.get(1).and_then(SExpr::as_f32), items.get(2).and_then(SExpr::as_f32))
            {
                out.push(kicad_to_world_xy(x, y));
            }
        }
    }
    out
}

pub(crate) fn discretize_arc_3pt(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    steps: usize,
) -> Vec<[f32; 2]> {
    let d = 2.0 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
    if d.abs() < 1e-6 {
        return vec![p0, p2];
    }
    let p0_sq = p0[0] * p0[0] + p0[1] * p0[1];
    let p1_sq = p1[0] * p1[0] + p1[1] * p1[1];
    let p2_sq = p2[0] * p2[0] + p2[1] * p2[1];
    let cx = (p0_sq * (p1[1] - p2[1]) + p1_sq * (p2[1] - p0[1]) + p2_sq * (p0[1] - p1[1])) / d;
    let cy = (p0_sq * (p2[0] - p1[0]) + p1_sq * (p0[0] - p2[0]) + p2_sq * (p1[0] - p0[0])) / d;
    let r = ((p0[0] - cx).powi(2) + (p0[1] - cy).powi(2)).sqrt();

    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let a1 = (p1[1] - cy).atan2(p1[0] - cx);
    let a2 = (p2[1] - cy).atan2(p2[0] - cx);

    let tau = std::f32::consts::TAU;
    let norm = |a: f32| a.rem_euclid(tau);
    let span_ccw = norm(a2 - a0);
    let mid_ccw = norm(a1 - a0);
    let sweep = if mid_ccw <= span_ccw {
        span_ccw
    } else {
        span_ccw - tau
    };

    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let a = a0 + sweep * (i as f32 / steps as f32);
        out.push([cx + r * a.cos(), cy + r * a.sin()]);
    }
    out
}

fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

fn signed_area(poly: &[[f32; 2]]) -> f32 {
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn polygon_abs_area(poly: &[[f32; 2]]) -> f32 {
    signed_area(poly).abs()
}

pub(crate) fn parse_watts(raw: &str) -> Option<f32> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(num) = s.strip_suffix("mw") {
        num.trim().parse::<f32>().ok().map(|v| v * 1e-3)
    } else if let Some(num) = s.strip_suffix('w') {
        num.trim().parse::<f32>().ok()
    } else {
        s.parse::<f32>().ok()
    }
}
