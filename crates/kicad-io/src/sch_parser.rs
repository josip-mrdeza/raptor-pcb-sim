use crate::KicadIoError;
use crate::pcb_parser::parse_watts;
use crate::sexpr::{SExpr, parse_sexpr};
use pcb_core::{CancellationToken, PcbProject};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct LibSymbolMeta {
    pub description: String,
    pub pin_names: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct SchematicDoc {
    pub kicad_version: u32,
    pub lib_symbols: BTreeMap<String, LibSymbolMeta>,
    pub symbols: Vec<SchematicSymbol>,
    pub labels: Vec<String>,
    pub sheet_files: Vec<String>,
    pub wire_count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SchematicSymbol {
    pub lib_id: String,
    pub reference: String,
    pub value: String,
    pub footprint: String,
    pub dnp: bool,
    pub exclude_from_sim: bool,
    pub power_dissipation_w: Option<f32>,
    pub properties: BTreeMap<String, String>,
}

/// Parses a KiCad 7–10 `.kicad_sch` file from disk.
pub fn parse_kicad_sch_file(
    path: &Path,
    cancel: &CancellationToken,
) -> Result<SchematicDoc, KicadIoError> {
    cancel.check()?;
    let text = fs::read_to_string(path).map_err(|source| KicadIoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_kicad_sch_str(&text, cancel)
}

/// Parses a KiCad 7–10 `.kicad_sch` string.
pub fn parse_kicad_sch_str(
    input: &str,
    cancel: &CancellationToken,
) -> Result<SchematicDoc, KicadIoError> {
    let root = parse_sexpr(input, cancel)?;
    if root.tag() != Some("kicad_sch") {
        return Err(KicadIoError::InvalidFormat(format!(
            "expected root tag 'kicad_sch', found {:?}",
            root.tag()
        )));
    }

    let mut doc = SchematicDoc {
        kicad_version: root
            .child_arg_text("version")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0),
        ..Default::default()
    };

    if let Some(lib_syms) = root.find_child("lib_symbols") {
        fn collect_lib_pins(node: &SExpr, pin_names: &mut BTreeMap<String, String>) {
            for pin in node.children_with_tag("pin") {
                let num = pin.child_arg_text("number").unwrap_or("").trim();
                let name = pin.child_arg_text("name").unwrap_or("").trim();
                if !num.is_empty() && !name.is_empty() && name != "~" {
                    pin_names.insert(num.to_string(), name.to_string());
                }
            }
            for sub in node.children_with_tag("symbol") {
                collect_lib_pins(sub, pin_names);
            }
        }

        for sym_def in lib_syms.children_with_tag("symbol") {
            let Some(lib_id) = sym_def.first_arg_text() else {
                continue;
            };
            let mut meta = LibSymbolMeta::default();
            for prop in sym_def.children_with_tag("property") {
                let Some(items) = prop.as_list() else {
                    continue;
                };
                if let (Some(k), Some(v)) = (
                    items.get(1).and_then(SExpr::as_text),
                    items.get(2).and_then(SExpr::as_text),
                ) && (k.eq_ignore_ascii_case("Description")
                    || k.eq_ignore_ascii_case("ki_description"))
                    && !v.trim().is_empty()
                    && meta.description.is_empty()
                {
                    meta.description = v.trim().to_string();
                }
            }
            collect_lib_pins(sym_def, &mut meta.pin_names);
            if !meta.description.is_empty() || !meta.pin_names.is_empty() {
                doc.lib_symbols.insert(lib_id.to_string(), meta);
            }
        }
    }

    for sym_node in root.children_with_tag("symbol") {
        // Skip library symbol definitions nested inside `(lib_symbols ...)` — we are iterating direct children of root.
        let lib_id = sym_node.child_arg_text("lib_id").unwrap_or("").to_string();
        if lib_id.is_empty() {
            continue;
        }
        let dnp = sym_node.child_arg_text("dnp") == Some("yes");
        let exclude_from_sim = sym_node.child_arg_text("exclude_from_sim") == Some("yes");

        let mut sym = SchematicSymbol {
            lib_id,
            dnp,
            exclude_from_sim,
            ..Default::default()
        };

        for prop in sym_node.children_with_tag("property") {
            let Some(items) = prop.as_list() else {
                continue;
            };
            if let (Some(k), Some(v)) = (
                items.get(1).and_then(SExpr::as_text),
                items.get(2).and_then(SExpr::as_text),
            ) {
                if k == "Reference" {
                    sym.reference = v.to_string();
                } else if k == "Value" {
                    sym.value = v.to_string();
                } else if k == "Footprint" {
                    sym.footprint = v.to_string();
                } else {
                    if k.eq_ignore_ascii_case("power")
                        || k.eq_ignore_ascii_case("tdp")
                        || k.eq_ignore_ascii_case("sim.powerw")
                    {
                        sym.power_dissipation_w = parse_watts(v);
                    }
                    sym.properties.insert(k.to_string(), v.to_string());
                }
            }
        }

        if !sym.reference.is_empty() {
            doc.symbols.push(sym);
        }
    }

    doc.wire_count = root.children_with_tag("wire").count();
    for tag in ["local_label", "label", "global_label", "hierarchical_label"] {
        for lbl in root.children_with_tag(tag) {
            if let Some(name) = lbl.first_arg_text() {
                doc.labels.push(name.to_string());
            }
        }
    }

    // Parse hierarchical sub-sheet references: `(sheet ... (property "Sheetfile" "sub.kicad_sch"))`
    for sheet_node in root.children_with_tag("sheet") {
        for prop in sheet_node.children_with_tag("property") {
            let Some(items) = prop.as_list() else {
                continue;
            };
            if let (Some(k), Some(v)) = (
                items.get(1).and_then(SExpr::as_text),
                items.get(2).and_then(SExpr::as_text),
            ) && (k.eq_ignore_ascii_case("Sheetfile") || k.eq_ignore_ascii_case("Sheet file"))
                && !v.trim().is_empty()
            {
                doc.sheet_files.push(v.trim().to_string());
            }
        }
    }

    Ok(doc)
}

/// Automatically discovers and parses the matching KiCad schematic (and any recursively
/// referenced hierarchical sub-sheets) from the same directory as `pcb_path`.
///
/// Discovery priority:
/// 1. Exact stem match `<pcb_stem>.kicad_sch` (case-insensitive).
/// 2. `<project_stem>.kicad_sch` matching a sibling `.kicad_pro` file.
/// 3. Root `.kicad_sch` files in the directory not referenced as a sub-sheet of another sheet.
/// 4. All `.kicad_sch` files in the directory (fallback).
///
/// Multi-unit symbols with the same `reference` are deduplicated while merging non-empty
/// values, `lib_id`, `dnp`, `power_dissipation_w`, and custom properties.
pub fn discover_and_load_schematics_for_pcb(
    pcb_path: &Path,
    cancel: &CancellationToken,
) -> Result<Option<(SchematicDoc, Vec<PathBuf>)>, KicadIoError> {
    cancel.check()?;
    let Some(dir) = pcb_path.parent() else {
        return Ok(None);
    };
    if !dir.is_dir() {
        return Ok(None);
    }

    let entries: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok().map(|de| de.path())).collect(),
        Err(_) => return Ok(None),
    };

    let sch_files: Vec<PathBuf> = entries
        .iter()
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("kicad_sch"))
        })
        .cloned()
        .collect();
    if sch_files.is_empty() {
        return Ok(None);
    }

    let pcb_stem = pcb_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // 1. Exact stem match with the PCB file.
    let mut roots: Vec<PathBuf> = sch_files
        .iter()
        .filter(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.to_ascii_lowercase() == pcb_stem)
        })
        .cloned()
        .collect();

    // 2. Match a sibling `.kicad_pro` stem if PCB had a different stem.
    if roots.is_empty() {
        let pro_stems: HashSet<String> = entries
            .iter()
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("kicad_pro"))
            })
            .filter_map(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
            })
            .collect();
        roots = sch_files
            .iter()
            .filter(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| pro_stems.contains(&s.to_ascii_lowercase()))
            })
            .cloned()
            .collect();
    }

    // 3. Identify unreferenced root schematics in the directory.
    if roots.is_empty() {
        let mut referenced: HashSet<String> = HashSet::new();
        for sf in &sch_files {
            if let Ok(d) = parse_kicad_sch_file(sf, cancel) {
                for child in d.sheet_files {
                    if let Some(fname) = Path::new(&child).file_name().and_then(|s| s.to_str()) {
                        referenced.insert(fname.to_ascii_lowercase());
                    }
                }
            }
        }
        roots = sch_files
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_none_or(|f| !referenced.contains(&f.to_ascii_lowercase()))
            })
            .cloned()
            .collect();
    }

    // 4. Fallback: load every schematic in the directory.
    if roots.is_empty() {
        roots = sch_files;
    }
    roots.sort();

    let mut visited: HashSet<PathBuf> = HashSet::new();
    let mut loaded_files: Vec<PathBuf> = Vec::new();
    let mut merged_doc = SchematicDoc::default();
    let mut sym_index: BTreeMap<String, usize> = BTreeMap::new();

    fn visit_sheet(
        path: &Path,
        cancel: &CancellationToken,
        visited: &mut HashSet<PathBuf>,
        loaded_files: &mut Vec<PathBuf>,
        merged_doc: &mut SchematicDoc,
        sym_index: &mut BTreeMap<String, usize>,
    ) -> Result<(), KicadIoError> {
        cancel.check()?;
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !visited.insert(canon) || !path.is_file() {
            return Ok(());
        }
        let doc = parse_kicad_sch_file(path, cancel)?;
        loaded_files.push(path.to_path_buf());

        merged_doc.kicad_version = merged_doc.kicad_version.max(doc.kicad_version);
        merged_doc.wire_count += doc.wire_count;
        merged_doc.labels.extend(doc.labels);
        for (k, v) in doc.lib_symbols {
            merged_doc.lib_symbols.entry(k).or_insert(v);
        }

        for sym in doc.symbols {
            if let Some(&idx) = sym_index.get(&sym.reference) {
                let dst = &mut merged_doc.symbols[idx];
                if dst.lib_id.is_empty() && !sym.lib_id.is_empty() {
                    dst.lib_id = sym.lib_id;
                }
                if dst.value.is_empty() && !sym.value.is_empty() {
                    dst.value = sym.value;
                }
                if dst.footprint.is_empty() && !sym.footprint.is_empty() {
                    dst.footprint = sym.footprint;
                }
                dst.dnp = dst.dnp || sym.dnp;
                dst.exclude_from_sim = dst.exclude_from_sim || sym.exclude_from_sim;
                if dst.power_dissipation_w.is_none() {
                    dst.power_dissipation_w = sym.power_dissipation_w;
                }
                for (k, v) in sym.properties {
                    dst.properties.entry(k).or_insert(v);
                }
            } else {
                let idx = merged_doc.symbols.len();
                sym_index.insert(sym.reference.clone(), idx);
                merged_doc.symbols.push(sym);
            }
        }

        if let Some(parent) = path.parent() {
            for rel in doc.sheet_files {
                let child = parent.join(&rel);
                if child.is_file() {
                    let _ = visit_sheet(&child, cancel, visited, loaded_files, merged_doc, sym_index);
                }
            }
        }
        Ok(())
    }

    for r in &roots {
        visit_sheet(
            r,
            cancel,
            &mut visited,
            &mut loaded_files,
            &mut merged_doc,
            &mut sym_index,
        )?;
    }

    if loaded_files.is_empty() {
        Ok(None)
    } else {
        Ok(Some((merged_doc, loaded_files)))
    }
}

/// Enriches footprints inside `project` with schematic `lib_id`, values, DNP flags,
/// custom electrical properties (`ESR`, `DCR`, `Rds_on`, `Vf`, `Vbr`, `Sim.*`),
/// and component thermal power dissipation (`Power` / `TDP` / `Sim.PowerW`).
/// Returns the number of matched footprints updated.
pub fn merge_schematic_into_pcb(doc: &SchematicDoc, project: &mut PcbProject) -> usize {
    let mut updated = 0usize;
    for sym in &doc.symbols {
        if let Some(fp) = project.footprint_by_ref_mut(&sym.reference) {
            if !sym.lib_id.is_empty() {
                fp.symbol_lib_id = Some(sym.lib_id.clone());
            }
            if !sym.value.is_empty() {
                fp.value = sym.value.clone();
            }
            fp.dnp = fp.dnp || sym.dnp;
            if let Some(w) = sym.power_dissipation_w {
                fp.power_dissipation_w = w;
            }
            for (k, v) in &sym.properties {
                fp.properties.insert(k.clone(), v.clone());
            }
            if let Some(meta) = doc.lib_symbols.get(&sym.lib_id) {
                if !meta.description.is_empty() {
                    fp.properties
                        .entry("Sim.SymbolDesc".to_string())
                        .or_insert_with(|| meta.description.clone());
                }
                if !meta.pin_names.is_empty() {
                    let pin_map_str = meta
                        .pin_names
                        .iter()
                        .map(|(num, name)| format!("{num}={name}"))
                        .collect::<Vec<_>>()
                        .join(",");
                    fp.properties
                        .entry("Sim.PinMap".to_string())
                        .or_insert(pin_map_str);
                }
            }
            updated += 1;
        }
    }
    updated
}
