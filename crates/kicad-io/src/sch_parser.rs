use crate::KicadIoError;
use crate::pcb_parser::parse_watts;
use crate::sexpr::{SExpr, parse_sexpr};
use pcb_core::{CancellationToken, PcbProject};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct SchematicDoc {
    pub kicad_version: u32,
    pub symbols: Vec<SchematicSymbol>,
    pub labels: Vec<String>,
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

    Ok(doc)
}

/// Enriches footprints inside `project` with schematic values, DNP flags, custom properties,
/// and component thermal power dissipation (`Power` / `TDP` / `Sim.PowerW`).
/// Returns the number of matched footprints updated.
pub fn merge_schematic_into_pcb(doc: &SchematicDoc, project: &mut PcbProject) -> usize {
    let mut updated = 0usize;
    for sym in &doc.symbols {
        if let Some(fp) = project.footprint_by_ref_mut(&sym.reference) {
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
            updated += 1;
        }
    }
    updated
}
