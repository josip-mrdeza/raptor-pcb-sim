//! Byte-span-preserving safe KiCad S-expression patcher for component values, `Sim.*`
//! parameters, DNP flags, and trace segment widths.
//!
//! Default policy (`in_place: true`):
//! 1. Apply minimal span-based replacements preserving formatting, comments, and embedded assets.
//! 2. Re-parse the entire modified document in-memory via `kicad-io` before writing anything.
//! 3. Create a timestamped `.bak` copy beside the original file (when `create_backup: true`).
//! 4. Write to a sibling temp file, fsync, and replace the target file safely on Windows/Unix.

use kicad_io::{parse_kicad_pcb_str, parse_kicad_sch_str};
use pcb_core::CancellationToken;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ComponentPatchEdit {
    pub reference: String,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub esr: Option<String>,
    #[serde(default)]
    pub dcr: Option<String>,
    #[serde(default)]
    pub rds_on: Option<String>,
    #[serde(default)]
    pub tdp_w: Option<String>,
    #[serde(default)]
    pub dnp: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TraceWidthEdit {
    #[serde(default)]
    pub segment_id: Option<u32>,
    #[serde(default)]
    pub net_name: Option<String>,
    pub width_mm: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PatchFileReport {
    pub source_path: String,
    pub written_path: Option<String>,
    pub backup_path: Option<String>,
    pub in_place: bool,
    pub dry_run: bool,
    pub validated: bool,
    pub edits_applied: usize,
    pub diff_preview: String,
}

#[derive(Debug, Clone)]
struct SpanNode<'a> {
    start: usize,
    end: usize,
    kind: SpanKind<'a>,
}

#[derive(Debug, Clone)]
enum SpanKind<'a> {
    Atom(&'a str),
    Str(&'a str),
    List(Vec<SpanNode<'a>>),
}

impl<'a> SpanNode<'a> {
    fn as_list(&self) -> Option<&[SpanNode<'a>]> {
        match &self.kind {
            SpanKind::List(items) => Some(items),
            _ => None,
        }
    }

    fn as_text(&self) -> Option<&'a str> {
        match self.kind {
            SpanKind::Atom(s) | SpanKind::Str(s) => Some(s),
            SpanKind::List(_) => None,
        }
    }

    fn tag(&self) -> Option<&'a str> {
        self.as_list()?.first()?.as_text()
    }

    fn find_child(&self, tag: &str) -> Option<&SpanNode<'a>> {
        self.as_list()?.iter().find(|n| n.tag() == Some(tag))
    }

    fn children_with_tag<'b>(&'b self, tag: &'b str) -> impl Iterator<Item = &'b SpanNode<'a>> {
        self.as_list()
            .unwrap_or(&[])
            .iter()
            .filter(move |n| n.tag() == Some(tag))
    }
}

/// Parses S-expression byte spans (`start..end` exact slices into `input`).
fn parse_spans(input: &str) -> Result<SpanNode<'_>, String> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<(usize, Vec<SpanNode<'_>>)> = Vec::with_capacity(32);
    let mut root: Option<SpanNode<'_>> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => {
                stack.push((i, Vec::new()));
                i += 1;
            }
            b')' => {
                let (start, items) = stack
                    .pop()
                    .ok_or_else(|| format!("unexpected ')' at byte {i}"))?;
                let node = SpanNode {
                    start,
                    end: i + 1,
                    kind: SpanKind::List(items),
                };
                if let Some((_, parent)) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                    break;
                }
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                let inner_start = i;
                let mut closed = false;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                    } else if ch == b'"' {
                        let inner_end = i;
                        i += 1;
                        let node = SpanNode {
                            start,
                            end: i,
                            kind: SpanKind::Str(&input[inner_start..inner_end]),
                        };
                        if let Some((_, parent)) = stack.last_mut() {
                            parent.push(node);
                        } else {
                            root = Some(node);
                        }
                        closed = true;
                        break;
                    } else {
                        i += 1;
                    }
                }
                if !closed {
                    return Err(format!("unterminated string starting at byte {start}"));
                }
            }
            _ => {
                let start = i;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch.is_ascii_whitespace() || ch == b'(' || ch == b')' || ch == b'"' {
                        break;
                    }
                    i += 1;
                }
                let node = SpanNode {
                    start,
                    end: i,
                    kind: SpanKind::Atom(&input[start..i]),
                };
                if let Some((_, parent)) = stack.last_mut() {
                    parent.push(node);
                } else {
                    root = Some(node);
                }
            }
        }
    }

    if !stack.is_empty() {
        return Err("unclosed '(' in S-expression".into());
    }
    root.ok_or_else(|| "empty S-expression".into())
}

fn escape_sexpr_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn apply_replacements(src: &str, mut reps: Vec<(usize, usize, String)>) -> Result<String, String> {
    reps.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    // Detect overlapping spans
    for win in reps.windows(2) {
        if win[0].1 > win[1].0 {
            return Err(format!(
                "internal patch conflict: overlapping byte spans {}..{} and {}..{}",
                win[0].0, win[0].1, win[1].0, win[1].1
            ));
        }
    }
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    for (s, e, rep) in reps {
        out.push_str(&src[cursor..s]);
        out.push_str(&rep);
        cursor = e;
    }
    out.push_str(&src[cursor..]);
    Ok(out)
}

fn build_diff_preview(old: &str, new: &str, max_lines: usize) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut out = Vec::new();
    let common = old_lines.len().min(new_lines.len());
    let mut shown = 0usize;
    for idx in 0..common {
        if old_lines[idx] != new_lines[idx] {
            if shown < max_lines {
                out.push(format!("@@ line {} @@", idx + 1));
                out.push(format!("-{}", old_lines[idx]));
                out.push(format!("+{}", new_lines[idx]));
                shown += 1;
            } else {
                out.push("... (diff truncated)".into());
                return out.join("\n");
            }
        }
    }
    if new_lines.len() > common && shown < max_lines {
        for (idx, line) in new_lines.iter().enumerate().skip(common) {
            if shown >= max_lines {
                out.push("... (diff truncated)".into());
                break;
            }
            out.push(format!("+{} (line {})", line, idx + 1));
            shown += 1;
        }
    } else if old_lines.len() > common && shown < max_lines {
        for (idx, line) in old_lines.iter().enumerate().skip(common) {
            if shown >= max_lines {
                out.push("... (diff truncated)".into());
                break;
            }
            out.push(format!("-{} (line {})", line, idx + 1));
            shown += 1;
        }
    }
    out.join("\n")
}

fn next_rev_path(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("board");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("kicad_pcb");
    for n in 1..=9999 {
        let cand = parent.join(format!("{stem}.rev{n}.{ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    parent.join(format!("{stem}.rev.{ext}"))
}

fn write_patched_file(
    source_path: &Path,
    new_text: &str,
    in_place: bool,
    create_backup: bool,
) -> Result<(PathBuf, Option<PathBuf>), String> {
    if !in_place {
        let dest = next_rev_path(source_path);
        let tmp = dest.with_extension("raptor_tmp");
        write_and_sync(&tmp, new_text.as_bytes())?;
        fs::rename(&tmp, &dest)
            .map_err(|e| format!("failed to finalize '{}': {e}", dest.display()))?;
        return Ok((dest, None));
    }

    let backup_path = if create_backup {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let fname = source_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("board.kicad_pcb");
        let bak = source_path.with_file_name(format!("{fname}.{ts}.bak"));
        fs::copy(source_path, &bak)
            .map_err(|e| format!("failed to write backup '{}': {e}", bak.display()))?;
        Some(bak)
    } else {
        None
    };

    let tmp_name = format!(
        "{}.raptor_tmp",
        source_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("board")
    );
    let tmp = source_path.with_file_name(tmp_name);
    write_and_sync(&tmp, new_text.as_bytes())?;

    // Windows rename fails if destination already exists; fall back cleanly while .bak protects original.
    if let Err(rename_err) = fs::rename(&tmp, source_path) {
        if let Err(copy_err) = fs::copy(&tmp, source_path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "atomic replace failed (rename: {rename_err}; copy: {copy_err})"
            ));
        }
        let _ = fs::remove_file(&tmp);
    }

    Ok((source_path.to_path_buf(), backup_path))
}

fn write_and_sync(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = File::create(path)
        .map_err(|e| format!("failed to create temp file '{}': {e}", path.display()))?;
    f.write_all(bytes)
        .map_err(|e| format!("failed to write temp file '{}': {e}", path.display()))?;
    f.sync_all()
        .map_err(|e| format!("failed to sync temp file '{}': {e}", path.display()))?;
    Ok(())
}

fn find_footprint_ref<'a>(fp_node: &SpanNode<'a>) -> Option<&'a str> {
    for prop in fp_node.children_with_tag("property") {
        let items = prop.as_list()?;
        if items.get(1).and_then(SpanNode::as_text) == Some("Reference") {
            return items.get(2).and_then(SpanNode::as_text);
        }
    }
    for fpt in fp_node.children_with_tag("fp_text") {
        let items = fpt.as_list()?;
        if items.get(1).and_then(SpanNode::as_text) == Some("reference") {
            return items.get(2).and_then(SpanNode::as_text);
        }
    }
    None
}

fn find_symbol_ref<'a>(sym_node: &SpanNode<'a>) -> Option<&'a str> {
    for prop in sym_node.children_with_tag("property") {
        let items = prop.as_list()?;
        if items.get(1).and_then(SpanNode::as_text) == Some("Reference") {
            return items.get(2).and_then(SpanNode::as_text);
        }
    }
    None
}

fn build_pcb_property_edits(
    node: &SpanNode<'_>,
    edit: &ComponentPatchEdit,
    is_sch: bool,
    reps: &mut Vec<(usize, usize, String)>,
    edits_applied: &mut usize,
) {
    let mut desired: Vec<(&str, String)> = Vec::new();
    if let Some(v) = &edit.value {
        desired.push(("Value", v.clone()));
    }
    if let Some(v) = &edit.esr {
        desired.push(("Sim.ESR", v.clone()));
    }
    if let Some(v) = &edit.dcr {
        desired.push(("Sim.DCR", v.clone()));
    }
    if let Some(v) = &edit.rds_on {
        desired.push(("Sim.RdsOn", v.clone()));
    }
    if let Some(v) = &edit.tdp_w {
        desired.push(("Sim.PowerW", v.clone()));
    }

    let mut inserts = String::new();
    for (key, new_val) in desired {
        let mut updated = false;
        for prop in node.children_with_tag("property") {
            if let Some(items) = prop.as_list()
                && items.get(1).and_then(SpanNode::as_text) == Some(key)
                && let Some(val_node) = items.get(2)
            {
                reps.push((val_node.start, val_node.end, escape_sexpr_str(&new_val)));
                *edits_applied += 1;
                updated = true;
                break;
            }
        }
        if !updated && !is_sch && key == "Value" {
            for fpt in node.children_with_tag("fp_text") {
                if let Some(items) = fpt.as_list()
                    && items.get(1).and_then(SpanNode::as_text) == Some("value")
                    && let Some(val_node) = items.get(2)
                {
                    reps.push((val_node.start, val_node.end, escape_sexpr_str(&new_val)));
                    *edits_applied += 1;
                    updated = true;
                    break;
                }
            }
        }
        if !updated {
            if is_sch {
                inserts.push_str(&format!(
                    "\n\t\t(property {} {} (at 0 0 0)\n\t\t\t(effects (font (size 1.27 1.27)) (hide yes))\n\t\t)",
                    escape_sexpr_str(key),
                    escape_sexpr_str(&new_val)
                ));
            } else {
                inserts.push_str(&format!(
                    "\n    (property {} {} (at 0 0 0) (layer \"F.Fab\") (hide yes))",
                    escape_sexpr_str(key),
                    escape_sexpr_str(&new_val)
                ));
            }
            *edits_applied += 1;
        }
    }

    if let Some(dnp) = edit.dnp {
        if is_sch {
            if let Some(dnp_node) = node.find_child("dnp")
                && let Some(val_node) = dnp_node.as_list().and_then(|l| l.get(1))
            {
                reps.push((
                    val_node.start,
                    val_node.end,
                    if dnp { "yes" } else { "no" }.to_string(),
                ));
                *edits_applied += 1;
            } else {
                inserts.push_str(&format!("\n\t\t(dnp {})", if dnp { "yes" } else { "no" }));
                *edits_applied += 1;
            }
        } else if let Some(attr_node) = node.find_child("attr")
            && let Some(items) = attr_node.as_list()
        {
            let has_dnp = items.iter().skip(1).any(|n| n.as_text() == Some("dnp"));
            if dnp && !has_dnp {
                reps.push((attr_node.end - 1, attr_node.end - 1, " dnp".to_string()));
                *edits_applied += 1;
            } else if !dnp && has_dnp {
                let kept: Vec<&str> = items
                    .iter()
                    .skip(1)
                    .filter_map(SpanNode::as_text)
                    .filter(|t| *t != "dnp")
                    .collect();
                let rebuilt = if kept.is_empty() {
                    String::new()
                } else {
                    format!("(attr {})", kept.join(" "))
                };
                reps.push((attr_node.start, attr_node.end, rebuilt));
                *edits_applied += 1;
            }
        } else if dnp {
            inserts.push_str("\n    (attr dnp)");
            *edits_applied += 1;
        }
    }

    if !inserts.is_empty() {
        reps.push((node.end - 1, node.end - 1, inserts));
    }
}

/// Patches component values / `Sim.*` properties / DNP in a `.kicad_pcb` file.
pub fn patch_pcb_components(
    pcb_path: &Path,
    edits: &[ComponentPatchEdit],
    dry_run: bool,
    in_place: bool,
    create_backup: bool,
) -> Result<PatchFileReport, String> {
    let original = fs::read_to_string(pcb_path)
        .map_err(|e| format!("failed to read '{}': {e}", pcb_path.display()))?;
    let root = parse_spans(&original)?;
    if root.tag() != Some("kicad_pcb") {
        return Err("file root is not (kicad_pcb ...)".into());
    }

    let edit_map: BTreeMap<String, &ComponentPatchEdit> = edits
        .iter()
        .map(|e| (e.reference.trim().to_string(), e))
        .collect();

    let mut reps = Vec::new();
    let mut edits_applied = 0usize;
    let mut matched_refs = std::collections::HashSet::new();
    for fp_node in root.children_with_tag("footprint") {
        if let Some(r) = find_footprint_ref(fp_node)
            && let Some(edit) = edit_map.get(r)
        {
            matched_refs.insert(r.to_string());
            build_pcb_property_edits(fp_node, edit, false, &mut reps, &mut edits_applied);
        }
    }

    if matched_refs.is_empty() {
        let missing: Vec<&str> = edit_map.keys().map(String::as_str).collect();
        return Err(format!("no matching footprints found for: {}", missing.join(", ")));
    }

    let updated = apply_replacements(&original, reps)?;
    // Validate full modified S-expression with kicad-io BEFORE touching disk!
    parse_kicad_pcb_str(&updated, &CancellationToken::new())
        .map_err(|e| format!("patched PCB failed kicad-io validation (aborted): {e}"))?;

    let diff_preview = build_diff_preview(&original, &updated, 40);
    let (written_path, backup_path) = if dry_run {
        (None, None)
    } else {
        let (wp, bp) = write_patched_file(pcb_path, &updated, in_place, create_backup)?;
        (
            Some(wp.display().to_string()),
            bp.map(|p| p.display().to_string()),
        )
    };

    Ok(PatchFileReport {
        source_path: pcb_path.display().to_string(),
        written_path,
        backup_path,
        in_place,
        dry_run,
        validated: true,
        edits_applied,
        diff_preview,
    })
}

/// Synchronizes component value / `Sim.*` / DNP edits into a `.kicad_sch` file.
pub fn patch_sch_components(
    sch_path: &Path,
    edits: &[ComponentPatchEdit],
    dry_run: bool,
    in_place: bool,
    create_backup: bool,
) -> Result<Option<PatchFileReport>, String> {
    let original = fs::read_to_string(sch_path)
        .map_err(|e| format!("failed to read '{}': {e}", sch_path.display()))?;
    let root = parse_spans(&original)?;
    if root.tag() != Some("kicad_sch") {
        return Err("file root is not (kicad_sch ...)".into());
    }

    let edit_map: BTreeMap<String, &ComponentPatchEdit> = edits
        .iter()
        .map(|e| (e.reference.trim().to_string(), e))
        .collect();

    let mut reps = Vec::new();
    let mut edits_applied = 0usize;
    for sym_node in root.children_with_tag("symbol") {
        if sym_node.find_child("lib_id").is_none() {
            continue;
        }
        if let Some(r) = find_symbol_ref(sym_node)
            && let Some(edit) = edit_map.get(r)
        {
            build_pcb_property_edits(sym_node, edit, true, &mut reps, &mut edits_applied);
        }
    }

    if edits_applied == 0 {
        return Ok(None);
    }

    let updated = apply_replacements(&original, reps)?;
    parse_kicad_sch_str(&updated, &CancellationToken::new())
        .map_err(|e| format!("patched schematic failed kicad-io validation (aborted): {e}"))?;

    let diff_preview = build_diff_preview(&original, &updated, 40);
    let (written_path, backup_path) = if dry_run {
        (None, None)
    } else {
        let (wp, bp) = write_patched_file(sch_path, &updated, in_place, create_backup)?;
        (
            Some(wp.display().to_string()),
            bp.map(|p| p.display().to_string()),
        )
    };

    Ok(Some(PatchFileReport {
        source_path: sch_path.display().to_string(),
        written_path,
        backup_path,
        in_place,
        dry_run,
        validated: true,
        edits_applied,
        diff_preview,
    }))
}

/// Patches trace segment `(width ...)` entries by 1-based `segment_id` or `net_name`.
pub fn patch_pcb_trace_widths(
    pcb_path: &Path,
    edits: &[TraceWidthEdit],
    dry_run: bool,
    in_place: bool,
    create_backup: bool,
) -> Result<PatchFileReport, String> {
    for edit in edits {
        if !edit.width_mm.is_finite() || !(0.05..=25.0).contains(&edit.width_mm) {
            return Err(format!(
                "invalid trace width {} mm (must be within 0.05..=25.0 mm)",
                edit.width_mm
            ));
        }
        if edit.segment_id.is_none() && edit.net_name.is_none() {
            return Err("each trace edit must specify either segment_id or net_name".into());
        }
    }

    let original = fs::read_to_string(pcb_path)
        .map_err(|e| format!("failed to read '{}': {e}", pcb_path.display()))?;
    let root = parse_spans(&original)?;
    if root.tag() != Some("kicad_pcb") {
        return Err("file root is not (kicad_pcb ...)".into());
    }

    // Build KiCad 7–9 numeric net ID -> name map for `(net <id>)` matching.
    let mut id_to_name: BTreeMap<String, String> = BTreeMap::new();
    for net_node in root.children_with_tag("net") {
        if let Some(items) = net_node.as_list()
            && let (Some(id), Some(name)) = (
                items.get(1).and_then(SpanNode::as_text),
                items.get(2).and_then(SpanNode::as_text),
            )
        {
            id_to_name.insert(id.to_string(), name.to_string());
        }
    }

    let mut width_by_seg_span: BTreeMap<usize, (usize, usize, f32)> = BTreeMap::new();
    for (idx, seg_node) in root.children_with_tag("segment").enumerate() {
        let seg_id = idx as u32 + 1;
        let seg_net_name = seg_node
            .find_child("net")
            .and_then(|n| n.as_list())
            .and_then(|l| l.get(1))
            .and_then(SpanNode::as_text)
            .map(|tok| id_to_name.get(tok).map(String::as_str).unwrap_or(tok));

        for edit in edits {
            let matches_id = edit.segment_id == Some(seg_id);
            let matches_net = edit
                .net_name
                .as_deref()
                .is_some_and(|want| seg_net_name == Some(want));
            if (matches_id || matches_net)
                && let Some(width_node) = seg_node.find_child("width")
                && let Some(val_node) = width_node.as_list().and_then(|l| l.get(1))
            {
                width_by_seg_span.insert(val_node.start, (val_node.start, val_node.end, edit.width_mm));
            }
        }
    }

    if width_by_seg_span.is_empty() {
        return Err("no matching trace segments found for requested edits".into());
    }

    let reps: Vec<(usize, usize, String)> = width_by_seg_span
        .into_values()
        .map(|(s, e, w)| (s, e, format_mm(w)))
        .collect();
    let edits_applied = reps.len();

    let updated = apply_replacements(&original, reps)?;
    parse_kicad_pcb_str(&updated, &CancellationToken::new())
        .map_err(|e| format!("patched PCB failed kicad-io validation (aborted): {e}"))?;

    let diff_preview = build_diff_preview(&original, &updated, 40);
    let (written_path, backup_path) = if dry_run {
        (None, None)
    } else {
        let (wp, bp) = write_patched_file(pcb_path, &updated, in_place, create_backup)?;
        (
            Some(wp.display().to_string()),
            bp.map(|p| p.display().to_string()),
        )
    };

    Ok(PatchFileReport {
        source_path: pcb_path.display().to_string(),
        written_path,
        backup_path,
        in_place,
        dry_run,
        validated: true,
        edits_applied,
        diff_preview,
    })
}

fn format_mm(v: f32) -> String {
    let s = format!("{v:.4}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}
