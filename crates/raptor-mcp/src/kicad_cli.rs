//! Thin wrapper around `kicad-cli` for DRC, ERC, and fabrication package exports
//! (Gerber, Drill, BOM, STEP, PDF).

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Discovers `kicad-cli` via `PATH` and standard KiCad 8/9/10 install locations.
pub fn find_kicad_cli() -> Option<PathBuf> {
    if let Ok(out) = Command::new("kicad-cli").arg("--version").output()
        && out.status.success()
    {
        return Some(PathBuf::from("kicad-cli"));
    }
    let candidates: &[&str] = &[
        r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe",
        r"C:\Program Files\KiCad\9.0\bin\kicad-cli.exe",
        r"C:\Program Files\KiCad\8.0\bin\kicad-cli.exe",
        "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
        "/usr/bin/kicad-cli",
        "/usr/local/bin/kicad-cli",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn unique_tmp_json(prefix: &str) -> PathBuf {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("raptor-mcp-{prefix}-{ts}.json"))
}

pub fn run_drc(pcb_path: &Path, severity_filter: Option<&str>) -> Result<Value, String> {
    let Some(cli) = find_kicad_cli() else {
        return Ok(json!({
            "available": false,
            "error": "kicad-cli not found on PATH or standard KiCad 8/9/10 install directories. Install KiCad or add its bin/ folder to PATH."
        }));
    };
    let out_json = unique_tmp_json("drc");
    let status = Command::new(&cli)
        .args(["pcb", "drc", "--format", "json", "--output"])
        .arg(&out_json)
        .arg(pcb_path)
        .output()
        .map_err(|e| format!("failed to execute kicad-cli pcb drc: {e}"))?;

    if !out_json.is_file() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!("kicad-cli pcb drc failed without output JSON: {stderr}"));
    }
    let raw = std::fs::read_to_string(&out_json)
        .map_err(|e| format!("failed to read DRC report: {e}"))?;
    let _ = std::fs::remove_file(&out_json);
    let parsed: Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid DRC JSON: {e}"))?;

    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_severity: BTreeMap<String, usize> = BTreeMap::new();
    let mut top_items = Vec::new();
    let mut total_violations = 0usize;

    let sev_want = severity_filter.map(|s| s.to_ascii_lowercase());
    for section in ["violations", "unconnected_items", "schematic_parity"] {
        let Some(arr) = parsed.get(section).and_then(Value::as_array) else {
            continue;
        };
        for v in arr {
            let sev = v
                .get("severity")
                .and_then(Value::as_str)
                .unwrap_or("warning")
                .to_string();
            if let Some(want) = &sev_want
                && sev.to_ascii_lowercase() != *want
            {
                continue;
            }
            let vtype = v
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or(section)
                .to_string();
            *by_type.entry(vtype.clone()).or_insert(0) += 1;
            *by_severity.entry(sev.clone()).or_insert(0) += 1;
            total_violations += 1;
            if top_items.len() < 30 {
                let desc = v
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let items: Vec<Value> = v
                    .get("items")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .take(4)
                            .map(|it| {
                                json!({
                                    "description": it.get("description").and_then(Value::as_str).unwrap_or(""),
                                    "pos": it.get("pos"),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                top_items.push(json!({
                    "section": section,
                    "type": vtype,
                    "severity": sev,
                    "description": desc,
                    "items": items,
                }));
            }
        }
    }

    Ok(json!({
        "available": true,
        "kicad_cli": cli.display().to_string(),
        "total_violations": total_violations,
        "counts_by_severity": by_severity,
        "counts_by_type": by_type,
        "top_violations": top_items,
    }))
}

pub fn run_erc(sch_path: &Path) -> Result<Value, String> {
    let Some(cli) = find_kicad_cli() else {
        return Ok(json!({
            "available": false,
            "error": "kicad-cli not found on PATH or standard KiCad 8/9/10 install directories."
        }));
    };
    let out_json = unique_tmp_json("erc");
    let status = Command::new(&cli)
        .args(["sch", "erc", "--format", "json", "--output"])
        .arg(&out_json)
        .arg(sch_path)
        .output()
        .map_err(|e| format!("failed to execute kicad-cli sch erc: {e}"))?;

    if !out_json.is_file() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(format!("kicad-cli sch erc failed without output JSON: {stderr}"));
    }
    let raw = std::fs::read_to_string(&out_json)
        .map_err(|e| format!("failed to read ERC report: {e}"))?;
    let _ = std::fs::remove_file(&out_json);
    let parsed: Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid ERC JSON: {e}"))?;

    let mut by_severity: BTreeMap<String, usize> = BTreeMap::new();
    let mut top_items = Vec::new();
    let mut total = 0usize;
    if let Some(sheets) = parsed.get("sheets").and_then(Value::as_array) {
        for sheet in sheets {
            let sname = sheet.get("path").and_then(Value::as_str).unwrap_or("/");
            if let Some(viols) = sheet.get("violations").and_then(Value::as_array) {
                for v in viols {
                    let sev = v
                        .get("severity")
                        .and_then(Value::as_str)
                        .unwrap_or("warning")
                        .to_string();
                    *by_severity.entry(sev.clone()).or_insert(0) += 1;
                    total += 1;
                    if top_items.len() < 30 {
                        top_items.push(json!({
                            "sheet": sname,
                            "type": v.get("type").and_then(Value::as_str).unwrap_or(""),
                            "severity": sev,
                            "description": v.get("description").and_then(Value::as_str).unwrap_or(""),
                        }));
                    }
                }
            }
        }
    }

    Ok(json!({
        "available": true,
        "kicad_cli": cli.display().to_string(),
        "total_violations": total,
        "counts_by_severity": by_severity,
        "top_violations": top_items,
    }))
}

pub fn export_fab(
    pcb_path: &Path,
    sch_path: Option<&Path>,
    out_dir: &Path,
    formats: &[String],
) -> Result<Value, String> {
    let Some(cli) = find_kicad_cli() else {
        return Ok(json!({
            "available": false,
            "error": "kicad-cli not found on PATH or standard KiCad 8/9/10 install directories."
        }));
    };
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create out_dir '{}': {e}", out_dir.display()))?;

    let mut exported = Vec::new();
    let mut warnings = Vec::new();

    for fmt in formats {
        match fmt.to_ascii_lowercase().as_str() {
            "gerber" => {
                let d = out_dir.join("gerbers");
                let _ = std::fs::create_dir_all(&d);
                let out = Command::new(&cli)
                    .args(["pcb", "export", "gerbers", "--output"])
                    .arg(&d)
                    .arg(pcb_path)
                    .output()
                    .map_err(|e| format!("gerber export failed: {e}"))?;
                if out.status.success() {
                    exported.push(json!({"format": "gerber", "path": d.display().to_string()}));
                } else {
                    warnings.push(format!(
                        "gerber export failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            "drill" => {
                let d = out_dir.join("gerbers");
                let _ = std::fs::create_dir_all(&d);
                let out = Command::new(&cli)
                    .args(["pcb", "export", "drill", "--output"])
                    .arg(&d)
                    .arg(pcb_path)
                    .output()
                    .map_err(|e| format!("drill export failed: {e}"))?;
                if out.status.success() {
                    exported.push(json!({"format": "drill", "path": d.display().to_string()}));
                } else {
                    warnings.push(format!(
                        "drill export failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            "step" => {
                let f = out_dir.join("board.step");
                let out = Command::new(&cli)
                    .args(["pcb", "export", "step", "--output"])
                    .arg(&f)
                    .arg(pcb_path)
                    .output()
                    .map_err(|e| format!("step export failed: {e}"))?;
                if out.status.success() {
                    let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                    exported.push(json!({"format": "step", "path": f.display().to_string(), "bytes": size}));
                } else {
                    warnings.push(format!(
                        "step export failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            "pdf" => {
                let f = out_dir.join("board.pdf");
                let out = Command::new(&cli)
                    .args(["pcb", "export", "pdf", "--output"])
                    .arg(&f)
                    .arg(pcb_path)
                    .output()
                    .map_err(|e| format!("pdf export failed: {e}"))?;
                if out.status.success() {
                    let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                    exported.push(json!({"format": "pdf", "path": f.display().to_string(), "bytes": size}));
                } else {
                    warnings.push(format!(
                        "pdf export failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            "bom" => {
                let Some(sp) = sch_path else {
                    warnings.push("bom export skipped: no schematic loaded".into());
                    continue;
                };
                let f = out_dir.join("bom.csv");
                let out = Command::new(&cli)
                    .args(["sch", "export", "bom", "--output"])
                    .arg(&f)
                    .arg(sp)
                    .output()
                    .map_err(|e| format!("bom export failed: {e}"))?;
                if out.status.success() {
                    let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
                    exported.push(json!({"format": "bom", "path": f.display().to_string(), "bytes": size}));
                } else {
                    warnings.push(format!(
                        "bom export failed: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
            }
            other => {
                warnings.push(format!("unsupported export format '{other}'"));
            }
        }
    }

    Ok(json!({
        "available": true,
        "kicad_cli": cli.display().to_string(),
        "out_dir": out_dir.display().to_string(),
        "exported": exported,
        "warnings": warnings,
    }))
}
