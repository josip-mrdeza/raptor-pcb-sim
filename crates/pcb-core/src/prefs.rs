use crate::color::{ColormapKind, UiColorSchema};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const PREFS_SCHEMA_VERSION: u32 = 1;
pub const PRESETS_FILENAME: &str = "raptor_presets.json";

#[derive(Debug, Error)]
pub enum PrefsError {
    #[error("I/O error accessing preferences at '{path}': {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("JSON parse/serialize error for '{path}': {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ComputeBackendPref {
    #[default]
    AutoGpuThenCpu,
    ForceGpuWgpu,
    ForceCpuRayon,
}

impl ComputeBackendPref {
    pub const ALL: &'static [ComputeBackendPref] = &[
        ComputeBackendPref::AutoGpuThenCpu,
        ComputeBackendPref::ForceGpuWgpu,
        ComputeBackendPref::ForceCpuRayon,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ComputeBackendPref::AutoGpuThenCpu => "Auto (GPU → CPU fallback)",
            ComputeBackendPref::ForceGpuWgpu => "Force GPU (wgpu WGSL)",
            ComputeBackendPref::ForceCpuRayon => "Force CPU (Rayon)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimDefaults {
    pub cell_size_mm: f32,
    pub max_ir_iterations: u32,
    pub ir_convergence_tol: f32,
    pub sor_omega: f32,
    pub thermal_duration_s: f32,
    pub thermal_ambient_c: f32,
    pub thermal_h_top: f32,
    pub thermal_h_bottom: f32,
    pub enable_electro_thermal_coupling: bool,
    pub coupling_interval_s: f32,
    pub sample_interval_s: f32,
    pub default_probe_radius_mm: f32,
}

impl Default for SimDefaults {
    fn default() -> Self {
        Self {
            cell_size_mm: 0.5,
            max_ir_iterations: 4000,
            ir_convergence_tol: 1e-4,
            sor_omega: 1.82,
            thermal_duration_s: 30.0,
            thermal_ambient_c: 25.0,
            thermal_h_top: 12.0,
            thermal_h_bottom: 8.0,
            enable_electro_thermal_coupling: true,
            coupling_interval_s: 5.0,
            sample_interval_s: 0.5,
            default_probe_radius_mm: 2.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualSettings {
    pub colormap: ColormapKind,
    pub auto_ghost_on_heatmap: bool,
    pub ghost_board_opacity: f32,
    pub show_components: bool,
    pub show_probes: bool,
    pub show_silkscreen: bool,
    pub show_grid_floor: bool,
}

impl Default for VisualSettings {
    fn default() -> Self {
        Self {
            colormap: ColormapKind::Inferno,
            auto_ghost_on_heatmap: true,
            ghost_board_opacity: 0.28,
            show_components: true,
            show_probes: true,
            show_silkscreen: true,
            show_grid_floor: true,
        }
    }
}

/// Named preset combining simulation defaults, visualization settings, and UI color schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimPreset {
    pub sim_defaults: SimDefaults,
    pub visual_settings: VisualSettings,
    #[serde(default)]
    pub ui_colors: UiColorSchema,
}

/// Versioned application preferences stored in `raptor_presets.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppPreferences {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub compute_backend: ComputeBackendPref,
    /// `0` = automatic logical core count.
    #[serde(default)]
    pub cpu_threads: usize,
    /// Maximum fraction of detected VRAM allowed for solver allocations (`10..=90`).
    #[serde(default = "default_vram_budget_pct")]
    pub vram_budget_pct: u32,
    #[serde(default = "default_theme_name")]
    pub active_theme_name: String,
    #[serde(default)]
    pub ui_colors: UiColorSchema,
    #[serde(default)]
    pub sim_defaults: SimDefaults,
    #[serde(default)]
    pub visual_settings: VisualSettings,
    #[serde(default = "default_kicad_search_paths")]
    pub kicad_3d_search_paths: Vec<String>,
    /// Optional external STEP-to-glTF/OBJ converter command template (`{input}` / `{output}`).
    #[serde(default)]
    pub step_converter_cmd: Option<String>,
    #[serde(default)]
    pub presets: BTreeMap<String, SimPreset>,
}

fn default_schema_version() -> u32 {
    PREFS_SCHEMA_VERSION
}
fn default_vram_budget_pct() -> u32 {
    70
}
fn default_theme_name() -> String {
    "Material Dark Purple".to_string()
}
fn default_kicad_search_paths() -> Vec<String> {
    vec![
        r"C:\Program Files\KiCad\10.0\share\kicad\3dmodels".to_string(),
        r"C:\Program Files\KiCad\9.0\share\kicad\3dmodels".to_string(),
        r"C:\Program Files\KiCad\8.0\share\kicad\3dmodels".to_string(),
    ]
}

impl Default for AppPreferences {
    fn default() -> Self {
        let mut presets = BTreeMap::new();
        presets.insert(
            "Default Electro-Thermal".to_string(),
            SimPreset {
                sim_defaults: SimDefaults::default(),
                visual_settings: VisualSettings::default(),
                ui_colors: UiColorSchema::material_dark_purple(),
            },
        );
        presets.insert(
            "Fast Preview".to_string(),
            SimPreset {
                sim_defaults: SimDefaults {
                    cell_size_mm: 1.0,
                    max_ir_iterations: 1500,
                    thermal_duration_s: 15.0,
                    sample_interval_s: 0.5,
                    ..SimDefaults::default()
                },
                visual_settings: VisualSettings {
                    colormap: ColormapKind::Plasma,
                    ..VisualSettings::default()
                },
                ui_colors: UiColorSchema::obsidian_violet(),
            },
        );
        presets.insert(
            "High-Res Signoff".to_string(),
            SimPreset {
                sim_defaults: SimDefaults {
                    cell_size_mm: 0.25,
                    max_ir_iterations: 8000,
                    ir_convergence_tol: 5e-5,
                    thermal_duration_s: 60.0,
                    sample_interval_s: 0.5,
                    ..SimDefaults::default()
                },
                visual_settings: VisualSettings {
                    colormap: ColormapKind::Inferno,
                    ..VisualSettings::default()
                },
                ui_colors: UiColorSchema::material_dark_purple(),
            },
        );
        Self {
            schema_version: PREFS_SCHEMA_VERSION,
            compute_backend: ComputeBackendPref::default(),
            cpu_threads: 0,
            vram_budget_pct: default_vram_budget_pct(),
            active_theme_name: default_theme_name(),
            ui_colors: UiColorSchema::default(),
            sim_defaults: SimDefaults::default(),
            visual_settings: VisualSettings::default(),
            kicad_3d_search_paths: default_kicad_search_paths(),
            step_converter_cmd: None,
            presets,
        }
    }
}

impl AppPreferences {
    pub fn save_named_preset(&mut self, name: impl Into<String>) {
        self.presets.insert(
            name.into(),
            SimPreset {
                sim_defaults: self.sim_defaults.clone(),
                visual_settings: self.visual_settings.clone(),
                ui_colors: self.ui_colors.clone(),
            },
        );
    }

    pub fn apply_named_preset(&mut self, name: &str) -> bool {
        if let Some(preset) = self.presets.get(name).cloned() {
            self.sim_defaults = preset.sim_defaults;
            self.visual_settings = preset.visual_settings;
            self.ui_colors = preset.ui_colors;
            self.active_theme_name = name.to_string();
            true
        } else {
            false
        }
    }

    pub fn delete_named_preset(&mut self, name: &str) -> bool {
        self.presets.remove(name).is_some()
    }
}

/// Resolves the portable presets path: `<exe_dir>/raptor_presets.json` when writable,
/// otherwise `%APPDATA%/RaptorPcbSim/raptor_presets.json` (or OS config equivalent).
/// Returns `(path, is_portable)`.
pub fn resolve_presets_path(exe_dir: Option<&Path>) -> (PathBuf, bool) {
    let candidate_dir = exe_dir
        .map(PathBuf::from)
        .or_else(|| std::env::current_exe().ok().and_then(|p| p.parent().map(PathBuf::from)));

    if let Some(dir) = candidate_dir
        && dir_is_writable(&dir)
    {
        return (dir.join(PRESETS_FILENAME), true);
    }

    if let Some(proj_dirs) = ProjectDirs::from("dev", "Raptor", "RaptorPcbSim") {
        let cfg = proj_dirs.config_dir().to_path_buf();
        let _ = fs::create_dir_all(&cfg);
        return (cfg.join(PRESETS_FILENAME), false);
    }

    (PathBuf::from(PRESETS_FILENAME), true)
}

fn dir_is_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(".raptor_write_probe");
    match File::create(&probe) {
        Ok(f) => {
            drop(f);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

pub fn load_preferences(path: &Path) -> Result<AppPreferences, PrefsError> {
    let content = fs::read_to_string(path).map_err(|source| PrefsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_str(&content).map_err(|source| PrefsError::Json {
        path: path.to_path_buf(),
        source,
    })
}

/// Crash-safe atomic save: writes pretty JSON to `<path>.tmp`, syncs to disk, then renames.
pub fn save_preferences_atomic(path: &Path, prefs: &AppPreferences) -> Result<(), PrefsError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| PrefsError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let json = serde_json::to_string_pretty(prefs).map_err(|source| PrefsError::Json {
        path: path.to_path_buf(),
        source,
    })?;

    let tmp_path = path.with_extension("json.tmp");
    {
        let mut f = File::create(&tmp_path).map_err(|source| PrefsError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        f.write_all(json.as_bytes()).map_err(|source| PrefsError::Io {
            path: tmp_path.clone(),
            source,
        })?;
        f.sync_all().map_err(|source| PrefsError::Io {
            path: tmp_path.clone(),
            source,
        })?;
    }

    fs::rename(&tmp_path, path).map_err(|source| PrefsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{ColormapKind, HexColor, sample_colormap};
    use crate::probe::{FieldQuantity, Probe, ProbeAggregation, ProbeScope, TimeSeriesBuffer, downsample_lttb, export_csv};

    #[test]
    fn test_hex_color_roundtrip_and_partial_ui_schema_override() {
        let c = HexColor::from_rgb(0xBB, 0x86, 0xFC);
        assert_eq!(c.to_hex_string(), "#BB86FC");
        let parsed: HexColor = serde_json::from_str("\"#bb86fc\"").unwrap();
        assert_eq!(parsed, c);
        let short: HexColor = serde_json::from_str("\"#f0a\"").unwrap();
        assert_eq!(short, HexColor::from_rgb(0xFF, 0x00, 0xAA));
        let alpha: HexColor = serde_json::from_str("\"#11223380\"").unwrap();
        assert_eq!(alpha.to_hex_string(), "#11223380");
        assert!(serde_json::from_str::<HexColor>("\"not-a-color\"").is_err());

        // Hand-edited partial override preserves all other defaults.
        let partial = r##"{ "accent_primary": "#FF66CC" }"##;
        let schema: UiColorSchema = serde_json::from_str(partial).unwrap();
        assert_eq!(schema.accent_primary, HexColor::from_rgb(0xFF, 0x66, 0xCC));
        assert_eq!(schema.bg_primary, UiColorSchema::material_dark_purple().bg_primary);
        assert_eq!(schema.probe_palette.len(), 8);
    }

    #[test]
    fn test_presets_json_atomic_roundtrip_and_schema() {
        let tmp_dir = std::env::temp_dir().join("raptor_pcb_sim_test_prefs");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let (resolved, is_portable) = resolve_presets_path(Some(&tmp_dir));
        assert!(is_portable);
        assert_eq!(resolved, tmp_dir.join(PRESETS_FILENAME));

        let mut prefs = AppPreferences::default();
        prefs.ui_colors.accent_primary = HexColor::from_rgb(0xAA, 0x44, 0xFF);
        prefs.sim_defaults.thermal_ambient_c = 38.5;
        prefs.save_named_preset("Burn-In Test");

        save_preferences_atomic(&resolved, &prefs).unwrap();
        let loaded = load_preferences(&resolved).unwrap();
        assert_eq!(loaded.schema_version, PREFS_SCHEMA_VERSION);
        assert_eq!(loaded.ui_colors.accent_primary, HexColor::from_rgb(0xAA, 0x44, 0xFF));
        assert_eq!(loaded.sim_defaults.thermal_ambient_c, 38.5);
        assert!(loaded.presets.contains_key("Burn-In Test"));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_lttb_downsampling_preserves_endpoints_and_peaks() {
        let n = 50_000usize;
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            let x = i as f64 / 100.0;
            let mut y = (x * 0.2).sin() * 10.0 + 30.0;
            if i == 25_000 {
                y = 145.0; // Sharp thermal spike
            }
            data.push((x, y));
        }

        let reduced = downsample_lttb(&data, 500);
        assert_eq!(reduced.len(), 500);
        assert_eq!(reduced.first(), data.first());
        assert_eq!(reduced.last(), data.last());
        let max_y = reduced.iter().map(|&(_, y)| y).fold(f64::NEG_INFINITY, f64::max);
        assert!(max_y >= 140.0, "expected spike retained, got max_y={max_y}");
    }

    #[test]
    fn test_colormap_bounds_and_probe_csv_export() {
        for &kind in ColormapKind::ALL {
            assert_eq!(sample_colormap(kind, -1.0)[3], 255);
            assert_eq!(sample_colormap(kind, 2.0)[3], 255);
        }

        let mut buf = TimeSeriesBuffer::new();
        buf.push(1, FieldQuantity::TemperatureC, 0.0, 25.0);
        buf.push(1, FieldQuantity::TemperatureC, 1.0, 62.5);
        let probes = vec![Probe {
            id: 1,
            name: "Q1 Hotspot, Top".into(),
            enabled: true,
            position_mm: [10.0, 10.0, 1.6],
            radius_mm: 2.0,
            scope: ProbeScope::LayerDisk { copper_layer_idx: 0 },
            aggregation: ProbeAggregation::PeakMax,
            color: HexColor::from_rgb(0xE6, 0x9F, 0x00),
        }];
        let csv = export_csv(&buf, &probes);
        assert!(csv.contains("\"Q1 Hotspot, Top\""));
        assert!(csv.contains("62.500000"));
    }
}
