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

fn default_mna_source_rise_us() -> f32 {
    500.0
}

fn default_mna_max_steps() -> u32 {
    1200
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
    /// When `false` (default), MNA starts from zero-state inrush so RC/RL/LC startup curves appear immediately.
    #[serde(default)]
    pub mna_start_from_dc_op: bool,
    /// Smooth startup rise time [µs] for voltage sources during transient MNA runs.
    #[serde(default = "default_mna_source_rise_us")]
    pub mna_source_rise_us: f32,
    /// Electrical transient window [ms]; `0.0` = auto-detect from circuit τ.
    #[serde(default)]
    pub mna_transient_window_ms: f32,
    /// Maximum adaptive MNA timesteps per simulation run.
    #[serde(default = "default_mna_max_steps")]
    pub mna_max_steps: u32,
}

impl Default for SimDefaults {
    fn default() -> Self {
        Self {
            cell_size_mm: 0.20,
            max_ir_iterations: 16000,
            ir_convergence_tol: 1e-5,
            sor_omega: 1.92,
            thermal_duration_s: 30.0,
            thermal_ambient_c: 25.0,
            thermal_h_top: 12.0,
            thermal_h_bottom: 8.0,
            enable_electro_thermal_coupling: true,
            coupling_interval_s: 5.0,
            sample_interval_s: 0.5,
            default_probe_radius_mm: 2.5,
            mna_start_from_dc_op: false,
            mna_source_rise_us: default_mna_source_rise_us(),
            mna_transient_window_ms: 0.0,
            mna_max_steps: default_mna_max_steps(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum HeatmapScaleMode {
    #[default]
    AutoPercentile,
    FullRange,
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
    #[serde(default)]
    pub heatmap_scale_mode: HeatmapScaleMode,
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
            heatmap_scale_mode: HeatmapScaleMode::AutoPercentile,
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
    #[serde(default)]
    pub recent_pcbs: Vec<PathBuf>,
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
/// Automatically discovers installed KiCad 3D model library directories across
/// environment variables, `kicad_common.json`, `PATH`, and standard OS install paths.
/// Existing directories are placed first, deduplicated in discovery order.
pub fn discover_kicad_3d_search_paths() -> Vec<String> {
    let mut existing: Vec<String> = Vec::new();
    let mut fallback: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut push_path = |raw: PathBuf| {
        let s = raw.to_string_lossy().to_string();
        if s.is_empty() {
            return;
        }
        let key = s.to_ascii_lowercase().replace('\\', "/");
        if !seen.insert(key) {
            return;
        }
        if raw.is_dir() {
            existing.push(s);
        } else {
            fallback.push(s);
        }
    };

    // 1. Environment variables
    for var in [
        "KICAD10_3DMODEL_DIR",
        "KICAD9_3DMODEL_DIR",
        "KICAD8_3DMODEL_DIR",
        "KICAD7_3DMODEL_DIR",
        "KICAD6_3DMODEL_DIR",
        "KICAD_3DMODEL_DIR",
        "KISYS3DMOD",
    ] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            push_path(PathBuf::from(val.trim()));
        }
    }

    // 2. KiCad user config (`kicad_common.json`)
    let config_roots: Vec<PathBuf> = {
        let mut r = Vec::new();
        if let Ok(appdata) = std::env::var("APPDATA") {
            r.push(PathBuf::from(appdata).join("kicad"));
        }
        if let Ok(home) = std::env::var("HOME") {
            r.push(PathBuf::from(&home).join(".config").join("kicad"));
            r.push(
                PathBuf::from(home)
                    .join("Library")
                    .join("Preferences")
                    .join("kicad"),
            );
        }
        r
    };
    for root in config_roots {
        for ver in ["10.0", "9.0", "8.0", "7.0"] {
            let cfg_file = root.join(ver).join("kicad_common.json");
            if let Ok(text) = fs::read_to_string(&cfg_file)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
                && let Some(vars) = val
                    .get("environment")
                    .and_then(|e| e.get("vars"))
                    .and_then(|v| v.as_object())
            {
                for (k, v) in vars {
                    let ku = k.to_ascii_uppercase();
                    if (ku.contains("3DMODEL") || ku == "KISYS3DMOD")
                        && let Some(s) = v.as_str()
                        && !s.trim().is_empty()
                    {
                        push_path(PathBuf::from(s.trim()));
                    }
                }
            }
        }
    }

    // 3. PATH lookup for kicad-cli / kicad executable -> ../share/kicad/3dmodels
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            for bin in ["kicad-cli.exe", "kicad.exe", "kicad-cli"] {
                if dir.join(bin).is_file()
                    && let Some(parent) = dir.parent()
                {
                    push_path(parent.join("share").join("kicad").join("3dmodels"));
                }
            }
        }
    }

    // 4. Common Windows, macOS, and Linux installation roots
    let mut std_candidates: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Apps\KiCad\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Apps\KiCad\10.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Apps\KiCad\9.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Program Files\KiCad\10.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Program Files\KiCad\9.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Program Files\KiCad\8.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Program Files\KiCad\7.0\share\kicad\3dmodels"),
        PathBuf::from(r"C:\Program Files\KiCad\share\kicad\3dmodels"),
        PathBuf::from(r"D:\Apps\KiCad\share\kicad\3dmodels"),
        PathBuf::from(r"D:\Program Files\KiCad\10.0\share\kicad\3dmodels"),
        PathBuf::from(r"D:\Program Files\KiCad\9.0\share\kicad\3dmodels"),
        PathBuf::from(r"D:\Program Files\KiCad\8.0\share\kicad\3dmodels"),
        PathBuf::from("/usr/share/kicad/3dmodels"),
        PathBuf::from("/usr/local/share/kicad/3dmodels"),
        PathBuf::from("/Applications/KiCad/KiCad.app/Contents/SharedSupport/3dmodels"),
    ];
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let base = PathBuf::from(local).join("Programs").join("KiCad");
        for ver in ["10.0", "9.0", "8.0", "7.0"] {
            std_candidates.push(base.join(ver).join("share").join("kicad").join("3dmodels"));
        }
    }
    for cand in std_candidates {
        push_path(cand);
    }

    if existing.is_empty() {
        fallback.truncate(4);
        fallback
    } else {
        existing
    }
}

fn default_kicad_search_paths() -> Vec<String> {
    discover_kicad_3d_search_paths()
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
                    cell_size_mm: 0.40,
                    max_ir_iterations: 4000,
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
                    cell_size_mm: 0.10,
                    max_ir_iterations: 20000,
                    ir_convergence_tol: 2e-5,
                    sor_omega: 1.93,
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
            recent_pcbs: Vec::new(),
        }
    }
}

impl AppPreferences {
    pub fn record_recent_pcb(&mut self, path: &Path) {
        let mut clean = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let s = clean.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            clean = PathBuf::from(stripped);
        }
        let key = clean.to_string_lossy().to_ascii_lowercase().replace('\\', "/");
        self.recent_pcbs.retain(|p| {
            p.to_string_lossy().to_ascii_lowercase().replace('\\', "/") != key
        });
        self.recent_pcbs.insert(0, clean);
        self.recent_pcbs.truncate(10);
    }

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
