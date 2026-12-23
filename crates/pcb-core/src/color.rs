use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// RGBA sRGB color serialized in JSON as `#RRGGBB` (when opaque) or `#RRGGBBAA`.
/// Deserialization accepts `#RGB`, `#RRGGBB`, or `#RRGGBBAA` (leading `#` optional).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HexColor(pub [u8; 4]);

impl HexColor {
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self([r, g, b, 255])
    }

    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    pub const fn to_rgba_u8(self) -> [u8; 4] {
        self.0
    }

    pub fn to_rgba_f32(self) -> [f32; 4] {
        [
            self.0[0] as f32 / 255.0,
            self.0[1] as f32 / 255.0,
            self.0[2] as f32 / 255.0,
            self.0[3] as f32 / 255.0,
        ]
    }

    pub fn to_hex_string(self) -> String {
        let [r, g, b, a] = self.0;
        if a == 255 {
            format!("#{r:02X}{g:02X}{b:02X}")
        } else {
            format!("#{r:02X}{g:02X}{b:02X}{a:02X}")
        }
    }
}

impl fmt::Display for HexColor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex_string())
    }
}

impl FromStr for HexColor {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
        match s.len() {
            3 => {
                let r = parse_hex_nibble(s.as_bytes()[0])?;
                let g = parse_hex_nibble(s.as_bytes()[1])?;
                let b = parse_hex_nibble(s.as_bytes()[2])?;
                Ok(Self([r * 17, g * 17, b * 17, 255]))
            }
            6 => {
                let r = u8::from_str_radix(&s[0..2], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                let g = u8::from_str_radix(&s[2..4], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                let b = u8::from_str_radix(&s[4..6], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                Ok(Self([r, g, b, 255]))
            }
            8 => {
                let r = u8::from_str_radix(&s[0..2], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                let g = u8::from_str_radix(&s[2..4], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                let b = u8::from_str_radix(&s[4..6], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                let a = u8::from_str_radix(&s[6..8], 16)
                    .map_err(|e| format!("invalid hex color '{raw}': {e}"))?;
                Ok(Self([r, g, b, a]))
            }
            _ => Err(format!(
                "invalid hex color '{raw}': expected #RGB, #RRGGBB, or #RRGGBBAA"
            )),
        }
    }
}

fn parse_hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex digit '{}'", b as char)),
    }
}

impl Serialize for HexColor {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex_string())
    }
}

impl<'de> Deserialize<'de> for HexColor {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        HexColor::from_str(&s).map_err(serde::de::Error::custom)
    }
}

/// Complete, editable UI and visualization color schema stored directly inside
/// `raptor_presets.json` as readable hex strings.
///
/// Every field uses a dedicated default so partial hand-edited JSON overrides
/// keep the remaining Material Dark Purple tokens intact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiColorSchema {
    #[serde(default = "def_bg_primary")]
    pub bg_primary: HexColor,
    #[serde(default = "def_bg_panel")]
    pub bg_panel: HexColor,
    #[serde(default = "def_bg_card")]
    pub bg_card: HexColor,
    #[serde(default = "def_bg_hover")]
    pub bg_hover: HexColor,
    #[serde(default = "def_border_subtle")]
    pub border_subtle: HexColor,

    #[serde(default = "def_accent_primary")]
    pub accent_primary: HexColor,
    #[serde(default = "def_accent_active")]
    pub accent_active: HexColor,
    #[serde(default = "def_accent_secondary")]
    pub accent_secondary: HexColor,
    #[serde(default = "def_selection_bg")]
    pub selection_bg: HexColor,

    #[serde(default = "def_text_primary")]
    pub text_primary: HexColor,
    #[serde(default = "def_text_secondary")]
    pub text_secondary: HexColor,
    #[serde(default = "def_text_muted")]
    pub text_muted: HexColor,

    #[serde(default = "def_status_success")]
    pub status_success: HexColor,
    #[serde(default = "def_status_warning")]
    pub status_warning: HexColor,
    #[serde(default = "def_status_error")]
    pub status_error: HexColor,

    #[serde(default = "def_viewport_bg_top")]
    pub viewport_bg_top: HexColor,
    #[serde(default = "def_viewport_bg_bottom")]
    pub viewport_bg_bottom: HexColor,

    #[serde(default = "def_layer_colors")]
    pub layer_colors: BTreeMap<String, HexColor>,
    #[serde(default = "def_probe_palette")]
    pub probe_palette: Vec<HexColor>,
}

fn def_bg_primary() -> HexColor {
    HexColor::from_rgb(0x12, 0x12, 0x16)
}
fn def_bg_panel() -> HexColor {
    HexColor::from_rgb(0x1B, 0x1A, 0x22)
}
fn def_bg_card() -> HexColor {
    HexColor::from_rgb(0x24, 0x22, 0x2E)
}
fn def_bg_hover() -> HexColor {
    HexColor::from_rgb(0x2E, 0x2B, 0x3B)
}
fn def_border_subtle() -> HexColor {
    HexColor::from_rgb(0x35, 0x31, 0x44)
}
fn def_accent_primary() -> HexColor {
    HexColor::from_rgb(0xBB, 0x86, 0xFC)
}
fn def_accent_active() -> HexColor {
    HexColor::from_rgb(0x9C, 0x6A, 0xDE)
}
fn def_accent_secondary() -> HexColor {
    HexColor::from_rgb(0xD0, 0xBC, 0xFF)
}
fn def_selection_bg() -> HexColor {
    HexColor::from_rgb(0x4A, 0x35, 0x6B)
}
fn def_text_primary() -> HexColor {
    HexColor::from_rgb(0xED, 0xEA, 0xF6)
}
fn def_text_secondary() -> HexColor {
    HexColor::from_rgb(0xA6, 0x9E, 0xB8)
}
fn def_text_muted() -> HexColor {
    HexColor::from_rgb(0x75, 0x6E, 0x87)
}
fn def_status_success() -> HexColor {
    HexColor::from_rgb(0x81, 0xC7, 0x84)
}
fn def_status_warning() -> HexColor {
    HexColor::from_rgb(0xFF, 0xB7, 0x4D)
}
fn def_status_error() -> HexColor {
    HexColor::from_rgb(0xF2, 0x8B, 0x82)
}
fn def_viewport_bg_top() -> HexColor {
    HexColor::from_rgb(0x14, 0x13, 0x1A)
}
fn def_viewport_bg_bottom() -> HexColor {
    HexColor::from_rgb(0x0D, 0x0C, 0x12)
}

fn def_layer_colors() -> BTreeMap<String, HexColor> {
    let mut m = BTreeMap::new();
    m.insert("F.Cu".to_string(), HexColor::from_rgb(0xE0, 0x5A, 0x5A));
    m.insert("In1.Cu".to_string(), HexColor::from_rgb(0xE6, 0xA2, 0x3C));
    m.insert("In2.Cu".to_string(), HexColor::from_rgb(0x2E, 0xC4, 0xB6));
    m.insert("B.Cu".to_string(), HexColor::from_rgb(0x4D, 0x96, 0xFF));
    m.insert("Pads".to_string(), HexColor::from_rgb(0xE2, 0xB7, 0x53));
    m.insert(
        "Silkscreen".to_string(),
        HexColor::from_rgb(0xE5, 0xE5, 0xEC),
    );
    m.insert(
        "Soldermask".to_string(),
        HexColor::from_rgb(0x1E, 0x3D, 0x2F),
    );
    m.insert(
        "Substrate".to_string(),
        HexColor::from_rgb(0x2A, 0x3B, 0x2C),
    );
    m
}

/// Okabe-Ito colorblind-safe qualitative palette synchronized between 3D probe rings and graphs.
fn def_probe_palette() -> Vec<HexColor> {
    vec![
        HexColor::from_rgb(0x56, 0xB4, 0xE9), // Sky blue
        HexColor::from_rgb(0xE6, 0x9F, 0x00), // Orange
        HexColor::from_rgb(0x00, 0x9E, 0x73), // Bluish green
        HexColor::from_rgb(0xF0, 0xE4, 0x42), // Yellow
        HexColor::from_rgb(0xCC, 0x79, 0xA7), // Reddish purple
        HexColor::from_rgb(0xD5, 0x5E, 0x00), // Vermillion
        HexColor::from_rgb(0x00, 0x72, 0xB2), // Blue
        HexColor::from_rgb(0xBB, 0x86, 0xFC), // Material purple
    ]
}

impl Default for UiColorSchema {
    fn default() -> Self {
        Self::material_dark_purple()
    }
}

impl UiColorSchema {
    pub fn material_dark_purple() -> Self {
        Self {
            bg_primary: def_bg_primary(),
            bg_panel: def_bg_panel(),
            bg_card: def_bg_card(),
            bg_hover: def_bg_hover(),
            border_subtle: def_border_subtle(),
            accent_primary: def_accent_primary(),
            accent_active: def_accent_active(),
            accent_secondary: def_accent_secondary(),
            selection_bg: def_selection_bg(),
            text_primary: def_text_primary(),
            text_secondary: def_text_secondary(),
            text_muted: def_text_muted(),
            status_success: def_status_success(),
            status_warning: def_status_warning(),
            status_error: def_status_error(),
            viewport_bg_top: def_viewport_bg_top(),
            viewport_bg_bottom: def_viewport_bg_bottom(),
            layer_colors: def_layer_colors(),
            probe_palette: def_probe_palette(),
        }
    }

    pub fn obsidian_violet() -> Self {
        Self {
            bg_primary: HexColor::from_rgb(0x0B, 0x0A, 0x10),
            bg_panel: HexColor::from_rgb(0x13, 0x11, 0x1A),
            bg_card: HexColor::from_rgb(0x1C, 0x18, 0x26),
            bg_hover: HexColor::from_rgb(0x28, 0x21, 0x38),
            border_subtle: HexColor::from_rgb(0x36, 0x2A, 0x4E),
            accent_primary: HexColor::from_rgb(0xA8, 0x55, 0xF7),
            accent_active: HexColor::from_rgb(0x7E, 0x22, 0xCE),
            accent_secondary: HexColor::from_rgb(0xD8, 0xB4, 0xFE),
            selection_bg: HexColor::from_rgb(0x3B, 0x1F, 0x5E),
            viewport_bg_top: HexColor::from_rgb(0x10, 0x0D, 0x18),
            viewport_bg_bottom: HexColor::from_rgb(0x06, 0x05, 0x09),
            ..Self::material_dark_purple()
        }
    }

    pub fn midnight_teal() -> Self {
        Self {
            bg_primary: HexColor::from_rgb(0x0E, 0x14, 0x18),
            bg_panel: HexColor::from_rgb(0x15, 0x1E, 0x24),
            bg_card: HexColor::from_rgb(0x1C, 0x27, 0x30),
            bg_hover: HexColor::from_rgb(0x24, 0x34, 0x40),
            border_subtle: HexColor::from_rgb(0x2E, 0x43, 0x52),
            accent_primary: HexColor::from_rgb(0x2D, 0xD4, 0xBF),
            accent_active: HexColor::from_rgb(0x0D, 0x94, 0x88),
            accent_secondary: HexColor::from_rgb(0x99, 0xF6, 0xE4),
            selection_bg: HexColor::from_rgb(0x13, 0x4E, 0x4A),
            viewport_bg_top: HexColor::from_rgb(0x11, 0x19, 0x20),
            viewport_bg_bottom: HexColor::from_rgb(0x09, 0x0D, 0x12),
            ..Self::material_dark_purple()
        }
    }

    pub fn high_contrast_dark() -> Self {
        Self {
            bg_primary: HexColor::from_rgb(0x00, 0x00, 0x00),
            bg_panel: HexColor::from_rgb(0x0E, 0x0E, 0x12),
            bg_card: HexColor::from_rgb(0x18, 0x18, 0x20),
            bg_hover: HexColor::from_rgb(0x28, 0x28, 0x36),
            border_subtle: HexColor::from_rgb(0x6E, 0x67, 0x8A),
            accent_primary: HexColor::from_rgb(0xD0, 0x9C, 0xFF),
            accent_active: HexColor::from_rgb(0xB4, 0x7A, 0xFF),
            accent_secondary: HexColor::from_rgb(0xFF, 0xFF, 0xFF),
            selection_bg: HexColor::from_rgb(0x55, 0x2E, 0x82),
            text_primary: HexColor::from_rgb(0xFF, 0xFF, 0xFF),
            text_secondary: HexColor::from_rgb(0xDF, 0xDA, 0xEE),
            text_muted: HexColor::from_rgb(0xAD, 0xA6, 0xC4),
            viewport_bg_top: HexColor::from_rgb(0x0B, 0x0B, 0x0F),
            viewport_bg_bottom: HexColor::from_rgb(0x00, 0x00, 0x00),
            ..Self::material_dark_purple()
        }
    }

    pub fn builtin_by_name(name: &str) -> Option<Self> {
        match name {
            "Material Dark Purple" => Some(Self::material_dark_purple()),
            "Obsidian Violet" => Some(Self::obsidian_violet()),
            "Midnight Teal" => Some(Self::midnight_teal()),
            "High Contrast Dark" => Some(Self::high_contrast_dark()),
            _ => None,
        }
    }

    pub fn builtin_names() -> &'static [&'static str] {
        &[
            "Material Dark Purple",
            "Obsidian Violet",
            "Midnight Teal",
            "High Contrast Dark",
        ]
    }

    pub fn layer_color(&self, layer_name: &str) -> HexColor {
        if let Some(c) = self.layer_colors.get(layer_name) {
            return *c;
        }
        if layer_name.contains("Cu") {
            let hash = layer_name
                .bytes()
                .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
            let palette = &self.probe_palette;
            if !palette.is_empty() {
                return palette[(hash as usize) % palette.len()];
            }
        }
        HexColor::from_rgb(0xB0, 0xA8, 0xC8)
    }

    pub fn probe_color(&self, index: usize) -> HexColor {
        if self.probe_palette.is_empty() {
            def_probe_palette()[index % 8]
        } else {
            self.probe_palette[index % self.probe_palette.len()]
        }
    }
}

/// Perceptually uniform scientific colormaps for simulation heatmap overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColormapKind {
    #[default]
    Inferno,
    Plasma,
    Viridis,
    CoolWarm,
}

impl ColormapKind {
    pub const ALL: &'static [ColormapKind] = &[
        ColormapKind::Inferno,
        ColormapKind::Plasma,
        ColormapKind::Viridis,
        ColormapKind::CoolWarm,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColormapKind::Inferno => "Inferno",
            ColormapKind::Plasma => "Plasma",
            ColormapKind::Viridis => "Viridis",
            ColormapKind::CoolWarm => "Cool-Warm",
        }
    }
}

/// Samples a scientific colormap at normalized `t` in `[0.0, 1.0]`.
pub fn sample_colormap(kind: ColormapKind, t: f32) -> [u8; 4] {
    let stops: &[(f32, [f32; 3])] = match kind {
        ColormapKind::Inferno => &[
            (0.00, [0.001, 0.000, 0.014]),
            (0.25, [0.258, 0.039, 0.406]),
            (0.50, [0.578, 0.148, 0.404]),
            (0.75, [0.865, 0.317, 0.226]),
            (1.00, [0.988, 0.998, 0.645]),
        ],
        ColormapKind::Plasma => &[
            (0.00, [0.050, 0.030, 0.528]),
            (0.25, [0.494, 0.012, 0.658]),
            (0.50, [0.798, 0.280, 0.470]),
            (0.75, [0.973, 0.580, 0.254]),
            (1.00, [0.940, 0.975, 0.131]),
        ],
        ColormapKind::Viridis => &[
            (0.00, [0.267, 0.005, 0.329]),
            (0.25, [0.230, 0.322, 0.546]),
            (0.50, [0.128, 0.567, 0.551]),
            (0.75, [0.369, 0.789, 0.383]),
            (1.00, [0.993, 0.906, 0.144]),
        ],
        ColormapKind::CoolWarm => &[
            (0.00, [0.230, 0.299, 0.754]),
            (0.25, [0.486, 0.612, 0.914]),
            (0.50, [0.865, 0.865, 0.865]),
            (0.75, [0.941, 0.557, 0.420]),
            (1.00, [0.706, 0.016, 0.150]),
        ],
    };

    let t = t.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            let r = (c0[0] + (c1[0] - c0[0]) * f).clamp(0.0, 1.0);
            let g = (c0[1] + (c1[1] - c0[1]) * f).clamp(0.0, 1.0);
            let b = (c0[2] + (c1[2] - c0[2]) * f).clamp(0.0, 1.0);
            return [
                (r * 255.0).round() as u8,
                (g * 255.0).round() as u8,
                (b * 255.0).round() as u8,
                255,
            ];
        }
    }
    let last = stops.last().unwrap().1;
    [
        (last[0] * 255.0) as u8,
        (last[1] * 255.0) as u8,
        (last[2] * 255.0) as u8,
        255,
    ]
}

/// Computes `(scale_min, scale_max, true_peak)` for heatmap colormapping.
/// In `AutoPercentile` mode, clips rare single-pixel spikes at P99.5 (falling back to P99.9 or
/// `true_peak` if the field is nearly flat with a sharp hotspot) so 99% of the board stays legible.
pub fn compute_heatmap_scale_range(
    slice: &[f32],
    mask_slice: &[u8],
    copper_only: bool,
    mode: crate::prefs::HeatmapScaleMode,
) -> (f32, f32, f32) {
    let mut mn = f32::INFINITY;
    let mut true_peak = f32::NEG_INFINITY;
    let mut active_count = 0usize;

    for (i, &v) in slice.iter().enumerate() {
        if copper_only && mask_slice.get(i).copied().unwrap_or(0) == 0 {
            continue;
        }
        if v.is_finite() {
            mn = mn.min(v);
            true_peak = true_peak.max(v);
            active_count += 1;
        }
    }

    if !mn.is_finite() || true_peak <= mn || active_count == 0 {
        return (0.0, 1.0, 1.0);
    }

    if mode == crate::prefs::HeatmapScaleMode::FullRange || active_count < 32 {
        return (mn, true_peak, true_peak);
    }

    const MAX_SAMPLES: usize = 65_536;
    let stride = (active_count / MAX_SAMPLES).max(1);
    let mut buf = Vec::with_capacity(active_count.min(MAX_SAMPLES) + 1);
    let mut seen = 0usize;
    for (i, &v) in slice.iter().enumerate() {
        if copper_only && mask_slice.get(i).copied().unwrap_or(0) == 0 {
            continue;
        }
        if v.is_finite() {
            if seen.is_multiple_of(stride) {
                buf.push(v);
            }
            seen += 1;
        }
    }
    if buf.len() < 32 {
        return (mn, true_peak, true_peak);
    }

    let len = buf.len();
    let idx995 = ((len - 1) as f64 * 0.995).round() as usize;
    let p995 = *buf
        .select_nth_unstable_by(idx995, |a, b| a.total_cmp(b))
        .1;

    let span = true_peak - mn;
    let mut scale_max = if p995 - mn >= 0.02 * span {
        p995
    } else {
        let idx999 = ((len - 1) as f64 * 0.999).round() as usize;
        let p999 = *buf
            .select_nth_unstable_by(idx999, |a, b| a.total_cmp(b))
            .1;
        if p999 - mn >= 0.01 * span {
            p999
        } else {
            true_peak
        }
    };
    scale_max = scale_max.max(mn + 1e-4).min(true_peak);
    (mn, scale_max, true_peak)
}
