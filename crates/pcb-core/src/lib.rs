//! Core canonical PCB data model, engineering materials, boundary conditions,
//! spatial probes, LTTB downsampling, editable hex color schemas, cooperative
//! cancellation primitives, and portable JSON preferences/presets.

pub mod boundary;
pub mod cancel;
pub mod color;
pub mod materials;
pub mod model;
pub mod prefs;
pub mod probe;
pub mod selection;

pub use boundary::{
    BoundaryConditions, CurrentLoad, LoadWaveform, ThermalEnvironment, VoltageSource,
};
pub use cancel::{CancellationToken, CancelledError, JobProgress};
pub use color::{ColormapKind, HexColor, UiColorSchema, compute_heatmap_scale_range, sample_colormap};
pub use materials::{Material, MaterialId, MaterialLibrary};
pub use model::{
    BoardOutline, CopperZone, EmbeddedAsset, Footprint, LayerKind, LogicalPin, ModelRef,
    ModelSource, Net, NetClassHint, Pad, PadKind, PadShape, PcbProject, PowerLabelCategory,
    Stackup, StackupLayer, TraceArc, TraceSegment, Via, classify_power_label, guess_rail_voltage,
};
pub use prefs::{
    AppPreferences, ComputeBackendPref, HeatmapScaleMode, SimDefaults, SimPreset, VisualSettings,
    discover_kicad_3d_search_paths, load_preferences, resolve_presets_path,
    save_preferences_atomic,
};
pub use probe::{
    CircuitTimeSeries, ElementWaveform, FieldQuantity, PinWaveform, Probe, ProbeAggregation,
    ProbeScope, TimeSeriesBuffer, downsample_lttb, export_csv, export_pin_csv,
};
pub use selection::{ElementId, ElementMetrics};
