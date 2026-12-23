# Raptor PCB Simulator (`raptor-pcb-sim`)

GPU-accelerated **KiCad 10** 3D PCB multiphysics simulator written in Rust.

## Overview (Phase 1 MVP)

- **KiCad 10 Native Input:** Parses `.kicad_pcb` and `.kicad_sch` (with KiCad 7–9 compatibility), including stackup definitions, copper zones (multi-layer grouped `filled_polygon`s), vias, traces, arcs, footprints, legacy KiCad 5 `(at (xyz ...))` model offsets, schematic TDP/value merging, and KiCad 10 ZSTD+Base64 `embedded_files` (`kicad-embed://`).
- **Authentic KiCad 3D Models & Zero-Clipping 4× MSAA Viewport:** Custom offscreen **4× MSAA** `wgpu` 3D PBR renderer inside `eframe`/`egui` with two-sided normal shading, 3-point studio lighting, watertight outward-normal stadium traces/arcs (micro Z-staggered), rotated/rounded/oval pads, real NPTH mounting-hole cutouts, per-zone copper pour/plane meshes, full recursive-descent VRML 2.0 (`.wrl`) parser (`DEF`/`USE` materials, `Transform` hierarchy, `earcutr`, `creaseAngle` smooth normals), automatic KiCad library path discovery, BVH element picking, and Y-aligned dilated heatmap overlays.
- **Portable GPU Compute + CPU Fallback:** Runs `wgpu` WGSL compute shaders with time-sliced submissions and a VRAM budget guard, automatically falling back to multithreaded `rayon` CPU solvers. Includes a feature-gated `cuda` slot for a future native CUDA backend.
- **High-Resolution Phase 1 Physics Solvers (`0.20 mm` default, down to `0.05 mm`):**
  - **Built-in Transient MNA RLC Circuit Solver (`f64`):** Pure-Rust adaptive Backward-Euler / 2nd-order Trapezoidal Modified Nodal Analysis solver with a sparse direct LU solver (`sparse_lu.rs`) and distributed physical PCB copper topology extraction (`copper_graph.rs`: traces, arcs, vias, copper zone spreading resistance, GND return paths, T-junction splitting, and degree-2 series-chain reduction via Norton RL companion models). Extracts `R`, `C` (+ESR), `L` (+DCR), fuses, 4-terminal Kelvin shunts (`1 ↔ 4` power path + sense taps), ferrite beads, Shockley diodes/TVS/Zeners (exact series-$R_s$ Newton-bisection junction solver `solve_diode_with_rs` with KCL-consistent pin currents and `> 10 A` steady-state over-current warnings), multi-pin RGB LEDs (`MultiDiode`), and gate-controlled MOSFETs (with body diodes and exact $g_m$ / compliant-sink Newton-Raphson Jacobians + fallback damping) — producing realistic soft-start RC/RL/LC curves and exact KCL `V(t)/I(t)/P(t)` waveforms on **both** deduplicated component pins and PCB traces/arcs/vias.
  - 2.5D Multi-Layer DC IR Drop, Voltage Drop, Current Density & Hotpath Solver (adaptive Red-Black SOR with BFS floating-island anchor guard, pad-area boundary injection, return-pin GND loop modeling, and exact discrete KCL cross-section trace currents)
  - Unconditionally stable **Implicit Backward Euler** Coupled 2.5D/3D Layered Transient Thermal Solver (race-free Red-Black SOR on both GPU WGSL and CPU Rayon) coupled with MNA RMS losses and optional 2-way electro-thermal resistance feedback
- **Connector Sources, Auto-Detected Rails/Pours & Spatial Probes:** Automatically detects GND/voltage rails (`GND`, `AGND`, `PGND`, `VSS`, `+3V3`, `-12V`, `1V8`, `VBUS`, etc.) and lists them with their toggleable copper pours/planes in the left Explorer. Attach voltage sources or current sinks/sources (with waveforms and GND return pins) directly to connector pins. Includes layer-locked 2D disk or 3D sphere probes rendered as crisp annular rings with beacon pins, `egui_plot` time-series charts, LTTB downsampling, and CSV export.
- **Editable JSON Color Schema & Presets:** Material Design 3 Dark theme with purple accents by default, stored as human-readable hex strings inside portable `raptor_presets.json` next to the app directory (with `%APPDATA%` fallback).

## Completed Features (Phase 1 MVP Progress)

### `pcb-core` — Canonical IR, Rail Detection, Probes, Color Schema & Presets
- Right-handed Z-up canonical `PcbProject` IR (stackup, copper layers, traces, arcs, vias, zones with `area_mm2`/`center_mm`, footprints with `is_connector()`, pads, embedded assets, materials, boundary conditions).
- Token-based `Net::classify_name` & `guess_rail_voltage` covering ground variants (`GND`, `AGND`, `DGND`, `PGND`, `VSS`, `0V`, `RTN`, `BAT-`, etc.) and voltage literals (`+3V3`, `-12V`, `1V25`, `0V85`, `VBUS`, `VCC`, `VDD`, etc.).
- Routing-aware `BoundaryConditions::auto_infer_defaults` (`pad_is_routed`) with passive-series power-rail grouping (bridges fuses `F*`, low-Ω shunts/Kelvin shunts `R*`, power-to-power inductors, and passively-biased series pass MOSFETs such as reverse-polarity PMOS protection stages while keeping active MCU switches independent; assigns one primary voltage source and one terminal downstream `CurrentLoad` per cluster), realistic default source impedance (`50 mΩ` power / `100 mΩ` logic), `500 µs` soft-start ramp default, context-aware rail voltage inheritance (`+VIN_*`, multi-cell `CELL1..CELLn` + `+BATT`/`+BUCK_*`), power-stage pad selection (`J*`/`Q*`/`L*`/`F*`/shunts over small signal passives), copper-capacity load scaling, `enabled`, `is_source` (sink/source), `footprint_id`, and `return_pad_id` GND return-loop modeling.
- `discover_kicad_3d_search_paths()` auto-detecting installed KiCad 3D libraries across env vars, `kicad_common.json`, `PATH`, and standard OS install paths (e.g. `C:\Apps\KiCad\share\kicad\3dmodels`).
- Spatial `Probe` (`LayerDisk` / `Sphere3D`) with `TimeSeriesBuffer`, LTTB downsampling, and RFC-4180 CSV export.
- Fully editable `UiColorSchema` (hex strings with partial JSON override support) and portable `raptor_presets.json` with atomic writes and `%APPDATA%` fallback.

### `kicad-io` — KiCad 10 Parser & Demo Board (`feat/kicad-io`)
- Cooperative-cancellable S-expression parser supporting KiCad 7–10 `.kicad_pcb` and `.kicad_sch` files — including KiCad 10 (`version 2026+`) string-only `(net "/Name")` inline interning (with KiCad 7–9 integer net compatibility), physical top-to-bottom copper layer ordering (`F.Cu`, `In1.Cu..In30.Cu`, `B.Cu`) independent of KiCad 10 non-monotonic layer IDs, legacy KiCad 5 `(at (xyz ...))` model offsets, and multi-layer zone `filled_polygon` grouping.
- KiCad 10 `(embedded_files ...)` Base64 + ZSTD decompression with SHA-256 verification and `kicad-embed://` URI mapping.
- **Automatic Schematic & Hierarchical Sub-Sheet Discovery (`discover_and_load_schematics_for_pcb`):** Automatically locates `<pcb_stem>.kicad_sch`, sibling `.kicad_pro` stems, or unreferenced root schematics in the same directory and recursively parses referenced hierarchical `(sheet ... (property "Sheetfile" ...))` sub-sheets with cycle protection — including `(lib_symbols ...)` descriptions and pin names (`Sim.SymbolDesc`, `Sim.PinMap` for bidirectional `Device:D_TVS` detection, BOM mismatch warnings, `BZT52C`/`BZT52B`/`SMAZ`/`SMBZ`/`1N47`/`MMBZ` Zener parsing, and multi-pin RGB LEDs) — merging `lib_id`, values, DNP flags, TDP, and electrical parasitics (`ESR`, `DCR`, `Rds_on`, `Vf`, `Vbr`, `Sim.*`) onto PCB footprints.
- Includes `samples/buck_regulator_demo.kicad_pcb` + `.kicad_sch`: a 4-layer 60×40 mm 24V→5V/4A buck converter using official KiCad 10 footprints and 3D model references, thermal vias, and a deliberate 0.35 mm bottleneck trace for IR drop, current crowding, and thermal validation.

### `pcb-mesh3d` — Authentic KiCad 3D Assembly & Zero-Clipping Geometry (`feat/pcb-mesh3d`)
- Extrudes FR-4 dielectric substrate (`earcutr` with real NPTH mounting-hole cutouts & bore walls), per-zone toggleable copper pours/planes, watertight outward-normal stadium traces and `TraceArc`s (strict Z-tiering + micro stagger to prevent z-fighting), rotated/rounded/oval pads, and 24-segment annular plated vias with dark drill bore caps.
- 3-tier parallel (`rayon`) component assembly with GPU instancing deduplication: (1) embedded `kicad-embed://`, explicit `model_refs`, or auto-resolved official KiCad `.3dshapes` / `.pretty/*.kicad_mod` (full recursive-descent VRML 2.0 `.wrl` parser with `DEF`/`USE` materials, order-independent `Shape`, `Transform` hierarchy, `earcutr` polygons, `creaseAngle` smooth normals, plus `.glb`/`.gltf`/`.obj`/`.stl`); (2) parametric IPC-7351 procedural packages; (3) courtyard proxy fallback. Syncs resolved `ModelSource` (`[KiCad 3D]` / `[Embedded]` / `[IPC-3D]`) back to Explorer badges.
- AABB BVH ray picker (`BvhPicker`) with exact even-odd polygon testing for copper zones (`ZonePickShape`/`point_in_polygon`, handling KiCad fractured keyhole cutouts and preferring smaller pours over enclosing planes), tight `0.35 mm` same-face priority tie window, and semantic ordering for component/via/pad/trace/arc/zone selection.

### `sim-engine` — Compute Backend & High-Res Multiphysics Grid (`feat/sim-engine`)
- Portable `ComputeContext` wrapping a headless `wgpu` WGSL compute device (DX12/Vulkan/Metal) with automatic multithreaded `rayon` CPU fallback and a feature-gated `cuda` stub (`--features cuda`) for Phase 3.
- `VramBudget` upfront memory guard (default 70% cap, up to `8M` cells, `0.20 mm` default / down to `0.05 mm`) with automatic grid coarsening warnings so consumer GPUs never OOM.
- **Hardware GPU Rasterization & Parallel CPU Fallback (`gpu_raster.rs` + `rasterize.wgsl` + `grid.rs`):** Offloads 2.5D multi-layer PCB grid rasterization (`SimGrid::build_with_context`) to a headless `wgpu::RenderPipeline` targeting a single reusable `Rgba32Uint` texture (`earcutr` zone triangulation + instanced analytic SDF quads for segments, arcs, rotated/oval pads, and vias) with one-shot staging readback and Rayon parallel unpack, automatically falling back to an `O(ny × verts + filled_pixels)` scanline CPU rasterizer. Preserves copper layer Z positions, sub-grid trace width scaling, full pad-area boundary injection with return-pin GND loops, hollow plated via barrel conductance (zero-alloc counting-sort CSR), and component TDP mapping.
- Strict radius-filtered `evaluate_probes` supporting `LayerDisk` (no cross-layer bleed) and `Sphere3D`, bilinear sub-cell interpolation, and `PeakMax`/`Mean`/`Min`/`RMS`/`IntegralFlux` reductions.
- **Transient MNA RLC Circuit Solver (`copper_graph.rs` + `sparse_lu.rs` + `mna_extract.rs` + `mna.rs`):** Pure-Rust double-precision (`f64`) adaptive Backward-Euler / 2nd-order Trapezoidal Modified Nodal Analysis solver using Markowitz-lite threshold-pivoting sparse LU, distributed PCB copper RL branches (spatial snapping, T-junction splitting, Grover flat-conductor inductance, via barrel R/L, zone spreading hubs, GND return paths, and exact series-chain reduction via Norton companion models), SPICE `pnjlim` Newton-Raphson convergence, SI/RKM value parsing, 4-terminal Kelvin shunts (`1 ↔ 4`), series `ESR`/`DCR` companion models, Shockley diodes/TVS/Zeners, and gate-controlled MOSFETs with body diodes. Records exact KCL `V(t)/I(t)/P(t)` waveforms on both deduplicated component pins and PCB traces/arcs/vias (with Rayon-parallel LTTB downsampling), drives passively-fed nets in `solve_coupled_thermal_with_mna`, and preserves `peak_current_a` for transient callouts. Also available standalone as **`Transient RLC Circuit (MNA Fast)`**.
- **2.5D Multi-Layer DC IR Drop, Current Density & Hotpath Solver (`ir_drop.wgsl` + `ir_drop.rs`):** Race-free 2-pass Red-Black residual SOR solved in per-net perturbation space ($u_i = V_i - V_{\text{ref}}(\text{net}_i)$) on `wgpu` WGSL (eliminating `f32` zero-load rounding drift so unloaded copper stays bit-exact `0.0 mV`, adaptive `omega <= 1.92`, time-sliced `<= 128` sweeps/submit, BFS floating-island Dirichlet anchor guard, strict `net_id != 0` conduction isolation, and conflicting same-net voltage source diagnostics) with identical Rayon CPU parity (`max_rel_diff < 1e-3` on RTX 4050), analytical straight-trace resistance accuracy `< 1.5%`, exact Joule power computation, and ranked bottleneck hotpaths linked to owning `ElementId`s.
- **Implicit Coupled Transient Thermal Solver (`thermal.wgsl` + `thermal.rs`):** Unconditionally stable **Implicit Backward Euler** heat solver solved via race-free Red-Black SOR on both GPU WGSL and CPU Rayon — supporting fine grids and stiff thermal vias with anisotropic Cu/FR-4 conduction, convection + linearized Stefan-Boltzmann radiation, optional 2-way electro-thermal `σ(T)` feedback, multi-cell MNA pad current/power spreading (`find_pad_cells`, skipping noisy `< 5 mA` signal-net anchors), `ElementId::Footprint` peak-temperature/power roll-up, analytical steady-state cooling accuracy `< 1%`, RTX 4050 GPU/CPU parity `< 1e-3`, streaming `SimFrameSnapshot` telemetry, and immediate cooperative cancellation.

### `raptor-app` — Theme Engine & 4× MSAA 3D PBR Viewport (`feat/raptor-app`)
- Live Material Design 3 Dark theme engine (`apply_theme`) driven by editable hex tokens in `UiColorSchema` — updates surfaces, purple accents, borders, text, layer colors, and probe palettes immediately without restarting.
- Custom offscreen **4× MSAA** Z-buffered `wgpu` 3D PBR viewport embedded inside `egui` (`egui_wgpu::CallbackTrait`) with two-sided normal shading, 3-point studio lighting, instanced authentic KiCad 3D component meshes, automatic Board Ghost Mode, Y-aligned dilated `Rgba8Unorm` colormapped heatmap overlays, exact-geometry pour/component/substrate selection highlighting (with translucent-pass AABB highlights limited to small elements like pads/traces/vias), visibility-aware picking, `Esc` deselection, thin annular 3D probe rings with beacon pins, and 3D voltage/current terminal markers.
- Right-handed Z-up `OrbitCamera` with `Top`/`Bottom`/`Iso`/`Front`/focus presets and NDC-exact ray casting for BVH picking.

### `raptor-app` — Desktop Workspace, Graphs & Editable JSON Presets (`feat/raptor-app`)
- **Cancellable Multithreaded `JobManager`, Tier-1 Caching, Open Recents & Clean Progress Meter:**
  - **Tier-1 In-Memory Caching:** Version-tagged GPU heatmap texture cache in `ViewportGpuState` (zero per-frame PCIe re-uploads while idle/orbiting), Rayon-parallelized overlay RGBA cache keyed by `(snapshot, field, layer, colormap)`, pre-parse footprint deduplication + mtime/size-keyed process-wide 3D VRML/mesh cache in `pcb-mesh3d`, cached compiled WGSL shader modules on `WgpuComputeContext`, geometry-fingerprinted `SimGrid` reuse via `remap_boundaries` when only sources/loads/TDP change, and exact-input simulation result caching.
  - **Open PCB Recents Menu:** Split `Open PCB` + `▾` dropdown persisting the 10 most recently opened `.kicad_pcb` files in `raptor_presets.json` (`recent_pcbs`).
  - **Non-Overlapping Progress Bar:** Fixed-width `185 px` high-contrast progress bar (`{pct:.0}% • {eta}`) with `Cancel` button and gracefully truncated status text so long messages never clip or collide with FPS/coordinates.
- **Explorer Left Panel:**
  - **Layers:** Searchable layer list with color swatches, visibility toggles, `3D Components`, `3D Probes`, and `3D Source Markers`.
  - **Power Rails & Pours (default open):** Automatically lists detected GND, power/voltage, and poured nets with rail-level & per-zone visibility checkboxes, plane/pour classification with mm² area, click-to-focus, and quick `+V`/`+I` buttons.
  - **Connectors & Sources (default open):** Lists detected connectors (`J*`, `P*`, `CN*`, terminal blocks, headers, etc.) with per-pin `+V`/`+I` attachment and inline editable controls (enable, voltage/series R, current A, Sink/Source toggle, waveform `Constant`/`Step`/`Pulse`, return pin selector, delete).
  - **Probes, Hotpaths, Components (`[KiCad 3D]`/`[Embedded]`/`[IPC-3D]` badges), and Nets.**
- **Right Side Menu:**
  - **Time Graphs Tab:** Mode toggle between **Probes** (color-coded `egui_plot` curves synchronized with 3D probes, field selector `Temperature °C` / `Voltage V` / `Voltage Drop mV` / `Current A` / `Current Density A/mm²` / `Power Density mW/mm³`, `RLC Zoom`, LTTB downsampling, Export CSV) and **Selected Element** (expanded full-height linked pin/element waveform view).
  - **Inspector Tab:** Full CAD properties, O(1) extracted MNA electrical model badge (`Resistor`, `4-Term Kelvin Shunt`, `Capacitor ESR`, `Inductor DCR`, `Diode`, `MOSFET`), inline editable `Value`, **deduplicated Pin & Trace Graphs** (one `egui_plot` graph per unique logical pin with duplicate physical pads merged, linked X-axis zoom & hover cursor across pins, `I [A]` / `V [V]` / `P [W]` / `V & I` selector + fixed `RLC Zoom` toggle for pins, traces, arcs, vias, and components, `Expand`, and `Export CSV`), pins & attach source/load table, zone area & visibility toggle, editable TDP Watts, and live simulation metrics including `Peak Transient` current.
- **Floating Viewport HUDs (Overlay Selector, Trace Current Callouts & Power-Rail Highlighting):**
  - **Bottom-Right Overlay Selector Dropdown:** Sits flush beside the colorbar legend to switch live between **Temperature [°C]**, **Voltage [V]**, **Voltage Drop [mV]**, **Current [A]**, **Current Density [A/mm²]**, **Power Density [mW/mm³]**, or **Off**, paired with a quick copper-layer selector (`F.Cu` / `In*.Cu` / `B.Cu`), an `I Traces` toggle, and a **`P99.5` / `Full` scale mode toggle** (`HeatmapScaleMode::AutoPercentile` with true-peak legend callout and ambient-faded thermal alpha `0.18 → 0.90` so single-pixel spikes never wash out the board).
  - **3D Trace Current Callouts (`A` / `mA` / `pk`):** Computes per-trace and per-arc branch currents via exact discrete **KCL cross-section flux integration** and transient MNA copper branch waveforms (including `pk X.XX A` callouts for capacitive/transient-only traces whose settled DC current is near zero), projecting collision-avoiding color-coded current badges directly over active traces in 3D and displaying exact `Current` & `Peak Transient` readouts in the Inspector and `Current [A]` Time Graphs.
  - **Top-Left Power-Label Highlight Bar (`GND`, `3V3`, `5V`, `12V`, `Other`):** Zero-rebuild per-net 3D highlighting across traces, arcs, pads, vias, and copper pours with distinct per-rail colors (multi-select supported), plus individual per-rail highlight toggles in the Explorer `Power Rails & Pours` list.
- **Preferences & Presets Modal (`raptor_presets.json`):**
  - Stored portably next to the executable (`<exe_dir>/raptor_presets.json`) when writable, automatically falling back to `%APPDATA%\RaptorPcbSim\raptor_presets.json`.
  - **Theme & Colors Tab:** Built-in schemas (`Material Dark Purple`, `Obsidian Violet`, `Midnight Teal`, `High Contrast Dark`) plus individual color pickers for every UI, viewport, and PCB layer token — all saved as human-readable hex strings with live hot-reload.
  - **JSON Presets Tab:** Save/Load/Delete named presets, Import/Export JSON, **Reload JSON from Disk**, Reset Defaults.
  - **Compute & Solver Tab:** Auto GPU→CPU / Force GPU / Force CPU, VRAM cap %, grid resolution (`0.05..=2.0 mm` with live cell count preview), thermal environment, 2-way coupling, and KiCad 3D library search path manager (`+ Add Path`, `Browse Folder…`, `Auto-Detect KiCad`, `Rebuild 3D`).

## Editable JSON Color Schema Example (`raptor_presets.json`)

Every field inside `ui_colors` supports partial overrides (`#RGB`, `#RRGGBB`, or `#RRGGBBAA`):

```json
{
  "schema_version": 1,
  "active_theme_name": "Material Dark Purple",
  "ui_colors": {
    "bg_primary": "#121216",
    "bg_panel": "#1B1A22",
    "bg_card": "#24222E",
    "accent_primary": "#BB86FC",
    "accent_active": "#9C6ADE",
    "accent_secondary": "#D0BCFF",
    "selection_bg": "#4A356B",
    "text_primary": "#EDEAF6"
  }
}
```

## Workspace Layout

| Crate | Responsibility |
|---|---|
| `crates/pcb-core` | Canonical PCB IR, materials, boundary conditions, probes, LTTB, color schema, JSON presets |
| `crates/kicad-io` | KiCad 10 S-expression parser, ZSTD `embedded_files`, `.kicad_sch` merger |
| `crates/pcb-mesh3d` | Board/copper/via extrusion, VRML/glTF/OBJ/STL loader, IPC-7351 procedural 3D, BVH picker |
| `crates/sim-engine` | `ComputeBackend`, 2.5D rasterizer, DC IR Drop & Coupled Transient Thermal solvers |
| `crates/raptor-app` | `eframe`/`egui` desktop UI, custom `wgpu` PBR viewport, cancellable `JobManager`, live hot-reload sync |
| `crates/raptor-mcp` | Official `rmcp` v3.17 MCP server (`stdio` + Streamable HTTP, `--compact-schemas`, safe S-expr patcher, `kicad-cli`, PNG heatmaps) |

## Build & Run

```powershell
cargo build --release
.\target\release\raptor-app.exe
.\target\release\raptor-mcp.exe --http 127.0.0.1:8765 --compact-schemas
```

See [docs/mcp_server.md](docs/mcp_server.md) for **Antigravity**, **Ghost Inference**, and **Ollama** setup guides plus live `raptor-app` hot-reload sync.

Run tests, lint checks, and headless end-to-end smoke test:

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
.\target\release\raptor-app.exe --smoke-test
.\target\release\raptor-app.exe --smoke-pcb path\to\board.kicad_pcb --cell-mm 0.10 --duration 60 --sample-dt 0.1 --ambient 20 --stream
```

### Verified Status (`fix/mna-diode-ir-drift-and-heatmaps`)
- **Automated Tests:** `56/56` passing (`pcb-core`: 8, `kicad-io`: 7, `pcb-mesh3d`: 5, `sim-engine`: 31 including diode series-$R_s$ KCL, zero-load GPU/CPU IR-drop drift, `(lib_symbols ...)` TVS/Zener/RGB-LED parsing, and full `bms_4s_5a` coupled sanity, `raptor-app`: 1 loopback live-sync test, `raptor-mcp`: 4 covering `rmcp` v3.17 stdio handshake & `--compact-schemas`, Streamable HTTP `/health` & `/mcp`, end-to-end demo board MNA/IR/grid-cache/PNG heatmap, and safe `in_place: true` `.bak` S-expr patching with schematic sync).
- **Clippy:** Zero warnings with `--all-targets -- -D warnings`.
- **Live `raptor-mcp` Verification (`bms_4s_5a.kicad_pcb`, `0.25 mm`, `30 s`, RTX 4050 Vulkan, `2.04 s`):**
  - Exact diode+$R_s$ + `(lib_symbols ...)` bidirectional `Device:D_TVS` fix dropped `D2` (`SMCJ33A`) from `1.215 MA` → **`0.0 A`** with BOM mismatch warning emitted.
  - Perturbation-space residual SOR eliminated `+418.6 mV` zero-load `f32` drift (`max_v = 30.0000 V`, `max_drop_mv = 16.55 mV`, `total_joule_power_w = 0.087 W`, `256` iters).
  - Coupled thermal dropped from `500.0 °C` → **`25.00..28.61 °C`** (`105` footprints populated in `hottest_components`); `render_heatmap_png` exports P99.5 auto-contrast (`scale_max = 26.47 °C`, `max = 28.61 °C`).
- **GPU Rasterization & Resident Solver Performance (`NVIDIA GeForce RTX 4050 Laptop GPU / Vulkan`):**
  - Hardware `wgpu` `Rgba32Uint` PCB grid rasterization (`earcutr` zone triangles + analytic SDF quads) + zero-alloc counting-sort CSR builder, persistent `GpuIrDropState` + half-width packed Red-Black WGSL kernels (`100%` active warp lanes), GPU-side `ir_reduce.wgsl` (`<= 4 KB` convergence readback), GPU-side `thermal_reduce.wgsl` (`<= 8–32 KB` min/max + probe gather), Rayon-parallel postprocessing/precompute, `Arc<Vec<f32>>` zero-copy snapshot sharing, and coalesced UI heatmap refreshes.
  - Ultra-resolution streaming BMS (`0.10 mm`, `1340×781×4` = 4.19M cells, `60 s`, `0.1 s` graph sampling, `20 °C` ambient, `90%` VRAM): **0.058 s** GPU grid rasterization (down from ~17.5 s — **~300× faster startup**), **34.29 s** solve (**35.58 s** total wall time vs. **68.55 s** before), streaming **601** graph frames with **35** full-grid heatmap readbacks.
  - Demo board (`--smoke-test`): Passes end-to-end (`300×200×4`, `0.20 mm`, `gpu=true`, `T=25.0..53.5 °C`, `max_drop=2.9 mV`, 18 deduplicated pin graphs, 11/11 authentic KiCad 3D models).
- **Architecture Reference:** See [docs/architecture.md](docs/architecture.md) for coordinate conventions, KiCad 10 `embedded_files` decoding, WGSL/CPU parity design, and Phase 2–3 extension points.

## Roadmap

- **Phase 1 (Current):** KiCad 10 import, 3D assembly, DC IR Drop & Hotpaths, Coupled Transient Thermal, Probes & Time Graphs, Editable JSON Theme & Presets.
- **Phase 2 (Planned):** Electrostatics (E-field) & Thermo-Mechanical Stress (FEM).
- **Phase 3 (Planned):** Full-Wave 3D FDTD EM, Near/Far-Field EM Radiation (FFT), & Optional Native CUDA backend.
