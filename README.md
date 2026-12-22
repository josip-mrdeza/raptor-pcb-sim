# Raptor PCB Simulator (`raptor-pcb-sim`)

GPU-accelerated **KiCad 10** 3D PCB multiphysics simulator written in Rust.

## Overview (Phase 1 MVP)

- **KiCad 10 Native Input:** Parses `.kicad_pcb` and `.kicad_sch` (with KiCad 7–9 compatibility), including stackup definitions, copper zones, vias, traces, arcs, footprints, schematic TDP/value merging, and KiCad 10 ZSTD+Base64 `embedded_files` (`kicad-embed://`).
- **Fully Assembled 3D PBR Viewport:** Custom `wgpu` 3D renderer inside `eframe`/`egui` with GPU instancing, 3-tier model assembly (embedded/external `.wrl`/`.glb`/`.obj`/`.stl`, parametric IPC-7351 procedural packages, courtyard fallback), BVH element picking, and live heatmap overlays.
- **Portable GPU Compute + CPU Fallback:** Runs `wgpu` WGSL compute shaders with time-sliced submissions and a VRAM budget guard, automatically falling back to multithreaded `rayon` CPU solvers. Includes a feature-gated `cuda` slot for a future native CUDA backend.
- **Phase 1 Physics Solvers:**
  - 2.5D Multi-Layer DC IR Drop, Voltage Drop, Current Density & Hotpath Solver (Red-Black SOR)
  - Coupled 2.5D/3D Layered Transient Thermal Solver with optional 2-way electro-thermal resistance feedback
- **Spatial Probes & Side-Menu Time Graphs:** Layer-locked 2D disk or 3D sphere probes with strict radius filtering, sub-cell interpolation, color-coded `egui_plot` time-series charts, LTTB downsampling, and CSV export.
- **Editable JSON Color Schema & Presets:** Material Design 3 Dark theme with purple accents by default, stored as human-readable hex strings inside portable `raptor_presets.json` next to the app directory (with `%APPDATA%` fallback).

## Completed Features (Phase 1 MVP Progress)

### `pcb-core` — Canonical IR, Probes, Color Schema & Presets
- Right-handed Z-up canonical `PcbProject` IR (stackup, copper layers, traces, arcs, vias, zones, footprints, pads, embedded assets, materials, boundary conditions).
- Spatial `Probe` (`LayerDisk` / `Sphere3D`) with `TimeSeriesBuffer`, LTTB downsampling, and RFC-4180 CSV export.
- Fully editable `UiColorSchema` (hex strings with partial JSON override support) and portable `raptor_presets.json` with atomic writes and `%APPDATA%` fallback.

### `kicad-io` — KiCad 10 Parser & Demo Board (`feat/kicad-io`)
- Cooperative-cancellable S-expression parser supporting KiCad 7–10 `.kicad_pcb` and `.kicad_sch` files.
- KiCad 10 `(embedded_files ...)` Base64 + ZSTD decompression with SHA-256 verification and `kicad-embed://` URI mapping.
- Full stackup Z-coordinate extraction, `Edge.Cuts` contour chaining (with cutouts), rotated footprint-to-board pad transforms, copper zone `filled_polygon` extraction, and schematic value/TDP/property merging.
- Includes `samples/buck_regulator_demo.kicad_pcb` + `.kicad_sch`: a 4-layer 60×40 mm 24V→5V/4A buck converter with thermal vias and a deliberate 0.35 mm bottleneck trace for IR drop, current crowding, and thermal validation.

### `pcb-mesh3d` — 3D Board Assembly & BVH Picker (`feat/pcb-mesh3d`)
- Extrudes FR-4 dielectric substrate (`earcutr` with cutouts), per-layer copper traces/zones/pads, and plated vias into right-handed Z-up 3D geometry.
- 3-tier parallel (`rayon`) component assembly with GPU instancing deduplication: (1) embedded/local `.wrl` (built-in VRML 2.0 parser), `.glb`/`.gltf`, `.obj`, `.stl`; (2) parametric IPC-7351 procedural packages (SMD passives, SOIC/QFP/QFN, DPAK/TO-252, inductors, electrolytic caps, terminal blocks); (3) courtyard proxy fallback.
- AABB BVH ray picker (`BvhPicker`) with semantic priority ordering for component/via/pad/trace/zone selection cycling.

### `sim-engine` — Compute Backend & Multilayer Grid (`feat/sim-engine`)
- Portable `ComputeContext` wrapping a headless `wgpu` WGSL compute device (DX12/Vulkan/Metal) with automatic multithreaded `rayon` CPU fallback and a feature-gated `cuda` stub (`--features cuda`) for Phase 3.
- `VramBudget` upfront memory guard (default 70% cap) with automatic grid coarsening warnings so consumer GPUs never OOM.
- Parallel 2.5D multi-layer PCB rasterizer (`SimGrid`) preserving copper layer Z positions, sub-grid trace width scaling, hollow plated via barrel conductance, and boundary condition / TDP mapping.
- Strict radius-filtered `evaluate_probes` supporting `LayerDisk` (no cross-layer bleed) and `Sphere3D`, bilinear sub-cell interpolation, and `PeakMax`/`Mean`/`Min`/`RMS`/`IntegralFlux` reductions.
- **2.5D Multi-Layer DC IR Drop, Current Density & Hotpath Solver (`ir_drop.wgsl` + `ir_drop.rs`):** Race-free 2-pass Red-Black SOR on `wgpu` WGSL (time-sliced `<= 64` sweeps/submit) with identical Rayon CPU parity (`max_rel_diff < 1e-3` on RTX 4050), analytical straight-trace resistance accuracy `< 1.5%`, exact Joule power computation, and ranked bottleneck hotpaths linked to owning `ElementId`s.
- **Coupled Transient Thermal Solver (`thermal.wgsl` + `thermal.rs`):** Race-free ping-pong explicit finite-volume heat solver with anisotropic Cu/FR-4 conduction, thermal via links, convection + Stefan-Boltzmann radiation, automatic CFL-safe timestepping, optional 2-way electro-thermal `σ(T)` feedback, analytical steady-state cooling accuracy `< 1%`, RTX 4050 GPU/CPU parity `< 1e-3`, streaming `SimFrameSnapshot` telemetry, and immediate cooperative cancellation.

### `raptor-app` — Theme Engine & 3D PBR Viewport (`feat/raptor-app`)
- Live Material Design 3 Dark theme engine (`apply_theme`) driven by editable hex tokens in `UiColorSchema` — updates surfaces, purple accents, borders, text, layer colors, and probe palettes immediately without restarting.
- Custom offscreen Z-buffered `wgpu` 3D PBR viewport embedded inside `egui` (`egui_wgpu::CallbackTrait`) with studio lighting, instanced component meshes, automatic Board Ghost Mode, `Rgba8Unorm` colormapped heatmap overlays, selection bounding highlights, and translucent 3D probe disks/spheres.
- Right-handed Z-up `OrbitCamera` with `Top`/`Bottom`/`Iso`/`Front`/focus presets and NDC-exact ray casting for BVH picking.

### `raptor-app` — Desktop Workspace, Graphs & Editable JSON Presets (`feat/raptor-app`)
- **Cancellable Multithreaded `JobManager`:** KiCad loading, 3D assembly, grid rasterization, and GPU/CPU solves run off the UI thread with live progress bar and instant **Cancel (`Esc`)**.
- **Explorer Left Panel:** Searchable Layers (with color swatches and visibility toggles), Probes (add/delete, color picker synced to graphs, radius slider, `LayerDisk` / `Sphere3D`, reduction mode), Hotpaths (click to zoom directly to critical bottleneck traces/vias), Components (model source badges), and Nets.
- **Right Side Menu:**
  - **Time Graphs Tab:** Color-coded `egui_plot` curves synchronized with 3D probes, interactive legend, field selector (`Temperature °C`, `Voltage V`, `Voltage Drop mV`, `Current Density A/mm²`, `Power Density mW/mm³`), LTTB downsampling, live numeric readouts, and **Export CSV**.
  - **Inspector Tab:** Full CAD properties, editable component TDP Watts, editable net voltage sources / current loads, and live simulation metrics.
- **Floating Heatmap Colorbar Legend:** Shown over the 3D viewport whenever a simulation overlay is active, with automatic Board Ghost Mode.
- **Preferences & Presets Modal (`raptor_presets.json`):**
  - Stored portably next to the executable (`<exe_dir>/raptor_presets.json`) when writable, automatically falling back to `%APPDATA%\RaptorPcbSim\raptor_presets.json`.
  - **Theme & Colors Tab:** Built-in schemas (`Material Dark Purple`, `Obsidian Violet`, `Midnight Teal`, `High Contrast Dark`) plus individual color pickers for every UI, viewport, and PCB layer token — all saved as human-readable hex strings with live hot-reload.
  - **JSON Presets Tab:** Save/Load/Delete named presets, Import/Export JSON, **Reload JSON from Disk**, Reset Defaults.
  - **Compute & Solver Tab:** Auto GPU→CPU / Force GPU / Force CPU, VRAM cap %, grid resolution, thermal environment, 2-way coupling, KiCad 10 3D library search paths.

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
| `crates/raptor-app` | `eframe`/`egui` desktop UI, custom `wgpu` PBR viewport, cancellable `JobManager` |

## Build & Run

```powershell
cargo build --release
.\target\release\raptor-app.exe
```

Run tests, lint checks, and headless end-to-end smoke test:

```powershell
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
.\target\release\raptor-app.exe --smoke-test
```

### Verified Phase 1 Status (`v0.1.0`)
- **Automated Tests:** `21/21` passing (`pcb-core`: 4, `kicad-io`: 5, `pcb-mesh3d`: 3, `sim-engine`: 9 including analytical IR drop `< 1.5%`, analytical thermal cooling `< 1%`, RTX 4050 GPU/CPU parity `< 1e-3`, radius probe isolation, and mid-solve cancellation).
- **Clippy:** Zero warnings with `--all-targets -- -D warnings`.
- **Release Smoke Test:** Passes end-to-end on `NVIDIA GeForce RTX 4050 Laptop GPU (Vulkan)` — loads KiCad 10 demo PCB + schematic (5 merged symbols), assembles 6 layer meshes + 15 component instances, runs coupled electro-thermal solve (`gpu=true`, `T=25.0..64.0 °C`), and verifies editable JSON color/preset roundtrip.
- **Architecture Reference:** See [docs/architecture.md](docs/architecture.md) for coordinate conventions, KiCad 10 `embedded_files` decoding, WGSL/CPU parity design, and Phase 2–3 extension points.

## Roadmap

- **Phase 1 (Current):** KiCad 10 import, 3D assembly, DC IR Drop & Hotpaths, Coupled Transient Thermal, Probes & Time Graphs, Editable JSON Theme & Presets.
- **Phase 2 (Planned):** Electrostatics (E-field) & Thermo-Mechanical Stress (FEM).
- **Phase 3 (Planned):** Full-Wave 3D FDTD EM, Near/Far-Field EM Radiation (FFT), & Optional Native CUDA backend.
