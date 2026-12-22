# Raptor PCB Simulator — Architecture Guide

## 1. Coordinate System & Units

- **World 3D Viewport (mm, Right-Handed Z-Up):**
  - `+X` = KiCad `+X` (right)
  - `+Y` = `-KiCad Y` (up in top plan view, preserving right-handedness)
  - `+Z` = up through the PCB stackup (`Z = 0.0` at board bottom surface, `Z = stackup.total_thickness_mm` at top surface).
- **Physics Engine (Strict SI Internally):**
  - Conversions happen at the `SimGrid::build` boundary (`mm → m`).
  - Solvers compute in `V`, `A`, `S/m`, `W/m³`, `W/(m·K)`, `K`, `s` and convert back to engineering display units (`mV`, `A/mm²`, `°C`, `mW/mm³`, `ms`/`s`) at the UI and CSV boundary.

## 2. Five-Crate Workspace

| Crate | Purpose | Key Types / Entrypoints |
|---|---|---|
| `pcb-core` | Canonical PCB IR, materials, boundary conditions, spatial probes, LTTB downsampling, cooperative cancellation, editable hex color schemas, portable JSON presets | `PcbProject`, `Stackup`, `BoundaryConditions`, `Probe`, `TimeSeriesBuffer`, `downsample_lttb`, `UiColorSchema`, `HexColor`, `AppPreferences`, `CancellationToken` |
| `kicad-io` | Cooperative-cancellable KiCad 7–10 `.kicad_pcb` & `.kicad_sch` parser, KiCad 10 Base64+ZSTD `embedded_files`, schematic-to-PCB metadata/TDP merge | `parse_sexpr`, `parse_embedded_files`, `parse_kicad_pcb_file`, `parse_kicad_sch_file`, `merge_schematic_into_pcb` |
| `pcb-mesh3d` | Extruded FR-4/copper/via geometry (`earcutr`), 3-tier parallel 3D component assembly (`.wrl`, `.glb`/`.gltf`, `.obj`, `.stl`, parametric IPC-7351 procedural packages, courtyard proxy), AABB BVH picking | `build_board_meshes`, `parse_vrml_bytes`, `generate_ipc_package_mesh`, `assemble_scene`, `BvhPicker` |
| `sim-engine` | Portable GPU (`wgpu` WGSL) + multithreaded Rayon CPU physics engine, 2.5D multi-layer rasterizer, VRAM budget guard, radius-filtered probe evaluator, DC IR drop/hotpaths, coupled transient thermal solver | `ComputeContext`, `VramBudget`, `SimGrid`, `evaluate_probes`, `solve_ir_drop`, `solve_coupled_thermal`, `SimFrameSnapshot`, `SolverId` |
| `raptor-app` | `eframe`/`egui` desktop UI, live `UiColorSchema` Material Dark theme engine, offscreen Z-buffered `wgpu` 3D PBR viewport, cancellable `JobManager`, side-menu `egui_plot` time graphs, Preferences & JSON Presets modal | `RaptorApp`, `apply_theme`, `OrbitCamera`, `PcbViewportCallback`, `JobManager` |

## 3. KiCad 10 `embedded_files` Pipeline

1. `parse_embedded_files` locates `(embedded_files (file (name ...) (type ...) (checksum ...) (data ...)))`.
2. Strips ASCII whitespace from the Base64 payload and decodes it via `base64`.
3. Detects the Zstandard frame header (`0xFD2FB528` little-endian) and decompresses via `zstd` (falling back to raw bytes if uncompressed).
4. Optionally verifies the lowercase SHA-256 `(checksum ...)` digest, logging a non-fatal warning on mismatch.
5. Registers assets under both `kicad-embed://<name>` and bare `<name>`.

## 4. 3-Tier 3D Assembly & GPU Instancing

1. **Tier 1 (`Embedded` / `3D File`):** Resolves `kicad-embed://` assets first, then local search directories (`${KICAD10_3DMODEL_DIR}`, project directory, user paths in Preferences) for `.wrl`, `.glb`/`.gltf`, `.obj`, and `.stl`. For `.step`/`.stp` references, checks sibling `.wrl`/`.glb`/`.obj`/`.stl` automatically.
2. **Tier 2 (`IPC-3D`):** Parametric IPC-7351 procedural 3D generator constructs realistic multi-material packages (SMD passives, LEDs, gull-wing SOIC/QFP, QFN/DFN, DPAK/TO-252 power MOSFETs, molded inductors, electrolytic cans, screw terminals, mounting hole rings).
3. **Tier 3 (`Proxy`):** Chamfered courtyard extrusion fallback ensures every placed footprint renders as an assembled 3D element.

Identical meshes are deduplicated inside `AssembledScene::component_meshes` and referenced by per-instance `ModelInstance` transforms.

## 5. Physics Solvers & GPU/CPU Parity Design

Both Phase 1 solvers use **race-free, atomic-free algorithms** so identical math executes on `wgpu` WGSL compute shaders and `rayon` CPU threads:

- **2.5D Multi-Layer DC IR Drop & Hotpaths (`ir_drop.wgsl` + `ir_drop.rs`):**
  - 2-pass **Red-Black SOR** (even parity then odd parity) solving discrete KCL with in-plane harmonic-mean conductance, hollow plated via barrel links (CSR adjacency), Dirichlet voltage anchors, and Neumann current injections.
  - Time-sliced GPU dispatches (`<= 64` sweeps per submit) avoid Windows WDDM TDR resets and check `CancellationToken` between slices.
  - Post-processing computes voltage drop $\Delta V$, current density $|\mathbf{J}|$, exact cell Joule heating $P_{\text{Joule}} = \sum \tfrac{1}{2} G_{ab}(V_a - V_b)^2$, and ranked bottleneck hotpaths linked back to owning `ElementId`s.
- **Coupled 2.5D/3D Layered Transient Thermal (`thermal.wgsl` + `thermal.rs`):**
  - Ping-pong double-buffered (`temp_in` → `temp_out`) explicit finite-volume heat balance with anisotropic Cu/FR-4 in-plane & through-plane conductance, vertical thermal via links, Joule + component TDP sources, top/bottom convection, and Stefan-Boltzmann radiation.
  - Automatic CFL-safe timestep $\Delta t \le 0.42 \min_c(C_{\text{th},c} / \sum G_c)$ prevents numerical blow-up.
  - Optional 2-way electro-thermal coupling updates copper conductivity $\sigma(T) = \sigma_{20}/(1 + \alpha(T - 20^\circ\text{C}))$ and refreshes DC IR Joule power every `coupling_interval_s`.

## 6. Editable JSON Color Schema (`raptor_presets.json`)

Preferences resolve portably to `<exe_dir>/raptor_presets.json` when writable, with automatic fallback to `%APPDATA%\RaptorPcbSim\raptor_presets.json`. All writes are atomic (`*.json.tmp` → `sync_all()` → `rename`).

Every field inside `ui_colors` has its own `#[serde(default)]` loader, so hand-editing even a single key preserves all other defaults:

- `bg_primary`, `bg_panel`, `bg_card`, `bg_hover`, `border_subtle`
- `accent_primary`, `accent_active`, `accent_secondary`, `selection_bg`
- `text_primary`, `text_secondary`, `text_muted`
- `status_success`, `status_warning`, `status_error`
- `viewport_bg_top`, `viewport_bg_bottom`
- `layer_colors` (per-layer map, e.g. `"F.Cu"`, `"In1.Cu"`, `"In2.Cu"`, `"B.Cu"`, `"Pads"`, `"Silkscreen"`, `"Soldermask"`, `"Substrate"`)
- `probe_palette` (array of Okabe-Ito colorblind-safe hex strings synchronized between 3D probe rings and side-menu graph curves)

Built-in schemas selectable in **Preferences → Theme & Colors**: `Material Dark Purple` (default), `Obsidian Violet`, `Midnight Teal`, and `High Contrast Dark`.

## 7. Phase 2–3 Extension Slots

- **Solver Registry (`crates/sim-engine/src/registry.rs`):** Already defines `ElectrostaticsEField` (Phase 2), `ThermoMechanicalStress` (Phase 2), `FullWaveEmFdtd` (Phase 3), and `EmRadiationFarField` (Phase 3).
- **Material Cards (`crates/pcb-core/src/materials.rs`):** Already store `relative_permittivity`, `loss_tangent`, `youngs_modulus_gpa`, and `cte_ppm_k`.
- **Native CUDA Backend (`crates/sim-engine/src/cuda_stub.rs`):** Feature-gated behind `--features cuda` so a future `cudarc` PTX backend drops in cleanly beside `WgpuComputeContext` and `Rayon` CPU fallback.
