# Raptor PCB MCP Server (`raptor-mcp`)

`raptor-mcp` is an official **`rmcp` v3.17** Model Context Protocol server for iterative KiCad 10 + Raptor PCB multiphysics prototyping. It links directly against `pcb-core`, `kicad-io`, and `sim-engine` (no GUI overhead) and shares the same `wgpu` GPU/Rayon CPU physics kernels and sparse MNA RLC solver as `raptor-app`.

## Build

```powershell
cargo build --release --bin raptor-mcp
```

Binary location: `target\release\raptor-mcp.exe`

## CLI Flags

| Flag | Default | Description |
|---|---|---|
| *(default)* | `stdio` | Runs MCP JSON-RPC 2.0 over `stdin`/`stdout` (logs strictly to `stderr`). |
| `--http <addr>` | — | Serves Streamable HTTP MCP at `http://<addr>/mcp` plus `GET /health` (e.g. `--http 127.0.0.1:8765`). |
| `--compact-schemas` | `false` | Emits terse descriptions & stripped JSON schemas to save context tokens on 8B–32B local models. |
| `--read-only` | `false` | Disables disk-mutating tools (`patch_component_values`, `patch_trace_widths`; `dry_run=true` still works). |
| `--workspace <dir>` | — | Restricts all file reads, patches, and exports to `<dir>`. |
| `--live-addr <addr>` | `127.0.0.1:47891` | Loopback address for pushing hot-reload updates to an open `raptor-app` window (also `RAPTOR_LIVE_ADDR`). |
| `--no-live-sync` | `false` | Disables live GUI push notifications. |

## Client Configurations

### 1. Antigravity (`mcp_config.json`, stdio)

```json
{
  "mcpServers": {
    "raptor-pcb-sim": {
      "command": "C:\\Projects\\PCBAppProject\\target\\release\\raptor-mcp.exe",
      "args": []
    }
  }
}
```

### 2. Ghost Inference (stdio or Streamable HTTP)

**stdio (recommended for local launch):**
```json
{
  "mcpServers": {
    "raptor-pcb-sim": {
      "command": "C:\\Projects\\PCBAppProject\\target\\release\\raptor-mcp.exe",
      "args": ["--compact-schemas"]
    }
  }
}
```

**Streamable HTTP (warm persistent GPU session):**
```powershell
.\target\release\raptor-mcp.exe --http 127.0.0.1:8765 --compact-schemas
```
Point Ghost Inference at `http://127.0.0.1:8765/mcp` (health check: `http://127.0.0.1:8765/health`).

### 3. Ollama (Open WebUI / `mcpo` or Python bridge)

Start the warm HTTP server:
```powershell
.\target\release\raptor-mcp.exe --http 127.0.0.1:8765 --compact-schemas
```

- **Open WebUI:** Connect directly as a Streamable HTTP MCP tool server at `http://127.0.0.1:8765/mcp`, or bridge via `uvx mcpo --port 8000 -- C:\Projects\PCBAppProject\target\release\raptor-mcp.exe --compact-schemas`.
- **Direct Python (`mcp` + `ollama`):**
```python
import asyncio, json, ollama
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession

async def main():
    async with streamablehttp_client("http://127.0.0.1:8765/mcp") as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            ollama_tools = [{"type": "function", "function": {
                "name": t.name, "description": t.description or "", "parameters": t.inputSchema
            }} for t in tools]
            msgs = [{"role": "user", "content": "Load samples/buck_regulator_demo.kicad_pcb and audit physics DRC."}]
            while True:
                resp = ollama.chat(model="qwen2.5-coder:14b", messages=msgs, tools=ollama_tools)
                msgs.append(resp["message"])
                if not resp["message"].get("tool_calls"):
                    print(resp["message"]["content"])
                    break
                for tc in resp["message"]["tool_calls"]:
                    out = await session.call_tool(tc["function"]["name"], tc["function"]["arguments"])
                    msgs.append({"role": "tool", "content": out.content[0].text})

asyncio.run(main())
```

## Live Hot-Reload Sync with `raptor-app`

When `raptor-app` is open, it automatically enables **Live Sync** (toggle in the top bar):
1. **Loopback Control Listener (`http://127.0.0.1:47891`, override via `RAPTOR_LIVE_ADDR`):** `raptor-mcp` pushes instant reload, boundary-condition sync, focus, and optional `auto_sim` updates after `load_project`, `patch_*`, `set_voltage_source`, `set_current_load`, or `sync_live_gui`. Camera orientation is preserved across hot-reloads.
2. **Disk mtime Watcher (`500 ms` poll):** Any external save from KiCad PCB/Schematic Editor automatically reloads in place.

If `raptor-app` is not running, `raptor-mcp` times out silently in `<150 ms` and continues normally.

## Tool Catalog (23 Tools)

### Group A — Project & Inspection
- `load_project` — Parse `.kicad_pcb` + auto-discovered `.kicad_sch` sheets and infer power rails/sources.
- `get_board_summary` — Stackup, rails, connectors, copper pours, boundary conditions, MNA summary.
- `query_components` — Filter footprints by ref/net/prefix with MNA electrical model badges & pin mappings.
- `query_nets_and_traces` — Nets, trace segments, estimated `R`, settled/peak `I`, `J`, `V`, `P`.

### Group B — Boundary Conditions & What-If Tuning
- `set_voltage_source` — Add/update/toggle/remove in-memory voltage sources (with waveforms).
- `set_current_load` — Add/update/toggle/remove in-memory current loads/sources (with return pads).
- `override_component_params` — Override value, `ESR`, `DCR`, `Rds_on`, `mosfet_state`, `tdp_w`, `dnp` in memory.
- `set_sim_config` — Tune `cell_size_mm`, `duration_s`, `ambient_c`, convection, VRAM cap, and MNA soft-start/steps.

### Group C — Simulation Execution
- `run_mna_transient` — Adaptive `f64` MNA RLC solver with distributed PCB copper RL branches.
- `run_ir_drop` — 2.5D multi-layer GPU/CPU DC IR drop & hotpaths (with `SimGrid` reuse).
- `run_coupled_electro_thermal` — Full coupled MNA + IR + 3D-layered implicit transient thermal solve.

### Group D — Waveforms, Probes & Automated Physics Audit
- `get_pin_waveforms` — Deduplicated logical pin stats, LTTB curve points, optional CSV export.
- `get_trace_waveforms` — Exact KCL trace/arc/via waveform stats, LTTB curve points, optional CSV export.
- `place_and_eval_probes` — Evaluate `LayerDisk` or `Sphere3D` probes across any solved field.
- `check_design_rules_physics` — Pass/warn/fail audit for max temp, IR drop %, trace `J` + **IPC-2152 min trace width**, capacitor inrush, and floating power nets.
- `compare_simulations` — Delta table (`ΔT`, `Δdrop_mv`, `ΔJ`, `ΔP`, per-part & per-trace) vs pinned baseline or `"prev"`.

### Group E — KiCad CLI, Safe Patching, Heatmap PNG & Live GUI
- `kicad_run_drc` — Runs `kicad-cli pcb drc --format json` and summarizes violations.
- `kicad_run_erc` — Runs `kicad-cli sch erc --format json` and summarizes violations.
- `kicad_export_fab` — Exports `gerber`, `drill`, `bom`, `step`, `pdf` via `kicad-cli`.
- `patch_component_values` — Byte-span-preserving S-expr patcher (`in_place: true` default, timestamped `.bak`, full `kicad-io` re-parse validation before write, optional schematic sync).
- `patch_trace_widths` — Safe trace segment width patcher by `segment_id` or `net_name` (`in_place: true` default with `.bak` + validation).
- `render_heatmap_png` — Renders a colormapped 2D PNG with colorbar strip (and optional MCP `image` content block).
- `sync_live_gui` — Pushes reload/focus/auto-sim commands to an open `raptor-app` window.

## Typical Iterative Prototyping Loop

1. `load_project("board.kicad_pcb")`
2. `run_coupled_electro_thermal(pin_baseline_name="rev0")`
3. `check_design_rules_physics()` → identifies bottleneck trace segment & IPC-2152 recommended width
4. `patch_trace_widths(edits=[{segment_id: 412, width_mm: 1.0}])` → validates, saves `.bak`, patches in place, reloads `raptor-app`
5. `kicad_run_drc()` → verifies no clearance violations introduced
6. `run_coupled_electro_thermal()` + `compare_simulations(baseline_name="rev0")` → verifies `ΔT`, `Δdrop_mv`, and `ΔJ` improved
