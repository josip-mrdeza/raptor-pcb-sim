//! Stateful multi-session cache holding parsed `PcbProject`s, shared GPU/CPU `ComputeContext`,
//! geometry-fingerprinted `SimGrid`s, simulation results, mtime auto-reload tracking, and baselines.

use kicad_io::{
    discover_and_load_schematics_for_pcb, merge_schematic_into_pcb, parse_kicad_pcb_file,
};
use pcb_core::{
    CancellationToken, ComputeBackendPref, ElementId, PcbProject, SimDefaults,
};
use serde::{Deserialize, Serialize};
use sim_engine::{ComputeContext, IrDropResult, MnaResult, SimGrid, ThermalResult, VramBudget};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// Compact comparable telemetry summary captured after any simulation run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SimSnapshotSummary {
    pub label: String,
    pub solver: String,
    pub max_temp_c: Option<f32>,
    pub min_temp_c: Option<f32>,
    pub max_drop_mv: Option<f32>,
    pub max_j_a_mm2: Option<f32>,
    pub total_joule_power_w: Option<f32>,
    pub mna_converged: Option<bool>,
    pub mna_steps: Option<usize>,
    /// Keyed by component reference (e.g. `"Q1"`, `"C16"`).
    pub components: HashMap<String, ComponentSnap>,
    /// Keyed by compact element ID string (e.g. `"segment:412"`, `"via:18"`).
    pub elements: HashMap<String, ElementSnap>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ComponentSnap {
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub peak_pin_current_a: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ElementSnap {
    pub net_name: String,
    pub settled_i_a: Option<f32>,
    pub peak_i_a: Option<f32>,
    pub drop_mv: Option<f32>,
    pub j_a_mm2: Option<f32>,
}

pub struct BoardSession {
    pub session_id: String,
    pub pcb_path: PathBuf,
    pub sch_files: Vec<PathBuf>,
    pub file_mtimes: HashMap<PathBuf, SystemTime>,
    pub auto_schematic: bool,
    pub project: PcbProject,
    pub sim_defaults: SimDefaults,
    pub vram_budget_pct: u32,
    pub cached_grid: Option<(u64, Arc<SimGrid>)>,
    pub last_grid: Option<Arc<SimGrid>>,
    pub last_mna: Option<MnaResult>,
    pub last_ir: Option<IrDropResult>,
    pub last_thermal: Option<ThermalResult>,
    pub prev_snapshot: Option<SimSnapshotSummary>,
    pub last_snapshot: Option<SimSnapshotSummary>,
    pub baselines: HashMap<String, SimSnapshotSummary>,
    pub reload_count: u64,
}

impl BoardSession {
    pub fn mark_project_dirty(&mut self, geometry_changed: bool) {
        if geometry_changed {
            self.cached_grid = None;
        }
        self.last_mna = None;
        self.last_ir = None;
        self.last_thermal = None;
        self.last_grid = None;
    }

    pub fn record_mtimes(&mut self) {
        self.file_mtimes.clear();
        if let Ok(meta) = std::fs::metadata(&self.pcb_path)
            && let Ok(mt) = meta.modified()
        {
            self.file_mtimes.insert(self.pcb_path.clone(), mt);
        }
        for sp in &self.sch_files {
            if let Ok(meta) = std::fs::metadata(sp)
                && let Ok(mt) = meta.modified()
            {
                self.file_mtimes.insert(sp.clone(), mt);
            }
        }
    }

    /// Returns `true` if the PCB or any loaded schematic sheet changed on disk since last parse.
    pub fn files_changed_on_disk(&self) -> bool {
        for (path, old_mt) in &self.file_mtimes {
            match std::fs::metadata(path).and_then(|m| m.modified()) {
                Ok(new_mt) if new_mt != *old_mt => return true,
                Ok(_) => {}
                Err(_) => return true,
            }
        }
        false
    }

    /// Reloads PCB + schematic from disk, preserving `sim_defaults`, `vram_budget_pct`, and `baselines`.
    pub fn reload_from_disk(&mut self) -> Result<usize, String> {
        let cancel = CancellationToken::new();
        let (mut project, sch_files, merged_count) =
            parse_project_bundle(&self.pcb_path, self.auto_schematic, &cancel)?;
        // Preserve active in-memory boundary conditions only when nothing changed? No — disk reload
        // keeps freshly inferred defaults so schematic/PCB edits take effect cleanly.
        project.source_pcb_path = Some(self.pcb_path.clone());
        self.project = project;
        self.sch_files = sch_files;
        self.record_mtimes();
        self.mark_project_dirty(true);
        self.reload_count += 1;
        Ok(merged_count)
    }

    pub fn ensure_fresh(&mut self) -> Result<bool, String> {
        if self.files_changed_on_disk() {
            self.reload_from_disk()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn snapshot_from_results(&self, solver: &str, label: &str) -> SimSnapshotSummary {
        let mut snap = SimSnapshotSummary {
            label: label.to_string(),
            solver: solver.to_string(),
            ..Default::default()
        };

        if let Some(th) = &self.last_thermal {
            snap.min_temp_c = Some(th.min_temp_c);
            snap.max_temp_c = Some(th.max_temp_c);
        }
        let ir_ref = self
            .last_ir
            .as_ref()
            .or_else(|| self.last_thermal.as_ref().and_then(|t| t.last_ir.as_ref()));
        if let Some(ir) = ir_ref {
            snap.max_drop_mv = Some(ir.max_drop_mv);
            snap.max_j_a_mm2 = Some(ir.max_j_a_mm2);
            snap.total_joule_power_w = Some(ir.total_joule_power_w);
        }
        let mna_ref = self
            .last_mna
            .as_ref()
            .or_else(|| self.last_thermal.as_ref().and_then(|t| t.mna.as_ref()));
        if let Some(mna) = mna_ref {
            snap.mna_converged = Some(mna.converged);
            snap.mna_steps = Some(mna.steps_executed);
        }

        // Per-component metrics
        for fp in &self.project.footprints {
            let eid = ElementId::Footprint(fp.id);
            let temp_c = ir_ref.and_then(|ir| ir.element_metrics.get(&eid).and_then(|m| m.temp_c));
            let power_w = mna_ref
                .and_then(|m| m.component_power_w.get(&fp.id).copied())
                .or_else(|| {
                    ir_ref.and_then(|ir| {
                        ir.element_metrics
                            .get(&eid)
                            .and_then(|m| m.power_loss_mw)
                            .map(|mw| mw * 1e-3)
                    })
                });
            let peak_pin_current_a = mna_ref.map(|mna| {
                mna.circuit_ts
                    .pins_for_footprint(fp.id)
                    .into_iter()
                    .flat_map(|pw| pw.current_a.iter().map(|&(_, y)| y.abs() as f32))
                    .fold(0.0f32, f32::max)
            });
            if temp_c.is_some() || power_w.is_some() || peak_pin_current_a.is_some() {
                snap.components.insert(
                    fp.reference.clone(),
                    ComponentSnap {
                        temp_c,
                        power_w,
                        peak_pin_current_a,
                    },
                );
            }
        }

        // Per-trace/via/arc metrics
        for seg in &self.project.segments {
            let eid = ElementId::Segment(seg.id);
            insert_element_snap(
                &mut snap.elements,
                format!("segment:{}", seg.id),
                self.project.net_name(seg.net_id),
                eid,
                ir_ref,
                mna_ref,
            );
        }
        for arc in &self.project.arcs {
            let eid = ElementId::Arc(arc.id);
            insert_element_snap(
                &mut snap.elements,
                format!("arc:{}", arc.id),
                self.project.net_name(arc.net_id),
                eid,
                ir_ref,
                mna_ref,
            );
        }
        for via in &self.project.vias {
            let eid = ElementId::Via(via.id);
            insert_element_snap(
                &mut snap.elements,
                format!("via:{}", via.id),
                self.project.net_name(via.net_id),
                eid,
                ir_ref,
                mna_ref,
            );
        }

        snap
    }

    pub fn record_snapshot(&mut self, snap: SimSnapshotSummary, pin_baseline_name: Option<&str>) {
        if let Some(prev) = self.last_snapshot.replace(snap.clone()) {
            self.prev_snapshot = Some(prev);
        }
        if let Some(name) = pin_baseline_name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                self.baselines.insert(trimmed.to_string(), snap);
            }
        }
    }

    pub fn active_ir(&self) -> Option<&IrDropResult> {
        self.last_ir
            .as_ref()
            .or_else(|| self.last_thermal.as_ref().and_then(|t| t.last_ir.as_ref()))
    }

    pub fn active_mna(&self) -> Option<&MnaResult> {
        self.last_mna
            .as_ref()
            .or_else(|| self.last_thermal.as_ref().and_then(|t| t.mna.as_ref()))
    }

    pub fn build_or_reuse_grid(
        &mut self,
        compute: &ComputeContext,
        cell_mm_override: Option<f32>,
    ) -> Result<(Arc<SimGrid>, bool), String> {
        let cell_mm = cell_mm_override.unwrap_or(self.sim_defaults.cell_size_mm);
        let budget = VramBudget::from_capabilities(&compute.capabilities, self.vram_budget_pct);
        let geo_key = SimGrid::geometry_fingerprint(&self.project, cell_mm, budget.budget_bytes);

        if let Some((cached_key, cached_grid)) = &self.cached_grid
            && *cached_key == geo_key
        {
            let mut remapped = (**cached_grid).clone();
            remapped.remap_boundaries(&self.project);
            let arc = Arc::new(remapped);
            self.last_grid = Some(Arc::clone(&arc));
            return Ok((arc, true));
        }

        let cancel = CancellationToken::new();
        let grid = SimGrid::build_with_context(
            Some(compute),
            &self.project,
            &pcb_core::MaterialLibrary::default_engineering(),
            cell_mm,
            budget,
            &cancel,
        )
        .map_err(|e| format!("SimGrid build failed: {e}"))?;
        let arc = Arc::new(grid);
        self.cached_grid = Some((geo_key, Arc::clone(&arc)));
        self.last_grid = Some(Arc::clone(&arc));
        Ok((arc, false))
    }
}

fn insert_element_snap(
    out: &mut HashMap<String, ElementSnap>,
    key: String,
    net_name: &str,
    eid: ElementId,
    ir_ref: Option<&IrDropResult>,
    mna_ref: Option<&MnaResult>,
) {
    let m = ir_ref.and_then(|ir| ir.element_metrics.get(&eid));
    let settled_i_a = m
        .and_then(|x| x.current_a)
        .or_else(|| mna_ref.and_then(|mn| mn.branch_settled_current_a.get(&eid).copied()));
    let peak_i_a = m
        .and_then(|x| x.peak_current_a)
        .or_else(|| mna_ref.and_then(|mn| mn.branch_peak_current_a.get(&eid).copied()));
    let drop_mv = m.and_then(|x| x.voltage_drop_mv);
    let j_a_mm2 = m.and_then(|x| x.current_density_a_mm2);
    if settled_i_a.is_some() || peak_i_a.is_some() || drop_mv.is_some() || j_a_mm2.is_some() {
        out.insert(
            key,
            ElementSnap {
                net_name: net_name.to_string(),
                settled_i_a,
                peak_i_a,
                drop_mv,
                j_a_mm2,
            },
        );
    }
}

pub fn parse_project_bundle(
    pcb_path: &Path,
    auto_schematic: bool,
    cancel: &CancellationToken,
) -> Result<(PcbProject, Vec<PathBuf>, usize), String> {
    let mut project =
        parse_kicad_pcb_file(pcb_path, cancel).map_err(|e| format!("PCB parse failed: {e}"))?;
    let mut sch_files = Vec::new();
    let mut merged = 0usize;
    if auto_schematic
        && let Ok(Some((sch_doc, files))) = discover_and_load_schematics_for_pcb(pcb_path, cancel)
    {
        merged = merge_schematic_into_pcb(&sch_doc, &mut project);
        if let Some(first) = files.first() {
            project.source_sch_path = Some(first.clone());
        }
        project.warnings.push(format!(
            "Auto-loaded {} schematic sheet(s) ({merged} symbols merged).",
            files.len()
        ));
        sch_files = files;
    }
    Ok((project, sch_files, merged))
}

pub struct SessionManager {
    compute: Option<Arc<ComputeContext>>,
    pub sessions: HashMap<String, BoardSession>,
    pub workspace_root: Option<PathBuf>,
    pub read_only: bool,
    pub live_sync_addr: Option<String>,
}

impl SessionManager {
    pub fn new(
        workspace_root: Option<PathBuf>,
        read_only: bool,
        live_sync_addr: Option<String>,
    ) -> Self {
        let workspace_root = workspace_root.map(|p| p.canonicalize().unwrap_or(p));
        Self {
            compute: None,
            sessions: HashMap::new(),
            workspace_root,
            read_only,
            live_sync_addr,
        }
    }

    pub fn compute(&mut self) -> Arc<ComputeContext> {
        if let Some(c) = &self.compute {
            return Arc::clone(c);
        }
        let c = Arc::new(ComputeContext::init(ComputeBackendPref::AutoGpuThenCpu));
        self.compute = Some(Arc::clone(&c));
        c
    }

    /// Resolves and validates a user/agent-supplied file path against `--workspace` if configured.
    pub fn validate_path(&self, raw: &str) -> Result<PathBuf, String> {
        let p = PathBuf::from(raw);
        let resolved = if p.is_absolute() {
            p
        } else if let Some(root) = &self.workspace_root {
            root.join(p)
        } else {
            std::env::current_dir()
                .map_err(|e| format!("Failed to resolve cwd: {e}"))?
                .join(p)
        };
        let canon = if resolved.exists() {
            resolved
                .canonicalize()
                .map_err(|e| format!("Cannot canonicalize '{}': {e}", resolved.display()))?
        } else if let Some(parent) = resolved.parent()
            && parent.exists()
        {
            let cp = parent
                .canonicalize()
                .map_err(|e| format!("Cannot canonicalize '{}': {e}", parent.display()))?;
            match resolved.file_name() {
                Some(name) => cp.join(name),
                None => cp,
            }
        } else {
            resolved
        };
        if let Some(root) = &self.workspace_root
            && !canon.starts_with(root)
        {
            return Err(format!(
                "Path '{}' is outside configured workspace root '{}'",
                canon.display(),
                root.display()
            ));
        }
        Ok(canon)
    }

    pub fn load_project(
        &mut self,
        session_id: &str,
        raw_pcb_path: &str,
        auto_schematic: bool,
    ) -> Result<(&BoardSession, usize), String> {
        let pcb_path = self.validate_path(raw_pcb_path)?;
        if !pcb_path.is_file() {
            return Err(format!("PCB file not found: '{}'", pcb_path.display()));
        }
        let cancel = CancellationToken::new();
        let (mut project, sch_files, merged) =
            parse_project_bundle(&pcb_path, auto_schematic, &cancel)?;
        project.source_pcb_path = Some(pcb_path.clone());

        let mut session = BoardSession {
            session_id: session_id.to_string(),
            pcb_path,
            sch_files,
            file_mtimes: HashMap::new(),
            auto_schematic,
            project,
            sim_defaults: SimDefaults::default(),
            vram_budget_pct: 90,
            cached_grid: None,
            last_grid: None,
            last_mna: None,
            last_ir: None,
            last_thermal: None,
            prev_snapshot: None,
            last_snapshot: None,
            baselines: HashMap::new(),
            reload_count: 0,
        };
        session.record_mtimes();
        self.sessions.insert(session_id.to_string(), session);
        Ok((self.sessions.get(session_id).unwrap(), merged))
    }

    pub fn get_mut(&mut self, session_id: &str) -> Result<&mut BoardSession, String> {
        self.sessions.get_mut(session_id).ok_or_else(|| {
            format!("Session '{session_id}' not loaded. Call load_project first.")
        })
    }

    pub fn get_fresh_mut(&mut self, session_id: &str) -> Result<&mut BoardSession, String> {
        let sess = self.get_mut(session_id)?;
        sess.ensure_fresh()?;
        Ok(sess)
    }
}
