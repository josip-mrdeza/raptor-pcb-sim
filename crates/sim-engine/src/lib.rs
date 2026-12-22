//! Portable GPU (`wgpu` WGSL) + multithreaded Rayon CPU physics engine.
//!
//! Phase 1 active solvers:
//! - 2.5D Multi-Layer DC IR Drop, Voltage Drop, Current Density & Hotpath Solver
//! - Coupled 2.5D/3D Layered Transient Thermal Solver (optional 2-way electro-thermal coupling)

pub mod backend;
pub mod copper_graph;
#[cfg(feature = "cuda")]
pub mod cuda_stub;
mod gpu_raster;
pub mod grid;
pub mod ir_drop;
pub mod mna;
pub mod mna_extract;
pub mod probe_eval;
pub mod registry;
pub mod sparse_lu;
pub mod thermal;

pub use backend::{
    BackendKind, ComputeCapabilities, ComputeContext, VramBudget, WgpuComputeContext,
};
pub use copper_graph::{CopperBranch, CopperMember, CopperNetwork, build_copper_network};
pub use grid::{BoundaryNodeLists, SimGrid, TraceGeometry, ViaLink};
pub use ir_drop::{HotpathReport, IrDropConfig, IrDropResult, solve_ir_drop};
pub use mna::{MnaConfig, MnaResult, solve_transient_mna};
pub use mna_extract::{
    ExtractedCircuit, ExtractedComponent, ExtractedKind, SiUnitKind,
    describe_footprint_electrical_model, extract_circuit_from_project, fmt_si, parse_si_value,
};
pub use probe_eval::evaluate_probes;
pub use registry::{SolverId, SolverMeta, all_solvers};
pub use thermal::{
    SimFrameSnapshot, ThermalConfig, ThermalResult, solve_coupled_thermal,
    solve_coupled_thermal_with_mna,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("simulation cancelled by user")]
    Cancelled,
    #[error("GPU compute backend unavailable: {0}")]
    GpuUnavailable(String),
    #[error("VRAM budget exceeded: estimated {estimated_mb:.1} MB > cap {budget_mb:.1} MB")]
    VramExceeded { estimated_mb: f64, budget_mb: f64 },
    #[error("invalid simulation setup: {0}")]
    InvalidSetup(String),
    #[error("solver numerical divergence: {0}")]
    Diverged(String),
}

impl From<pcb_core::CancelledError> for SimError {
    fn from(_: pcb_core::CancelledError) -> Self {
        SimError::Cancelled
    }
}

#[cfg(test)]
mod tests;
