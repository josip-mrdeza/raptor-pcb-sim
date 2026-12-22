use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SolverId {
    // Phase 1 (active)
    DcIrDrop,
    #[default]
    ElectroThermalCoupled,
    TransientCircuitMna,
    TransientThermal,
    // Phase 2 (planned slots)
    ElectrostaticsEField,
    ThermoMechanicalStress,
    // Phase 3 (planned slots)
    FullWaveEmFdtd,
    EmRadiationFarField,
}

#[derive(Debug, Clone)]
pub struct SolverMeta {
    pub id: SolverId,
    pub name: &'static str,
    pub phase: u8,
    pub available: bool,
    pub description: &'static str,
    pub time_axis_label: &'static str,
}

pub fn all_solvers() -> &'static [SolverMeta] {
    &[
        SolverMeta {
            id: SolverId::ElectroThermalCoupled,
            name: "Coupled MNA RLC + Electro-Thermal",
            phase: 1,
            available: true,
            description: "Transient f64 MNA RLC circuit solver coupled with 2.5D GPU copper IR drop, Joule heating, and 3D-layered transient thermal diffusion.",
            time_axis_label: "Time [ms / s]",
        },
        SolverMeta {
            id: SolverId::TransientCircuitMna,
            name: "Transient RLC Circuit (MNA Fast)",
            phase: 1,
            available: true,
            description: "Pure-Rust double-precision adaptive BE/Trapezoidal MNA solver extracting R, L, C (+ESR/DCR), diodes, and MOSFETs for instant pin waveforms.",
            time_axis_label: "Time [µs / ms]",
        },
        SolverMeta {
            id: SolverId::DcIrDrop,
            name: "DC IR Drop & Current Hotpaths",
            phase: 1,
            available: true,
            description: "Multi-layer KCL Red-Black SOR solver for voltage drop, current density |J|, and bottleneck hotpath ranking.",
            time_axis_label: "Time [s] (load profile)",
        },
        SolverMeta {
            id: SolverId::TransientThermal,
            name: "Transient Thermal (TDP only)",
            phase: 1,
            available: true,
            description: "Anisotropic Cu/FR-4 transient heat conduction with thermal vias, convection, and Stefan-Boltzmann radiation.",
            time_axis_label: "Time [s]",
        },
        SolverMeta {
            id: SolverId::ElectrostaticsEField,
            name: "Electrostatics / E-Field (Phase 2)",
            phase: 2,
            available: false,
            description: "Planned: 3D Laplace solver for dielectric E-field stress and creepage/clearance checks.",
            time_axis_label: "Steady-state",
        },
        SolverMeta {
            id: SolverId::ThermoMechanicalStress,
            name: "Thermo-Mechanical Stress (Phase 2)",
            phase: 2,
            available: false,
            description: "Planned: Coupled thermal-expansion warpage and von Mises stress FEM.",
            time_axis_label: "Thermal cycle [s]",
        },
        SolverMeta {
            id: SolverId::FullWaveEmFdtd,
            name: "Full-Wave 3D EM (FDTD) (Phase 3)",
            phase: 3,
            available: false,
            description: "Planned: Yee-grid 3D Maxwell solver for high-speed SI/EMI propagation.",
            time_axis_label: "Time [ns]",
        },
        SolverMeta {
            id: SolverId::EmRadiationFarField,
            name: "EM Radiation (Near/Far-Field FFT) (Phase 3)",
            phase: 3,
            available: false,
            description: "Planned: Frequency-domain radiated emission dBµV/m envelope.",
            time_axis_label: "Frequency [MHz]",
        },
    ]
}

impl SolverId {
    pub fn meta(self) -> &'static SolverMeta {
        all_solvers()
            .iter()
            .find(|m| m.id == self)
            .expect("solver metadata always present")
    }
}
