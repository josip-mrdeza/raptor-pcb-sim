//! Feature-gated native CUDA backend placeholder for Phase 3 (`--features cuda`).
//!
//! When implemented, this module will dynamically load `nvcuda.dll` / `libcuda.so`
//! via `cudarc` and dispatch PTX kernels matching the `wgpu` WGSL and Rayon CPU solvers.

use crate::SimError;

pub fn probe_cuda_device() -> Result<String, SimError> {
    Err(SimError::GpuUnavailable(
        "native CUDA backend is scheduled for Phase 3; use portable wgpu GPU backend".into(),
    ))
}
