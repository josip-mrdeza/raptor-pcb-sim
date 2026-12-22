use crate::SimError;
use pcb_core::ComputeBackendPref;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    WgpuGpu,
    CpuRayon,
    #[cfg(feature = "cuda")]
    CudaNative,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            BackendKind::WgpuGpu => "GPU (wgpu WGSL)",
            BackendKind::CpuRayon => "CPU (Rayon)",
            #[cfg(feature = "cuda")]
            BackendKind::CudaNative => "CUDA Native",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ComputeCapabilities {
    pub kind: BackendKind,
    pub device_name: String,
    pub backend_api: String,
    pub total_vram_bytes: u64,
    pub max_storage_buffer_bytes: u64,
    pub cpu_threads: usize,
}

/// Estimates solver memory usage against the configured VRAM budget (default 70% cap).
#[derive(Debug, Clone, Copy)]
pub struct VramBudget {
    pub budget_bytes: u64,
}

impl VramBudget {
    pub fn from_capabilities(caps: &ComputeCapabilities, vram_budget_pct: u32) -> Self {
        let pct = vram_budget_pct.clamp(10, 90) as u64;
        let budget_bytes = if caps.kind == BackendKind::CpuRayon {
            // CPU fallback uses generous system RAM budget (2 GB default guard).
            2u64 * 1024 * 1024 * 1024
        } else {
            caps.total_vram_bytes.saturating_mul(pct) / 100
        };
        Self { budget_bytes }
    }

    /// Rough byte estimate for 2.5D multi-layer IR + Thermal solver storage buffers.
    pub fn estimate_bytes(nx: usize, ny: usize, layers: usize) -> u64 {
        let cells = (nx as u64).saturating_mul(ny as u64).saturating_mul(layers as u64);
        // ~14 float/u32 arrays per cell (voltage, temp ping-pong, mask, conductivity, thickness, power, j, etc.)
        cells.saturating_mul(14 * 4)
    }

    pub fn check(&self, nx: usize, ny: usize, layers: usize) -> Result<u64, SimError> {
        let est = Self::estimate_bytes(nx, ny, layers);
        if est > self.budget_bytes {
            Err(SimError::VramExceeded {
                estimated_mb: est as f64 / (1024.0 * 1024.0),
                budget_mb: self.budget_bytes as f64 / (1024.0 * 1024.0),
            })
        } else {
            Ok(est)
        }
    }
}

/// Headless `wgpu` compute device/queue usable from background worker threads.
pub struct WgpuComputeContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    shader_cache: Mutex<HashMap<&'static str, wgpu::ShaderModule>>,
}

impl WgpuComputeContext {
    pub fn try_init() -> Result<Self, SimError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| SimError::GpuUnavailable(format!("no GPU compute adapter: {e}")))?;

        let adapter_info = adapter.get_info();
        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            return Err(SimError::GpuUnavailable(
                "only software CPU adapter detected; using Rayon CPU backend".into(),
            ));
        }

        let adapter_limits = adapter.limits();
        let requested = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(512 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(512 * 1024 * 1024),
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage
                .max(8),
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16384),
            ..Default::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("raptor-sim-compute"),
            required_features: wgpu::Features::empty(),
            required_limits: requested,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| SimError::GpuUnavailable(format!("request_device failed: {e}")))?;

        let limits = device.limits();
        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info,
            limits,
            shader_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Returns a cached compiled WGSL `ShaderModule` for `label`, compiling it only once per device.
    pub fn cached_shader(&self, label: &'static str, source: &str) -> wgpu::ShaderModule {
        if let Ok(guard) = self.shader_cache.lock()
            && let Some(m) = guard.get(label)
        {
            return m.clone();
        }
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        if let Ok(mut guard) = self.shader_cache.lock() {
            guard.insert(label, module.clone());
        }
        module
    }

    pub fn capabilities(&self) -> ComputeCapabilities {
        // wgpu does not always expose exact dedicated VRAM size cross-platform;
        // use conservative 4 GB estimate for discrete GPUs and 1 GB for integrated.
        let est_vram = match self.adapter_info.device_type {
            wgpu::DeviceType::DiscreteGpu => 4u64 * 1024 * 1024 * 1024,
            wgpu::DeviceType::IntegratedGpu => 1536u64 * 1024 * 1024,
            _ => 1024u64 * 1024 * 1024,
        };
        ComputeCapabilities {
            kind: BackendKind::WgpuGpu,
            device_name: self.adapter_info.name.clone(),
            backend_api: format!("{:?}", self.adapter_info.backend),
            total_vram_bytes: est_vram,
            max_storage_buffer_bytes: self.limits.max_storage_buffer_binding_size,
            cpu_threads: rayon::current_num_threads(),
        }
    }
}

/// Active simulation execution context wrapping either a portable `wgpu` GPU or Rayon CPU fallback.
pub struct ComputeContext {
    pub capabilities: ComputeCapabilities,
    pub gpu: Option<Arc<WgpuComputeContext>>,
}

impl ComputeContext {
    pub fn init(pref: ComputeBackendPref) -> Self {
        match pref {
            ComputeBackendPref::ForceCpuRayon => Self::cpu_only(),
            ComputeBackendPref::AutoGpuThenCpu => match WgpuComputeContext::try_init() {
                Ok(ctx) => {
                    let caps = ctx.capabilities();
                    tracing::info!(
                        "Initialized GPU compute backend: {} ({:?})",
                        caps.device_name,
                        caps.backend_api
                    );
                    Self {
                        capabilities: caps,
                        gpu: Some(Arc::new(ctx)),
                    }
                }
                Err(err) => {
                    tracing::warn!("Falling back to Rayon CPU backend: {err}");
                    Self::cpu_only()
                }
            },
            ComputeBackendPref::ForceGpuWgpu => match WgpuComputeContext::try_init() {
                Ok(ctx) => {
                    let caps = ctx.capabilities();
                    Self {
                        capabilities: caps,
                        gpu: Some(Arc::new(ctx)),
                    }
                }
                Err(err) => {
                    tracing::warn!("ForceGpuWgpu requested but unavailable ({err}); using CPU fallback");
                    Self::cpu_only()
                }
            },
        }
    }

    pub fn cpu_only() -> Self {
        Self {
            capabilities: ComputeCapabilities {
                kind: BackendKind::CpuRayon,
                device_name: format!("CPU ({} threads)", rayon::current_num_threads()),
                backend_api: "Rayon".to_string(),
                total_vram_bytes: 0,
                max_storage_buffer_bytes: u64::MAX,
                cpu_threads: rayon::current_num_threads(),
            },
            gpu: None,
        }
    }

    pub fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn short_badge(&self) -> String {
        match self.capabilities.kind {
            BackendKind::WgpuGpu => {
                let short = self
                    .capabilities
                    .device_name
                    .replace("NVIDIA GeForce ", "")
                    .replace(" Laptop GPU", "");
                format!("GPU: {short} (wgpu)")
            }
            BackendKind::CpuRayon => format!("CPU ({}t Rayon)", self.capabilities.cpu_threads),
            #[cfg(feature = "cuda")]
            BackendKind::CudaNative => format!("CUDA: {}", self.capabilities.device_name),
        }
    }
}
