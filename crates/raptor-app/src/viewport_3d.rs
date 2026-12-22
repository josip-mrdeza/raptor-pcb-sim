use crate::camera::OrbitCamera;
use bytemuck::{Pod, Zeroable};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use pcb_core::{ElementId, Probe, ProbeScope, UiColorSchema};
use pcb_mesh3d::{AssembledScene, MeshData, Vertex};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const MSAA_SAMPLES: u32 = 4;

/// 3D viewport marker for an active voltage source or current load/source attached to a pad.
#[derive(Debug, Clone)]
pub struct SourceMarker {
    pub pos_mm: [f32; 3],
    pub is_voltage: bool,
    pub is_source: bool,
    pub enabled: bool,
    pub color: [f32; 4],
}

/// Pre-mapped RGBA heatmap image ready to upload cleanly to `Rgba8Unorm` texture.
#[derive(Debug, Clone)]
pub struct HeatmapOverlay {
    /// Monotonic version tag so `ViewportGpuState` only uploads to VRAM when the overlay actually changes.
    pub version: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub min_xy: [f32; 2],
    pub max_xy: [f32; 2],
    pub z_mm: f32,
    pub alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PbrUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    light_dir: [f32; 4],
    bg_top: [f32; 4],
    bg_bottom: [f32; 4],
    model: [[f32; 4]; 4],
    tint: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HmVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HmUniform {
    view_proj: [[f32; 4]; 4],
    alpha: f32,
    _pad: [f32; 3],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

struct DrawItem {
    mesh_vb: wgpu::Buffer,
    mesh_ib: wgpu::Buffer,
    index_count: u32,
    _uniform_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    transparent: bool,
}

struct UploadedLayerMesh {
    layer_name: String,
    is_substrate: bool,
    zone_id: Option<u32>,
    net_id: Option<u32>,
    mesh: GpuMesh,
}

pub struct ViewportGpuState {
    target_format: wgpu::TextureFormat,
    pbr_pipeline: wgpu::RenderPipeline,
    pbr_trans_pipeline: wgpu::RenderPipeline,
    pbr_bgl: wgpu::BindGroupLayout,
    hm_pipeline: wgpu::RenderPipeline,
    hm_bgl: wgpu::BindGroupLayout,
    hm_sampler: wgpu::Sampler,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,

    offscreen_size: [u32; 2],
    msaa_color_view: Option<wgpu::TextureView>,
    color_view: Option<wgpu::TextureView>,
    depth_view: Option<wgpu::TextureView>,
    blit_bg: Option<wgpu::BindGroup>,

    scene_version: u64,
    layer_meshes: Vec<UploadedLayerMesh>,
    comp_meshes: Vec<GpuMesh>,
    /// Cached `(heatmap_version, texture_view, quad_vb)` so static heatmaps aren't re-uploaded every frame.
    hm_cache: Option<(u64, wgpu::TextureView, wgpu::Buffer)>,
}

impl ViewportGpuState {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pcb_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pcb_pbr.wgsl").into()),
        });
        let pbr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pcb_pbr_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pbr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pcb_pbr_pl"),
            bind_group_layouts: &[Some(&pbr_bgl)],
            immediate_size: 0,
        });

        let v_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4];
        let v_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &v_attrs,
        };

        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let mk_pbr = |label: &str, blend: wgpu::BlendState, depth_write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pbr_pl),
                vertex: wgpu::VertexState {
                    module: &pbr_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(v_layout.clone())],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &pbr_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview_mask: None,
                cache: None,
            })
        };

        let pbr_pipeline = mk_pbr("pcb_pbr_opaque", wgpu::BlendState::REPLACE, true);
        let pbr_trans_pipeline = mk_pbr("pcb_pbr_trans", wgpu::BlendState::ALPHA_BLENDING, false);

        // Heatmap overlay pipeline
        let hm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("heatmap_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/heatmap.wgsl").into()),
        });
        let hm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hm_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let hm_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hm_pl"),
            bind_group_layouts: &[Some(&hm_bgl)],
            immediate_size: 0,
        });
        let hm_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2];
        let hm_v_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HmVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &hm_attrs,
        };
        let hm_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hm_pipeline"),
            layout: Some(&hm_pl),
            vertex: wgpu::VertexState {
                module: &hm_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(hm_v_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hm_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            multiview_mask: None,
            cache: None,
        });
        let hm_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hm_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // Blit pipeline to composite resolved offscreen 3D render into egui's RenderPass
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_pl"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            target_format,
            pbr_pipeline,
            pbr_trans_pipeline,
            pbr_bgl,
            hm_pipeline,
            hm_bgl,
            hm_sampler,
            blit_pipeline,
            blit_bgl,
            blit_sampler,
            offscreen_size: [0, 0],
            msaa_color_view: None,
            color_view: None,
            depth_view: None,
            blit_bg: None,
            scene_version: 0,
            layer_meshes: Vec::new(),
            comp_meshes: Vec::new(),
            hm_cache: None,
        }
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let w = w.max(64);
        let h = h.max(64);
        if self.offscreen_size == [w, h] && self.color_view.is_some() {
            return;
        }
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let msaa_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_msaa_color"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_color_view = msaa_color_tex.create_view(&Default::default());

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_color"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_depth"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        self.offscreen_size = [w, h];
        self.msaa_color_view = Some(msaa_color_view);
        self.color_view = Some(color_view);
        self.depth_view = Some(depth_view);
        self.blit_bg = Some(blit_bg);
    }

    fn upload_scene_if_needed(
        &mut self,
        device: &wgpu::Device,
        scene: &AssembledScene,
        version: u64,
    ) {
        if self.scene_version == version {
            return;
        }
        self.layer_meshes.clear();
        for lm in &scene.layer_meshes {
            if lm.mesh.is_empty() {
                continue;
            }
            self.layer_meshes.push(UploadedLayerMesh {
                layer_name: lm.layer_name.clone(),
                is_substrate: lm.is_substrate,
                zone_id: lm.zone_id,
                net_id: lm.net_id,
                mesh: upload_mesh(device, &lm.mesh),
            });
        }
        self.comp_meshes = scene
            .component_meshes
            .iter()
            .map(|m| upload_mesh(device, m))
            .collect();
        self.scene_version = version;
    }
}

fn upload_mesh(device: &wgpu::Device, mesh: &MeshData) -> GpuMesh {
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_vb"),
        contents: bytemuck::cast_slice(&mesh.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_ib"),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vb,
        ib,
        index_count: mesh.indices.len() as u32,
    }
}

/// Custom `egui_wgpu` paint callback rendering the full 3D PCB into a 4x MSAA Z-buffered texture.
pub struct PcbViewportCallback {
    pub scene: Arc<AssembledScene>,
    pub scene_version: u64,
    pub viewport_px: [u32; 2],
    pub camera: OrbitCamera,
    pub colors: UiColorSchema,
    pub hidden_layers: HashSet<String>,
    pub hidden_zones: HashSet<u32>,
    pub show_components: bool,
    pub show_probes: bool,
    pub show_source_markers: bool,
    pub ghost_mode: bool,
    pub ghost_opacity: f32,
    pub selected: Option<ElementId>,
    /// Power-rail / net highlights: `net_id -> vivid RGBA highlight color`.
    pub highlighted_nets: HashMap<u32, [f32; 4]>,
    pub probes: Vec<Probe>,
    pub source_markers: Vec<SourceMarker>,
    pub heatmap: Option<Arc<HeatmapOverlay>>,
}

impl CallbackTrait for PcbViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(state) = callback_resources.get_mut::<ViewportGpuState>() else {
            return Vec::new();
        };

        let w = self.viewport_px[0].max(64);
        let h = self.viewport_px[1].max(64);
        state.ensure_offscreen(device, w, h);
        state.upload_scene_if_needed(device, &self.scene, self.scene_version);

        let aspect = state.offscreen_size[0] as f32 / state.offscreen_size[1].max(1) as f32;
        let vp = self.camera.view_proj(aspect);
        let eye = self.camera.eye();
        let bg_bot = self.colors.viewport_bg_bottom.to_rgba_f32();
        let bg_top = self.colors.viewport_bg_top.to_rgba_f32();
        let accent = self.colors.accent_primary.to_rgba_f32();

        let ghost_desat: f32 = if self.ghost_mode { 0.72 } else { 0.0 };
        let ghost_alpha = if self.ghost_mode {
            self.ghost_opacity.clamp(0.12, 1.0)
        } else {
            1.0
        };

        let mut draws: Vec<DrawItem> = Vec::new();
        let mk_draw = |vb: &wgpu::Buffer,
                       ib: &wgpu::Buffer,
                       index_count: u32,
                       model: Mat4,
                       tint: [f32; 4],
                       desat: f32,
                       alpha_mul: f32,
                       unlit: bool,
                       highlight_mix: f32,
                       force_transparent: bool| {
            let uni = PbrUniform {
                view_proj: vp.to_cols_array_2d(),
                eye_pos: [eye.x, eye.y, eye.z, 1.0],
                light_dir: [0.45, 0.35, 0.85, 0.0],
                bg_top,
                bg_bottom: bg_bot,
                model: model.to_cols_array_2d(),
                tint,
                params: [desat, alpha_mul, if unlit { 1.0 } else { 0.0 }, highlight_mix],
            };
            let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("draw_u"),
                contents: bytemuck::bytes_of(&uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("draw_bg"),
                layout: &state.pbr_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ub.as_entire_binding(),
                }],
            });
            DrawItem {
                mesh_vb: vb.clone(),
                mesh_ib: ib.clone(),
                index_count,
                _uniform_buf: ub,
                bg,
                transparent: force_transparent || alpha_mul < 0.99 || tint[3] < 0.99,
            }
        };

        // Layer & per-zone copper pour meshes
        for lm in &state.layer_meshes {
            if self.hidden_layers.contains(&lm.layer_name) {
                continue;
            }
            if let Some(zid) = lm.zone_id
                && self.hidden_zones.contains(&zid)
            {
                continue;
            }
            let is_zone_sel = lm.zone_id.is_some()
                && self.selected == lm.zone_id.map(ElementId::Zone);
            let is_sub_sel = lm.is_substrate && self.selected == Some(ElementId::BoardSubstrate);
            let net_hl = lm.net_id.and_then(|nid| self.highlighted_nets.get(&nid).copied());

            if is_zone_sel {
                draws.push(mk_draw(
                    &lm.mesh.vb,
                    &lm.mesh.ib,
                    lm.mesh.index_count,
                    Mat4::IDENTITY,
                    [accent[0], accent[1], accent[2], 1.0],
                    0.0,
                    1.0,
                    false,
                    0.55,
                    false,
                ));
                if self.heatmap.is_some() {
                    let z_lift = if lm.layer_name == "B.Cu" {
                        -0.028
                    } else if lm.layer_name == "F.Cu" {
                        0.028
                    } else {
                        0.012
                    };
                    draws.push(mk_draw(
                        &lm.mesh.vb,
                        &lm.mesh.ib,
                        lm.mesh.index_count,
                        Mat4::from_translation(Vec3::new(0.0, 0.0, z_lift)),
                        [accent[0], accent[1], accent[2], 0.14],
                        0.0,
                        1.0,
                        true,
                        1.0,
                        true,
                    ));
                }
            } else if let Some(hl_col) = net_hl {
                // Vivid per-net / power-rail highlight on traces, pads, vias, and pours
                let mix = if lm.zone_id.is_some() { 0.62 } else { 0.80 };
                draws.push(mk_draw(
                    &lm.mesh.vb,
                    &lm.mesh.ib,
                    lm.mesh.index_count,
                    Mat4::IDENTITY,
                    [hl_col[0], hl_col[1], hl_col[2], 1.0],
                    0.0,
                    1.0,
                    false,
                    mix,
                    false,
                ));
                if self.heatmap.is_some() {
                    let z_lift = if lm.layer_name == "B.Cu" {
                        -0.026
                    } else if lm.layer_name == "F.Cu" {
                        0.026
                    } else {
                        0.014
                    };
                    let overlay_a = if lm.zone_id.is_some() { 0.18 } else { 0.55 };
                    draws.push(mk_draw(
                        &lm.mesh.vb,
                        &lm.mesh.ib,
                        lm.mesh.index_count,
                        Mat4::from_translation(Vec3::new(0.0, 0.0, z_lift)),
                        [hl_col[0], hl_col[1], hl_col[2], overlay_a],
                        0.0,
                        1.0,
                        true,
                        1.0,
                        true,
                    ));
                }
            } else if is_sub_sel {
                draws.push(mk_draw(
                    &lm.mesh.vb,
                    &lm.mesh.ib,
                    lm.mesh.index_count,
                    Mat4::IDENTITY,
                    [accent[0], accent[1], accent[2], 1.0],
                    0.0,
                    1.0,
                    false,
                    0.18,
                    false,
                ));
            } else {
                let rail_dim = !self.highlighted_nets.is_empty() && !lm.is_substrate;
                let desat = if rail_dim {
                    ghost_desat.max(0.55)
                } else {
                    ghost_desat
                };
                let alpha = if lm.is_substrate && self.ghost_mode {
                    ghost_alpha * 0.85
                } else if self.ghost_mode {
                    ghost_alpha
                } else {
                    1.0
                };
                draws.push(mk_draw(
                    &lm.mesh.vb,
                    &lm.mesh.ib,
                    lm.mesh.index_count,
                    Mat4::IDENTITY,
                    [1.0, 1.0, 1.0, 1.0],
                    desat,
                    alpha,
                    false,
                    0.0,
                    false,
                ));
            }
        }

        // Instanced 3D components (real KiCad VRML models or IPC fallback)
        if self.show_components {
            for inst in &self.scene.instances {
                if self.hidden_layers.contains(&inst.layer_name) {
                    continue;
                }
                let Some(gm) = state.comp_meshes.get(inst.mesh_idx) else {
                    continue;
                };
                let is_sel = self.selected == Some(inst.element_id);
                if is_sel {
                    draws.push(mk_draw(
                        &gm.vb,
                        &gm.ib,
                        gm.index_count,
                        inst.transform,
                        [accent[0], accent[1], accent[2], 1.0],
                        0.0,
                        1.0,
                        false,
                        0.45,
                        false,
                    ));
                } else {
                    draws.push(mk_draw(
                        &gm.vb,
                        &gm.ib,
                        gm.index_count,
                        inst.transform,
                        inst.tint,
                        ghost_desat,
                        ghost_alpha,
                        false,
                        0.0,
                        false,
                    ));
                }
            }
        }

        // Translucent overlay meshes: selection highlight, probe rings, source markers, axes
        struct TempDraw {
            mesh: GpuMesh,
            xform: Mat4,
            tint: [f32; 4],
            alpha: f32,
            unlit: bool,
            force_transparent: bool,
        }
        let mut temp_meshes: Vec<TempDraw> = Vec::new();
        if let Some(sel_id) = self.selected
            && matches!(
                sel_id,
                ElementId::Pad(_) | ElementId::Segment(_) | ElementId::Arc(_) | ElementId::Via(_)
            )
            && let Some((_, mn, mx)) = self.scene.element_bounds.iter().find(|(id, _, _)| *id == sel_id)
        {
            let mut m = MeshData::default();
            let pad = 0.08f32;
            m.push_box(
                [mn[0] - pad, mn[1] - pad, mn[2] - pad],
                [mx[0] + pad, mx[1] + pad, mx[2] + pad],
                [accent[0], accent[1], accent[2], 0.26],
            );
            temp_meshes.push(TempDraw {
                mesh: upload_mesh(device, &m),
                xform: Mat4::IDENTITY,
                tint: [1.0; 4],
                alpha: 1.0,
                unlit: true,
                force_transparent: true,
            });
        }

        // Probes rendered as crisp thin annular rings + faint center fill + tall slender beacon pin
        if self.show_probes {
            for probe in &self.probes {
                if !probe.enabled {
                    continue;
                }
                let pc = probe.color.to_rgba_f32();
                let is_sel = self.selected == Some(ElementId::Probe(probe.id));
                let mut m = MeshData::default();
                let [px, py, pz] = probe.position_mm;
                let r = probe.radius_mm.max(0.4);
                let ring_col = [pc[0], pc[1], pc[2], if is_sel { 0.92 } else { 0.78 }];
                let fill_col = [pc[0], pc[1], pc[2], if is_sel { 0.20 } else { 0.10 }];
                let pin_col = [pc[0], pc[1], pc[2], 0.95];
                match probe.scope {
                    ProbeScope::LayerDisk { .. } => {
                        let z_ring = pz + 0.06;
                        m.push_annular_ring(px, py, z_ring, z_ring + 0.10, r * 0.86, r, 36, ring_col);
                        m.push_cylinder(px, py, z_ring - 0.008, z_ring + 0.008, r * 0.85, 32, fill_col);
                        m.push_cylinder(px, py, z_ring, z_ring + 3.6, (r * 0.07).clamp(0.10, 0.24), 12, pin_col);
                    }
                    ProbeScope::Sphere3D => {
                        m.push_annular_ring(px, py, pz - 0.08, pz + 0.08, r * 0.88, r, 36, ring_col);
                        m.push_annular_ring(px, py, pz - r * 0.45, pz - r * 0.35, r * 0.72, r * 0.82, 32, fill_col);
                        m.push_annular_ring(px, py, pz + r * 0.35, pz + r * 0.45, r * 0.72, r * 0.82, 32, fill_col);
                        m.push_cylinder(px, py, pz - 0.3, pz + 3.8, (r * 0.07).clamp(0.10, 0.24), 12, pin_col);
                    }
                }
                temp_meshes.push(TempDraw {
                    mesh: upload_mesh(device, &m),
                    xform: Mat4::IDENTITY,
                    tint: [1.0; 4],
                    alpha: 1.0,
                    unlit: true,
                    force_transparent: true,
                });
            }
        }

        // Source / Load terminal markers attached to connector pads
        if self.show_source_markers {
            for sm in &self.source_markers {
                if !sm.enabled {
                    continue;
                }
                let mut m = MeshData::default();
                let [px, py, pz] = sm.pos_mm;
                let col = sm.color;
                let ring_col = [col[0], col[1], col[2], 0.90];
                let z_base = pz + 0.07;
                if sm.is_voltage {
                    m.push_annular_ring(px, py, z_base, z_base + 0.14, 1.05, 1.45, 24, ring_col);
                    m.push_cylinder(px, py, z_base, z_base + 2.8, 0.14, 12, ring_col);
                } else {
                    // Current source/load marker: distinct outer collar
                    m.push_annular_ring(px, py, z_base, z_base + 0.14, 1.35, 1.75, 24, ring_col);
                    let cap_z = if sm.is_source { z_base + 2.2 } else { z_base + 1.1 };
                    m.push_cylinder(px, py, z_base, cap_z, 0.13, 12, ring_col);
                    m.push_cylinder(px, py, cap_z, cap_z + 0.45, 0.38, 16, ring_col);
                }
                temp_meshes.push(TempDraw {
                    mesh: upload_mesh(device, &m),
                    xform: Mat4::IDENTITY,
                    tint: [1.0; 4],
                    alpha: 1.0,
                    unlit: true,
                    force_transparent: true,
                });
            }
        }

        // Reference coordinate axes at board origin
        {
            let mut axes = MeshData::default();
            let o = Vec3::new(self.scene.board_min_mm[0] - 2.0, self.scene.board_min_mm[1] - 2.0, 0.1);
            axes.push_box([o.x, o.y - 0.12, o.z], [o.x + 8.0, o.y + 0.12, o.z + 0.2], [0.95, 0.3, 0.3, 1.0]);
            axes.push_box([o.x - 0.12, o.y, o.z], [o.x + 0.12, o.y + 8.0, o.z + 0.2], [0.3, 0.9, 0.45, 1.0]);
            axes.push_box([o.x - 0.12, o.y - 0.12, o.z], [o.x + 0.12, o.y + 0.12, o.z + 8.0], [0.35, 0.58, 0.98, 1.0]);
            temp_meshes.push(TempDraw {
                mesh: upload_mesh(device, &axes),
                xform: Mat4::IDENTITY,
                tint: [1.0; 4],
                alpha: 1.0,
                unlit: true,
                force_transparent: false,
            });
        }

        for td in &temp_meshes {
            draws.push(mk_draw(
                &td.mesh.vb,
                &td.mesh.ib,
                td.mesh.index_count,
                td.xform,
                td.tint,
                0.0,
                td.alpha,
                td.unlit,
                0.0,
                td.force_transparent,
            ));
        }

        // Optional heatmap quad: reuse GPU texture & quad VB whenever `hm.version` is unchanged.
        let hm_draw = if let Some(hm) = self.heatmap.as_ref() {
            let needs_upload = state
                .hm_cache
                .as_ref()
                .is_none_or(|(ver, _, _)| *ver != hm.version);
            if needs_upload {
                let tex = device.create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("hm_tex"),
                        size: wgpu::Extent3d {
                            width: hm.width.max(1),
                            height: hm.height.max(1),
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &hm.rgba,
                );
                let tv = tex.create_view(&Default::default());
                let [x0, y0] = hm.min_xy;
                let [x1, y1] = hm.max_xy;
                let z = hm.z_mm;
                let verts = [
                    HmVertex { pos: [x0, y0, z], uv: [0.0, 0.0] },
                    HmVertex { pos: [x1, y0, z], uv: [1.0, 0.0] },
                    HmVertex { pos: [x1, y1, z], uv: [1.0, 1.0] },
                    HmVertex { pos: [x0, y0, z], uv: [0.0, 0.0] },
                    HmVertex { pos: [x1, y1, z], uv: [1.0, 1.0] },
                    HmVertex { pos: [x0, y1, z], uv: [0.0, 1.0] },
                ];
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hm_vb"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                state.hm_cache = Some((hm.version, tv, vb));
            }
            let (_, tv, vb) = state.hm_cache.as_ref().unwrap();
            let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("hm_u"),
                contents: bytemuck::bytes_of(&HmUniform {
                    view_proj: vp.to_cols_array_2d(),
                    alpha: hm.alpha,
                    _pad: [0.0; 3],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hm_bg"),
                layout: &state.hm_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tv) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&state.hm_sampler) },
                ],
            });
            Some((vb.clone(), bg, ub))
        } else {
            state.hm_cache = None;
            None
        };

        // Execute offscreen 4x MSAA Z-buffered 3D render pass, resolving into color_view
        let msaa_view = state.msaa_color_view.as_ref().unwrap();
        let resolve_view = state.color_view.as_ref().unwrap();
        let depth_view = state.depth_view.as_ref().unwrap();
        {
            let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raptor_3d_offscreen"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: msaa_view,
                    depth_slice: None,
                    resolve_target: Some(resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg_bot[0] as f64,
                            g: bg_bot[1] as f64,
                            b: bg_bot[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. Opaque pass
            rpass.set_pipeline(&state.pbr_pipeline);
            for d in &draws {
                if !d.transparent {
                    rpass.set_bind_group(0, &d.bg, &[]);
                    rpass.set_vertex_buffer(0, d.mesh_vb.slice(..));
                    rpass.set_index_buffer(d.mesh_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..d.index_count, 0, 0..1);
                }
            }

            // 2. Heatmap overlay quad
            if let Some((vb, bg, _)) = &hm_draw {
                rpass.set_pipeline(&state.hm_pipeline);
                rpass.set_bind_group(0, bg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.draw(0..6, 0..1);
            }

            // 3. Transparent pass (ghosted board, selection box, probe rings, source markers)
            rpass.set_pipeline(&state.pbr_trans_pipeline);
            for d in &draws {
                if d.transparent {
                    rpass.set_bind_group(0, &d.bg, &[]);
                    rpass.set_vertex_buffer(0, d.mesh_vb.slice(..));
                    rpass.set_index_buffer(d.mesh_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..d.index_count, 0, 0..1);
                }
            }
        }
        let _ = draws;
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(state) = callback_resources.get::<ViewportGpuState>() else {
            return;
        };
        let Some(blit_bg) = &state.blit_bg else {
            return;
        };
        render_pass.set_pipeline(&state.blit_pipeline);
        render_pass.set_bind_group(0, blit_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
