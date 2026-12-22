use crate::camera::OrbitCamera;
use bytemuck::{Pod, Zeroable};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use glam::{Mat4, Vec3};
use pcb_core::{ElementId, Probe, ProbeScope, UiColorSchema};
use pcb_mesh3d::{AssembledScene, MeshData, Vertex};
use std::collections::HashSet;
use std::sync::Arc;
use wgpu::util::DeviceExt;

/// Pre-mapped RGBA heatmap image ready to upload cleanly to `Rgba8Unorm` texture.
#[derive(Debug, Clone)]
pub struct HeatmapOverlay {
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
    color_view: Option<wgpu::TextureView>,
    depth_view: Option<wgpu::TextureView>,
    blit_bg: Option<wgpu::BindGroup>,

    scene_version: u64,
    layer_meshes: Vec<(String, bool, bool, GpuMesh)>,
    comp_meshes: Vec<GpuMesh>,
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
                multisample: Default::default(),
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
            multisample: Default::default(),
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

        // Blit pipeline to composite offscreen 3D render into egui's RenderPass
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
            color_view: None,
            depth_view: None,
            blit_bg: None,
            scene_version: 0,
            layer_meshes: Vec::new(),
            comp_meshes: Vec::new(),
        }
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let w = w.max(64);
        let h = h.max(64);
        if self.offscreen_size == [w, h] && self.color_view.is_some() {
            return;
        }
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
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
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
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
            self.layer_meshes.push((
                lm.layer_name.clone(),
                lm.is_substrate,
                lm.is_copper,
                upload_mesh(device, &lm.mesh),
            ));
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

/// Custom `egui_wgpu` paint callback rendering the full 3D PCB into an offscreen Z-buffered texture.
pub struct PcbViewportCallback {
    pub scene: Arc<AssembledScene>,
    pub scene_version: u64,
    pub viewport_px: [u32; 2],
    pub camera: OrbitCamera,
    pub colors: UiColorSchema,
    pub hidden_layers: HashSet<String>,
    pub show_components: bool,
    pub show_probes: bool,
    pub ghost_mode: bool,
    pub ghost_opacity: f32,
    pub selected: Option<ElementId>,
    pub probes: Vec<Probe>,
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

        let ghost_desat = if self.ghost_mode { 0.72 } else { 0.0 };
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
                       unlit: bool| {
            let uni = PbrUniform {
                view_proj: vp.to_cols_array_2d(),
                eye_pos: [eye.x, eye.y, eye.z, 1.0],
                light_dir: [0.45, 0.35, 0.85, 0.0],
                bg_top,
                bg_bottom: bg_bot,
                model: model.to_cols_array_2d(),
                tint,
                params: [desat, alpha_mul, if unlit { 1.0 } else { 0.0 }, 0.0],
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
                transparent: alpha_mul < 0.99 || tint[3] < 0.99,
            }
        };

        // Layer meshes
        for (lname, is_sub, _is_cu, gpu_m) in &state.layer_meshes {
            if self.hidden_layers.contains(lname) {
                continue;
            }
            let alpha = if *is_sub && self.ghost_mode {
                ghost_alpha * 0.85
            } else if self.ghost_mode {
                ghost_alpha
            } else {
                1.0
            };
            draws.push(mk_draw(
                &gpu_m.vb,
                &gpu_m.ib,
                gpu_m.index_count,
                Mat4::IDENTITY,
                [1.0, 1.0, 1.0, 1.0],
                ghost_desat,
                alpha,
                false,
            ));
        }

        // Instanced 3D components
        if self.show_components {
            for inst in &self.scene.instances {
                if self.hidden_layers.contains(&inst.layer_name) {
                    continue;
                }
                let Some(gm) = state.comp_meshes.get(inst.mesh_idx) else {
                    continue;
                };
                let is_sel = self.selected == Some(inst.element_id);
                let tint = if is_sel {
                    [
                        inst.tint[0] * 0.45 + accent[0] * 0.75,
                        inst.tint[1] * 0.45 + accent[1] * 0.75,
                        inst.tint[2] * 0.45 + accent[2] * 0.75,
                        1.0,
                    ]
                } else {
                    inst.tint
                };
                draws.push(mk_draw(
                    &gm.vb,
                    &gm.ib,
                    gm.index_count,
                    inst.transform,
                    tint,
                    if is_sel { 0.0 } else { ghost_desat },
                    if is_sel { 1.0 } else { ghost_alpha },
                    false,
                ));
            }
        }

        // Selection highlight translucent bounding box
        let mut temp_meshes: Vec<(GpuMesh, Mat4, [f32; 4], f32, bool)> = Vec::new();
        if let Some(sel_id) = self.selected
            && let Some((_, mn, mx)) = self.scene.element_bounds.iter().find(|(id, _, _)| *id == sel_id)
        {
            let mut m = MeshData::default();
            let pad = 0.25f32;
            m.push_box(
                [mn[0] - pad, mn[1] - pad, mn[2] - pad],
                [mx[0] + pad, mx[1] + pad, mx[2] + pad],
                [accent[0], accent[1], accent[2], 0.32],
            );
            temp_meshes.push((upload_mesh(device, &m), Mat4::IDENTITY, [1.0; 4], 1.0, true));
        }

        // Translucent 3D probe disks/spheres showing exact capture radius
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
                let fill = [pc[0], pc[1], pc[2], if is_sel { 0.42 } else { 0.26 }];
                let core = [pc[0], pc[1], pc[2], 0.92];
                match probe.scope {
                    ProbeScope::LayerDisk { .. } => {
                        m.push_cylinder(px, py, pz + 0.04, pz + 0.32, r, 28, fill);
                        m.push_cylinder(px, py, pz + 0.04, pz + 1.8, (r * 0.14).clamp(0.18, 0.55), 14, core);
                    }
                    ProbeScope::Sphere3D => {
                        m.push_cylinder(px, py, pz - r * 0.5, pz + r * 0.5, r, 28, fill);
                        m.push_cylinder(px, py, pz - r * 0.75, pz + r * 0.75, r * 0.65, 24, fill);
                        m.push_cylinder(px, py, pz - 0.5, pz + 2.2, (r * 0.14).clamp(0.18, 0.55), 14, core);
                    }
                }
                temp_meshes.push((upload_mesh(device, &m), Mat4::IDENTITY, [1.0; 4], 1.0, true));
            }
        }

        // Subtle reference coordinate axes at board origin
        {
            let mut axes = MeshData::default();
            let o = Vec3::new(self.scene.board_min_mm[0] - 2.0, self.scene.board_min_mm[1] - 2.0, 0.1);
            axes.push_box([o.x, o.y - 0.12, o.z], [o.x + 8.0, o.y + 0.12, o.z + 0.2], [0.95, 0.3, 0.3, 0.9]);
            axes.push_box([o.x - 0.12, o.y, o.z], [o.x + 0.12, o.y + 8.0, o.z + 0.2], [0.3, 0.9, 0.45, 0.9]);
            axes.push_box([o.x - 0.12, o.y - 0.12, o.z], [o.x + 0.12, o.y + 0.12, o.z + 8.0], [0.35, 0.58, 0.98, 0.9]);
            temp_meshes.push((upload_mesh(device, &axes), Mat4::IDENTITY, [1.0; 4], 1.0, true));
        }

        for (gm, xform, tint, alpha, unlit) in &temp_meshes {
            draws.push(mk_draw(&gm.vb, &gm.ib, gm.index_count, *xform, *tint, 0.0, *alpha, *unlit));
        }

        // Optional heatmap quad
        let hm_draw = self.heatmap.as_ref().map(|hm| {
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
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tv) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&state.hm_sampler) },
                ],
            });
            let [x0, y0] = hm.min_xy;
            let [x1, y1] = hm.max_xy;
            let z = hm.z_mm + 0.08;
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
            (vb, bg, ub)
        });

        // Execute offscreen Z-buffered 3D render pass
        let color_view = state.color_view.as_ref().unwrap();
        let depth_view = state.depth_view.as_ref().unwrap();
        {
            let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raptor_3d_offscreen"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg_bot[0] as f64,
                            g: bg_bot[1] as f64,
                            b: bg_bot[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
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

            // 3. Transparent pass (ghosted board, selection box, probe halos)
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
        // Keep uniform buffers alive until submission completes (wgpu holds Arc refs via queue).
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
