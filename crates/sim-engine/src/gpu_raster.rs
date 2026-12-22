use crate::SimError;
use crate::backend::WgpuComputeContext;
use crate::grid::discretize_arc_3pt;
use bytemuck::{Pod, Zeroable};
use pcb_core::{CancellationToken, ElementId, PcbProject};
use rayon::prelude::*;
use std::ops::Range;
use wgpu::util::DeviceExt;

const TAG_NONE: u32 = 0;
const TAG_ZONE: u32 = 1;
const TAG_SEGMENT: u32 = 2;
const TAG_ARC: u32 = 3;
const TAG_PAD: u32 = 4;
const TAG_VIA: u32 = 5;

const KIND_CAPSULE: u32 = 0;
const KIND_PAD_RECT: u32 = 1;
const KIND_PAD_ROUND: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridUniform {
    origin_mm: [f32; 2],
    inv_extent_mm: [f32; 2],
    cell_mm: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZoneVertex {
    pos_mm: [f32; 2],
    net_id: u32,
    cu_t_bits: u32,
    owner_tag: u32,
    owner_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SdfPrimitive {
    p0: [f32; 2],
    p1: [f32; 2],
    kind: u32,
    net_id: u32,
    cu_t_bits: u32,
    owner_tag: u32,
    owner_id: u32,
    param0: f32,
    param1: f32,
    _pad: f32,
}

pub(crate) struct RasterizedLayers {
    pub copper_mask: Vec<u8>,
    pub net_id: Vec<u32>,
    pub cu_thickness_m: Vec<f32>,
    pub owner_element: Vec<Option<ElementId>>,
}

#[inline]
fn decode_owner(tag: u32, id: u32) -> Option<ElementId> {
    match tag {
        TAG_ZONE => Some(ElementId::Zone(id)),
        TAG_SEGMENT => Some(ElementId::Segment(id)),
        TAG_ARC => Some(ElementId::Arc(id)),
        TAG_PAD => Some(ElementId::Pad(id)),
        TAG_VIA => Some(ElementId::Via(id)),
        _ => None,
    }
}

/// Hardware-accelerated multi-layer PCB grid rasterization using a single reusable
/// `Rgba32Uint` render target, `earcutr` zone triangulation, and analytic SDF quads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rasterize_layers_gpu(
    gpu: &WgpuComputeContext,
    project: &PcbProject,
    layer_names: &[String],
    layer_cu_t_m: &[f32],
    min_xy: [f32; 2],
    cell_mm: f32,
    nx: usize,
    ny: usize,
    cancel: &CancellationToken,
) -> Result<Option<RasterizedLayers>, SimError> {
    cancel.check()?;
    let max_dim = gpu.limits.max_texture_dimension_2d as usize;
    if nx == 0 || ny == 0 || nx > max_dim || ny > max_dim {
        tracing::warn!(
            "Grid {nx}×{ny} exceeds GPU max_texture_dimension_2d ({max_dim}); falling back to CPU rasterizer"
        );
        return Ok(None);
    }

    let num_layers = layer_names.len();
    let layer_idx_of = |name: &str| -> Option<usize> { layer_names.iter().position(|n| n == name) };

    type LayerGeom = (Vec<ZoneVertex>, Vec<SdfPrimitive>);
    // Build per-layer geometry (triangulated zones + SDF primitive instances) in parallel on CPU.
    let per_layer: Result<Vec<LayerGeom>, SimError> = (0..num_layers)
        .into_par_iter()
        .map(|l| {
            cancel.check()?;
            let lname = &layer_names[l];
            let cu_t = layer_cu_t_m[l];
            let cu_t_bits = cu_t.to_bits();

            let mut zone_verts = Vec::<ZoneVertex>::new();
            for zone in &project.zones {
                if zone.is_keepout || &zone.layer_name != lname {
                    continue;
                }
                let polys = if !zone.filled_polygons.is_empty() {
                    &zone.filled_polygons
                } else if zone.outline.len() >= 3 {
                    std::slice::from_ref(&zone.outline)
                } else {
                    continue;
                };
                for poly in polys {
                    if poly.len() < 3 {
                        continue;
                    }
                    let mut flat = Vec::with_capacity(poly.len() * 2);
                    for p in poly {
                        flat.push(p[0] as f64);
                        flat.push(p[1] as f64);
                    }
                    if let Ok(tris) = earcutr::earcut(&flat, &[], 2) {
                        zone_verts.reserve(tris.len());
                        for &vi in &tris {
                            if let Some(&pos_mm) = poly.get(vi) {
                                zone_verts.push(ZoneVertex {
                                    pos_mm,
                                    net_id: zone.net_id,
                                    cu_t_bits,
                                    owner_tag: TAG_ZONE,
                                    owner_id: zone.id,
                                });
                            }
                        }
                    }
                }
            }

            let mut prims = Vec::<SdfPrimitive>::new();

            // 2. Segments
            for seg in &project.segments {
                if &seg.layer_name != lname {
                    continue;
                }
                let r = (seg.width_mm * 0.5).max(cell_mm * 0.55);
                let eff_scale = if seg.width_mm < cell_mm {
                    (seg.width_mm / cell_mm).clamp(0.15, 1.0)
                } else {
                    1.0
                };
                prims.push(SdfPrimitive {
                    p0: seg.start_mm,
                    p1: seg.end_mm,
                    kind: KIND_CAPSULE,
                    net_id: seg.net_id,
                    cu_t_bits: (cu_t * eff_scale).to_bits(),
                    owner_tag: TAG_SEGMENT,
                    owner_id: seg.id,
                    param0: r,
                    param1: 0.0,
                    _pad: 0.0,
                });
            }

            // 2b. Trace arcs
            for arc in &project.arcs {
                if &arc.layer_name != lname {
                    continue;
                }
                let r = (arc.width_mm * 0.5).max(cell_mm * 0.55);
                let eff_scale = if arc.width_mm < cell_mm {
                    (arc.width_mm / cell_mm).clamp(0.15, 1.0)
                } else {
                    1.0
                };
                let t_bits = (cu_t * eff_scale).to_bits();
                let pts = discretize_arc_3pt(arc.start_mm, arc.mid_mm, arc.end_mm, 16);
                for w in pts.windows(2) {
                    prims.push(SdfPrimitive {
                        p0: w[0],
                        p1: w[1],
                        kind: KIND_CAPSULE,
                        net_id: arc.net_id,
                        cu_t_bits: t_bits,
                        owner_tag: TAG_ARC,
                        owner_id: arc.id,
                        param0: r,
                        param1: 0.0,
                        _pad: 0.0,
                    });
                }
            }

            // 3. Pads
            for pad in &project.pads {
                let on_layer = pad.layers.iter().any(|pl| pl == "*.Cu" || pl == lname);
                if !on_layer || pad.kind == pcb_core::PadKind::NpThruHole {
                    continue;
                }
                let hx = (pad.size_mm[0] * 0.5).max(cell_mm * 0.55);
                let hy = (pad.size_mm[1] * 0.5).max(cell_mm * 0.55);
                let (sr, cr) = (-pad.rotation_deg).to_radians().sin_cos();
                let kind = match pad.shape {
                    pcb_core::PadShape::Circle | pcb_core::PadShape::Oval => KIND_PAD_ROUND,
                    _ => KIND_PAD_RECT,
                };
                prims.push(SdfPrimitive {
                    p0: pad.pos_mm,
                    p1: [hx, hy],
                    kind,
                    net_id: pad.net_id,
                    cu_t_bits,
                    owner_tag: TAG_PAD,
                    owner_id: pad.id,
                    param0: sr,
                    param1: cr,
                    _pad: 0.0,
                });
            }

            // 4. Vias
            for via in &project.vias {
                let la = layer_idx_of(&via.start_layer).unwrap_or(0);
                let lb = layer_idx_of(&via.end_layer).unwrap_or(num_layers - 1);
                let (lo, hi) = (la.min(lb), la.max(lb));
                if l >= lo && l <= hi {
                    let w = via.size_mm.max(cell_mm * 0.9);
                    let r = (w * 0.5).max(cell_mm * 0.55);
                    let eff_scale = if w < cell_mm {
                        (w / cell_mm).clamp(0.15, 1.0)
                    } else {
                        1.0
                    };
                    prims.push(SdfPrimitive {
                        p0: via.pos_mm,
                        p1: via.pos_mm,
                        kind: KIND_CAPSULE,
                        net_id: via.net_id,
                        cu_t_bits: (cu_t * eff_scale).to_bits(),
                        owner_tag: TAG_VIA,
                        owner_id: via.id,
                        param0: r,
                        param1: 0.0,
                        _pad: 0.0,
                    });
                }
            }

            Ok((zone_verts, prims))
        })
        .collect();

    let per_layer = per_layer?;
    cancel.check()?;

    // Concatenate into single vertex & SDF storage buffers with per-layer ranges.
    let mut all_zone_verts = Vec::<ZoneVertex>::new();
    let mut zone_ranges = Vec::<Range<u32>>::with_capacity(num_layers);
    let mut all_prims = Vec::<SdfPrimitive>::new();
    let mut prim_ranges = Vec::<Range<u32>>::with_capacity(num_layers);

    for (zv, pr) in per_layer {
        let zs = all_zone_verts.len() as u32;
        all_zone_verts.extend(zv);
        zone_ranges.push(zs..all_zone_verts.len() as u32);

        let ps = all_prims.len() as u32;
        all_prims.extend(pr);
        prim_ranges.push(ps..all_prims.len() as u32);
    }

    let device = &gpu.device;
    let queue = &gpu.queue;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pcb_grid_rasterize"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rasterize.wgsl").into()),
    });

    let uniform = GridUniform {
        origin_mm: min_xy,
        inv_extent_mm: [
            1.0 / (nx as f32 * cell_mm).max(1e-6),
            1.0 / (ny as f32 * cell_mm).max(1e-6),
        ],
        cell_mm,
        _pad0: 0.0,
        _pad1: 0.0,
        _pad2: 0.0,
    };
    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("raster_grid_uniform"),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // Zone pipeline (uniform only)
    let zone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raster_zone_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let zone_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raster_zone_bg"),
        layout: &zone_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buf.as_entire_binding(),
        }],
    });
    let zone_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raster_zone_pl"),
        bind_group_layouts: &[Some(&zone_bgl)],
        immediate_size: 0,
    });
    let zone_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raster_zone_pipeline"),
        layout: Some(&zone_pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_zone"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ZoneVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 8,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 12,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 16,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 20,
                        shader_location: 4,
                    },
                ],
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_zone"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    // SDF primitive pipeline (uniform + storage buffer)
    let sdf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raster_sdf_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let sdf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raster_sdf_pl"),
        bind_group_layouts: &[Some(&sdf_bgl)],
        immediate_size: 0,
    });
    let sdf_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raster_sdf_pipeline"),
        layout: Some(&sdf_pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_sdf"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_sdf"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba32Uint,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    let zone_vb = if !all_zone_verts.is_empty() {
        Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raster_zone_vb"),
            contents: bytemuck::cast_slice(&all_zone_verts),
            usage: wgpu::BufferUsages::VERTEX,
        }))
    } else {
        None
    };

    let sdf_bg = if !all_prims.is_empty() {
        let sdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raster_sdf_prims"),
            contents: bytemuck::cast_slice(&all_prims),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster_sdf_bg"),
            layout: &sdf_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sdf_buf.as_entire_binding(),
                },
            ],
        }))
    } else {
        None
    };

    // Single reusable Rgba32Uint render target texture across all layers.
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raster_target_rgba32u"),
        size: wgpu::Extent3d {
            width: nx as u32,
            height: ny as u32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Uint,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_pixel = 16usize; // Rgba32Uint = 4 × u32
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_bpr = (nx * bytes_per_pixel).next_multiple_of(align);
    let layer_bytes = padded_bpr * ny;
    let total_staging_bytes = (layer_bytes * num_layers) as u64;

    if total_staging_bytes > gpu.limits.max_buffer_size {
        tracing::warn!(
            "Raster staging buffer ({:.1} MB) exceeds max_buffer_size; falling back to CPU rasterizer",
            total_staging_bytes as f64 / (1024.0 * 1024.0)
        );
        return Ok(None);
    }

    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raster_staging_readback"),
        size: total_staging_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // Record all layer render passes + texture-to-buffer copies into a single CommandEncoder.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("raster_all_layers"),
    });

    for l in 0..num_layers {
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raster_layer_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });

            if let Some(vb) = zone_vb.as_ref()
                && !zone_ranges[l].is_empty()
            {
                rpass.set_pipeline(&zone_pipeline);
                rpass.set_bind_group(0, &zone_bg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.draw(zone_ranges[l].clone(), 0..1);
            }

            if let Some(bg) = sdf_bg.as_ref()
                && !prim_ranges[l].is_empty()
            {
                rpass.set_pipeline(&sdf_pipeline);
                rpass.set_bind_group(0, bg, &[]);
                rpass.draw(0..6, prim_ranges[l].clone());
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: (l * layer_bytes) as u64,
                    bytes_per_row: Some(padded_bpr as u32),
                    rows_per_image: Some(ny as u32),
                },
            },
            wgpu::Extent3d {
                width: nx as u32,
                height: ny as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    queue.submit(Some(encoder.finish()));

    // Single blocking readback for all layers.
    let slice = staging_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|_| SimError::GpuUnavailable("GPU raster readback channel closed".into()))?
        .map_err(|e| SimError::GpuUnavailable(format!("GPU raster buffer map failed: {e}")))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| SimError::GpuUnavailable(format!("GPU raster mapped range failed: {e}")))?;
    let total_cells = nx * ny * num_layers;
    let mut copper_mask = vec![0u8; total_cells];
    let mut net_id = vec![0u32; total_cells];
    let mut cu_thickness_m = vec![0.0f32; total_cells];
    let mut owner_element = vec![None; total_cells];

    // Parallel Rayon unpack across every (layer, row).
    let raw: &[u8] = &mapped;
    copper_mask
        .par_chunks_mut(nx)
        .zip(net_id.par_chunks_mut(nx))
        .zip(cu_thickness_m.par_chunks_mut(nx))
        .zip(owner_element.par_chunks_mut(nx))
        .enumerate()
        .for_each(|(row_g, (((m_row, n_row), t_row), o_row))| {
            let l = row_g / ny;
            let y = row_g % ny;
            let row_byte_off = l * layer_bytes + y * padded_bpr;
            let row_u32: &[u32] = bytemuck::cast_slice(
                &raw[row_byte_off..row_byte_off + nx * bytes_per_pixel],
            );
            for x in 0..nx {
                let p = x * 4;
                let tag = row_u32[p + 2];
                if tag != TAG_NONE {
                    m_row[x] = 1;
                    n_row[x] = row_u32[p];
                    t_row[x] = f32::from_bits(row_u32[p + 1]);
                    o_row[x] = decode_owner(tag, row_u32[p + 3]);
                }
            }
        });

    drop(mapped);
    staging_buf.unmap();

    Ok(Some(RasterizedLayers {
        copper_mask,
        net_id,
        cu_thickness_m,
        owner_element,
    }))
}
