// SPDX-License-Identifier: GPL-3.0-or-later
//! Draws a flow with wgpu into memory: a volume, surfaces and lines.
//! The window toolkit gets finished pictures; it does not share its GPU objects.
#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use half::f16;
use olb_view::cast::{Look, clipped};
use olb_view::color::normalise;
use olb_view::{Camera, Image, Map, Mesh, Points, Scalar, stream::Lines};
use std::num::NonZeroU64;
use wgpu::util::DeviceExt;

/// Why there is no picture.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    /// No GPU, or not a suitable one.
    #[error("no GPU for pictures in space: {0}")]
    NoDevice(String),
    /// The GPU did not finish the picture.
    #[error("the GPU did not finish the picture: {0}")]
    Lost(String),
    /// Too large for the GPU, or empty.
    #[error("a picture of {0} x {1} pixels is not possible")]
    Size(usize, usize),
}

/// How the uploaded data are drawn.
#[derive(Clone, Debug)]
pub struct Scene {
    /// The box around everything.
    pub points: Points,
    /// Colours and opacities of the volume, and the shown part and the background of the
    /// whole picture.
    pub look: Look,
    /// Width of lines in pixels.
    pub line_width: f32,
    /// Draw the edges of the shown part.
    pub outline: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    matrix: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    low: [f32; 4],
    high: [f32; 4],
    half: [f32; 4],
    texels: [f32; 4],
    data: [f32; 4],
    shade: [f32; 4],
    size: [f32; 4],
    table: [[f32; 4]; 256],
}

struct Field {
    range: [f32; 2],
    texels: [u32; 3],
    stride: usize,
    bind: wgpu::BindGroup,
    /// Is there a volume at all?
    real: bool,
}

struct Targets {
    size: [u32; 2],
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    distance_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

/// A GPU with everything that is drawn.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    data_layout: wgpu::BindGroupLayout,
    target_layout: wgpu::BindGroupLayout,
    volume_pipeline: wgpu::RenderPipeline,
    surface_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    field: Option<Field>,
    surface: Option<(wgpu::Buffer, u32)>,
    lines: Option<(wgpu::Buffer, u32)>,
    targets: Option<Targets>,
    /// WebGL lives as long as its canvas.
    _canvas: Option<wgpu::Surface<'static>>,
}

/// Bytes stay in this order: blue, green, red, alpha; the shader swaps them.
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DISTANCE: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Colour of the edges of the box.
const EDGE: [f32; 3] = [0.5; 3];
/// Colours of the edges along x, y and z that start at the low corner.
pub const AXES: [[f32; 3]; 3] = [[0.9, 0.35, 0.3], [0.35, 0.75, 0.35], [0.35, 0.55, 0.95]];

fn vec4([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

fn per([low, high]: [f32; 2]) -> f32 {
    let width = high - low;
    if width > 0.0 {
        width.recip().min(f32::MAX)
    } else {
        0.0
    }
}

impl Renderer {
    /// Use the GPU that the system prefers.
    pub async fn new() -> Result<Self, RenderError> {
        let none = |e: &dyn std::fmt::Display| RenderError::NoDevice(e.to_string());
        let mut how = wgpu::InstanceDescriptor::new_without_display_handle();
        if cfg!(target_family = "wasm") {
            how.backends = wgpu::Backends::BROWSER_WEBGPU;
        }
        let instance = wgpu::Instance::new(how);
        #[cfg(target_family = "wasm")]
        if instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .is_err()
        {
            return Self::webgl().await;
        }
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| none(&e))?;
        Self::on(adapter).await
    }

    /// For browsers without WebGPU. WebGL has adapters only for a canvas, so it gets one that
    /// nobody sees.
    #[cfg(target_family = "wasm")]
    async fn webgl() -> Result<Self, RenderError> {
        let none = |e: String| RenderError::NoDevice(e);
        let mut how = wgpu::InstanceDescriptor::new_without_display_handle();
        how.backends = wgpu::Backends::GL;
        let instance = wgpu::Instance::new(how);
        let canvas = web_sys::OffscreenCanvas::new(1, 1).map_err(|e| none(format!("{e:?}")))?;
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas))
            .map_err(|e| none(e.to_string()))?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .map_err(|e| none(e.to_string()))?;
        let mut renderer = Self::on(adapter).await?;
        renderer._canvas = Some(surface);
        Ok(renderer)
    }

    async fn on(adapter: wgpu::Adapter) -> Result<Self, RenderError> {
        let none = |e: &dyn std::fmt::Display| RenderError::NoDevice(e.to_string());
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("olb-render"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| none(&e))?;
        let info = adapter.get_info();
        Ok(Self::with(
            device,
            queue,
            format!("{} ({:?})", info.name, info.backend),
        ))
    }

    fn with(device: wgpu::Device, queue: wgpu::Queue, name: String) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("scene.wgsl"));
        let size = NonZeroU64::new(size_of::<View>() as u64);
        let texture = |binding, view_dimension, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let data_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("data"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: size,
                    },
                    count: None,
                },
                texture(1, wgpu::TextureViewDimension::D3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let target_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("distances"),
            entries: &[texture(0, wgpu::TextureViewDimension::D2, false)],
        });
        let pipeline = |vertex, fragment, buffer: Option<wgpu::VertexBufferLayout>| {
            let solid = buffer.is_some();
            let mut groups = vec![Some(&data_layout)];
            if !solid {
                groups.push(Some(&target_layout));
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(fragment),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            let color = |format, blend| {
                Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })
            };
            let mut targets = vec![color(
                COLOR,
                (!solid).then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            )];
            if solid {
                targets.push(color(DISTANCE, None));
            }
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: if solid {
                        std::slice::from_ref(&buffer)
                    } else {
                        &[]
                    },
                },
                primitive: Default::default(),
                depth_stencil: solid.then(|| wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let corner = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
        let piece = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x3
        ];
        let buffer = |array_stride, step_mode, attributes| wgpu::VertexBufferLayout {
            array_stride,
            step_mode,
            attributes,
        };
        let each = wgpu::VertexStepMode::Instance;
        let volume_pipeline = pipeline("screen", "volume", None);
        let surface_pipeline = pipeline(
            "surface_corner",
            "surface",
            Some(buffer(36, wgpu::VertexStepMode::Vertex, &corner)),
        );
        let line_pipeline = pipeline("line_corner", "line", Some(buffer(48, each, &piece)));
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view"),
            size: size_of::<View>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut renderer = Self {
            device,
            queue,
            name,
            uniform,
            sampler,
            data_layout,
            target_layout,
            volume_pipeline,
            surface_pipeline,
            line_pipeline,
            field: None,
            surface: None,
            lines: None,
            targets: None,
            _canvas: None,
        };
        renderer.set_field(None);
        renderer
    }

    /// Name of the GPU and of the interface.
    pub fn name(&self) -> &str {
        &self.name
    }

    fn vertices(&self, data: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vertices"),
                contents: data,
                usage: wgpu::BufferUsages::VERTEX,
            })
    }

    /// The field for the volume. A field that is larger than the GPU allows is drawn with
    /// every second point, every third and so on.
    pub fn set_field(&mut self, field: Option<&Scalar>) {
        let field = field.filter(|s| !s.points.is_empty());
        let nothing = || {
            let points = Points {
                size: [1; 3],
                spacing: 1.0,
                origin: [0.0; 3],
            };
            Scalar::new(points, vec![f32::NAN])
        };
        let s = &field.cloned().unwrap_or_else(nothing);
        let size = s.points.size;
        let most = self.device.limits().max_texture_dimension_3d.max(2) as usize;
        let longest = size.iter().max().map_or(1, |n| n - 1);
        let stride = longest.div_ceil(most - 1).max(1);
        let texels = size.map(|n| ((n - 1) / stride + 1) as u32);
        let factor = per(s.range);
        let mut data: Vec<[f16; 2]> = Vec::with_capacity(texels.iter().product::<u32>() as usize);
        for z in (0..size[2]).step_by(stride) {
            for y in (0..size[1]).step_by(stride) {
                for x in (0..size[0]).step_by(stride) {
                    let v = s.values[s.points.index([x, y, z])];
                    data.push(if v.is_nan() {
                        [f16::ZERO; 2]
                    } else {
                        [f16::from_f32((v - s.range[0]) * factor), f16::ONE]
                    });
                }
            }
        }
        let texture = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("field"),
                size: wgpu::Extent3d {
                    width: texels[0],
                    height: texels[1],
                    depth_or_array_layers: texels[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rg16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&data),
        );
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("data"),
            layout: &self.data_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &texture.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.field = Some(Field {
            range: s.range,
            texels,
            stride,
            bind,
            real: field.is_some(),
        });
    }

    fn fits(&self, bytes: usize) -> bool {
        bytes as u64 <= self.device.limits().max_buffer_size
    }

    /// Surfaces, each with its colours and the values with the first and the last of them.
    /// `false` if they are too large for the GPU and are left out.
    pub fn set_surfaces(&mut self, surfaces: &[(&Mesh, Map, [f32; 2])]) -> bool {
        self.surface = None;
        let n: usize = surfaces.iter().map(|s| s.0.vertices.len()).sum();
        if n == 0 || !self.fits(36 * n) {
            return n == 0;
        }
        let mut data: Vec<[[f32; 3]; 3]> = Vec::with_capacity(n);
        for &(mesh, map, range) in surfaces {
            let color = |v: f32| map.at(normalise(v, range));
            let all = mesh.vertices.iter();
            data.extend(all.map(|v| [v.position, v.normal, color(v.value)]));
        }
        self.surface = Some((self.vertices(bytemuck::cast_slice(&data)), n as u32));
        true
    }

    /// Lines, coloured like the surfaces. `false` if they are too many for the GPU and are
    /// left out.
    pub fn set_lines(&mut self, lines: &[(&Lines, Map, [f32; 2])]) -> bool {
        self.lines = None;
        let n: usize = lines.iter().map(|l| l.0.segments()).sum();
        if n == 0 || !self.fits(48 * n) {
            return n == 0;
        }
        let mut data: Vec<[[f32; 3]; 4]> = Vec::with_capacity(n);
        for &(lines, map, range) in lines {
            let color = |v: f32| map.at(normalise(v, range));
            for w in lines.lines.iter().flat_map(|l| l.windows(2)) {
                data.push([w[0].0, color(w[0].1), w[1].0, color(w[1].1)]);
            }
        }
        self.lines = Some((self.vertices(bytemuck::cast_slice(&data)), n as u32));
        true
    }

    fn targets(&self, size: [u32; 2]) -> Targets {
        let texture = |label, format, usage| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let color = texture("color", COLOR, wgpu::TextureUsages::COPY_SRC);
        let distance = texture("distance", DISTANCE, wgpu::TextureUsages::TEXTURE_BINDING);
        let depth = texture("depth", DEPTH, wgpu::TextureUsages::empty());
        let distance_view = view(&distance);
        Targets {
            size,
            color_view: view(&color),
            color,
            depth_view: view(&depth),
            bind: self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("distances"),
                layout: &self.target_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&distance_view),
                }],
            }),
            distance_view,
        }
    }

    fn view(field: &Field, scene: &Scene, camera: &Camera, [w, h]: [u32; 2]) -> View {
        let look = &scene.look;
        let aspect = w as f32 / h as f32;
        let b = camera.basis();
        let half = scene.points.half();
        let [low, high] = clipped(half, look.clip);
        let table = look.transfer.table();
        View {
            matrix: camera.matrix(aspect),
            eye: vec4(b.eye, 1.0),
            forward: vec4(b.forward, 0.0),
            right: vec4(b.right, 0.0),
            up: vec4(b.up, 0.0),
            low: vec4(low, 0.0),
            high: vec4(high, 0.0),
            half: vec4(half, scene.points.scale()),
            texels: vec4(field.texels.map(|n| n as f32), field.stride as f32),
            data: [
                field.range[0],
                field.range[1] - field.range[0],
                look.range[0],
                per(look.range),
            ],
            shade: [look.density, look.samples, aspect, scene.line_width],
            size: [w as f32, h as f32, 0.0, 0.0],
            table: std::array::from_fn(|k| table[k]),
        }
    }

    fn outline(&self, scene: &Scene) -> wgpu::Buffer {
        let ends = clipped(scene.points.half(), scene.look.clip);
        let at = |k: usize| -> [f32; 3] { std::array::from_fn(|d| ends[k >> d & 1][d]) };
        let mut edges: Vec<[[f32; 3]; 4]> = Vec::with_capacity(12);
        for k in 0..8usize {
            for d in (0..3).filter(|d| k >> d & 1 == 0) {
                let color = if k == 0 { AXES[d] } else { EDGE };
                edges.push([at(k), color, at(k | 1 << d), color]);
            }
        }
        self.vertices(bytemuck::cast_slice(&edges))
    }

    /// Start to draw.
    pub fn draw(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        width: usize,
        height: usize,
    ) -> Result<Pending, RenderError> {
        let most = self.device.limits().max_texture_dimension_2d as usize;
        if width == 0 || height == 0 || width > most || height > most {
            return Err(RenderError::Size(width, height));
        }
        let size = [width as u32, height as u32];
        let targets = match self.targets.take() {
            Some(t) if t.size == size => t,
            _ => self.targets(size),
        };
        let field = self.field.as_ref().expect("set by the constructor");
        let view = Self::view(field, scene, camera, size);
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&view));
        let outline = scene.outline.then(|| (self.outline(scene), 12));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let [r, g, b] = scene.look.background.map(f64::from);
        let color = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        {
            let background = wgpu::Color {
                r: b,
                g,
                b: r,
                a: 1.0,
            };
            let far = wgpu::Color {
                r: 1e9,
                ..wgpu::Color::BLACK
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("solid"),
                color_attachments: &[
                    color(&targets.color_view, wgpu::LoadOp::Clear(background)),
                    color(&targets.distance_view, wgpu::LoadOp::Clear(far)),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &field.bind, &[]);
            if let Some((buffer, n)) = &self.surface {
                pass.set_pipeline(&self.surface_pipeline);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..*n, 0..1);
            }
            pass.set_pipeline(&self.line_pipeline);
            for (buffer, n) in outline.iter().chain(&self.lines) {
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..6, 0..*n);
            }
        }
        if field.real {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume"),
                color_attachments: &[color(&targets.color_view, wgpu::LoadOp::Load)],
                ..Default::default()
            });
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_bind_group(0, &field.bind, &[]);
            pass.set_bind_group(1, &targets.bind, &[]);
            pass.draw(0..3, 0..1);
        }
        let row = (4 * size[0]).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("picture"),
            size: u64::from(row) * u64::from(size[1]),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            targets.color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            targets.color.size(),
        );
        self.queue.submit([encoder.finish()]);
        self.targets = Some(targets);
        let (sender, ready) = futures_channel::oneshot::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = sender.send(r); // nobody waits for a picture that was given up
        });
        Ok(Pending {
            device: self.device.clone(),
            buffer,
            ready,
            silent: self._canvas.is_some(),
            row: row as usize,
            width,
            height,
        })
    }
}

/// A picture that the GPU is drawing.
pub struct Pending {
    device: wgpu::Device,
    buffer: wgpu::Buffer,
    ready: futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    silent: bool,
    row: usize,
    width: usize,
    height: usize,
}

impl Pending {
    /// May [`Pending::image`] be called? WebGL says that it is done only when asked, and only
    /// after the page had its turn: ask, wait a little, ask again. All others wait in `image`.
    pub fn is_ready(&mut self) -> Result<bool, RenderError> {
        if !self.silent {
            return Ok(true);
        }
        let lost = |e: &dyn std::fmt::Display| RenderError::Lost(e.to_string());
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|e| lost(&e))?;
        match self.ready.try_recv().map_err(|e| lost(&e))? {
            None => Ok(false),
            Some(answer) => {
                answer.map_err(|e| lost(&e))?;
                self.silent = false;
                let (sender, ready) = futures_channel::oneshot::channel();
                let _ = sender.send(Ok(())); // for `image`, which holds the other end
                self.ready = ready;
                Ok(true)
            }
        }
    }

    /// The picture. On the desktop this blocks the thread until the GPU is done; in a browser
    /// the page goes on.
    pub async fn image(self) -> Result<Image, RenderError> {
        let lost = |e: &dyn std::fmt::Display| RenderError::Lost(e.to_string());
        if !cfg!(target_family = "wasm") {
            let wait = wgpu::PollType::wait_indefinitely();
            self.device.poll(wait).map_err(|e| lost(&e))?;
        }
        self.ready
            .await
            .map_err(|e| lost(&e))?
            .map_err(|e| lost(&e))?;
        let bytes = self.buffer.get_mapped_range(..).map_err(|e| lost(&e))?;
        let mut bgra = Vec::with_capacity(4 * self.width * self.height);
        for row in bytes.chunks_exact(self.row) {
            bgra.extend_from_slice(&row[..4 * self.width]);
        }
        Ok(Image {
            width: self.width,
            height: self.height,
            bgra,
        })
    }
}
