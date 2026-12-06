use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SHADER: &str = r#"
struct Params { count: u32, scale: f32, bias: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
 let i = gid.x;
 if (i < params.count) { output_data[i] = input_data[i] * params.scale + params.bias; }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params { count: u32, scale: f32, bias: f32, pad: u32 }

pub struct WgpuBackend {
 device: wgpu::Device,
 queue: wgpu::Queue,
 pipeline: wgpu::ComputePipeline,
 adapter_name: String,
}

impl WgpuBackend {
 pub fn new() -> Result<Self> { pollster::block_on(Self::new_async()) }

 async fn new_async() -> Result<Self> {
  let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::new_without_display_handle());
  let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
   power_preference: wgpu::PowerPreference::HighPerformance,
   force_fallback_adapter: false,
   compatible_surface: None,
   apply_limit_buckets: false,
  }).await.context("No compatible GPU adapter found")?;
  let info = adapter.get_info();
  let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
   label: Some("gpuw-device"),
   required_features: wgpu::Features::empty(),
   required_limits: wgpu::Limits::default(),
   experimental_features: wgpu::ExperimentalFeatures::disabled(),
   memory_hints: wgpu::MemoryHints::Performance,
   trace: wgpu::Trace::Off,
   default_queue: wgpu::QueueDescriptor { label: Some("gpuw-queue") },
  }).await.context("Failed to create GPU device")?;

  let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
   label: Some("affine-transform"),
   source: wgpu::ShaderSource::Wgsl(SHADER.into()),
  });
  let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
   label: Some("transform-layout"),
   entries: &[
    storage_entry(0, true),
    storage_entry(1, false),
    wgpu::BindGroupLayoutEntry {
     binding: 2,
     visibility: wgpu::ShaderStages::COMPUTE,
     ty: wgpu::BindingType::Buffer {
      ty: wgpu::BufferBindingType::Uniform,
      has_dynamic_offset: false,
      min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
     },
     count: None,
    },
   ],
  });
  let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
   label: Some("transform-pipeline-layout"),
   bind_group_layouts: &[Some(&layout)],
   immediate_size: 0,
  });
  let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
   label: Some("transform-pipeline"),
   layout: Some(&pipeline_layout),
   module: &shader,
   entry_point: Some("main"),
   compilation_options: Default::default(),
   cache: None,
  });
  Ok(Self {
   device,
   queue,
   pipeline,
   adapter_name: format!("{} ({:?})", info.name, info.backend),
  })
 }

 pub fn adapter_name(&self) -> &str { &self.adapter_name }

 pub fn transform(&self, input: &[f32], scale: f32, bias: f32) -> Result<Vec<f32>> {
  if input.is_empty() { return Ok(Vec::new()); }
  if input.len() > u32::MAX as usize { bail!("Input exceeds shader indexing limit"); }

  let input_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
   label: Some("input"),
   contents: bytemuck::cast_slice(input),
   usage: wgpu::BufferUsages::STORAGE,
  });
  let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
   label: Some("output"),
   size: (input.len() * 4) as u64,
   usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
   mapped_at_creation: false,
  });
  let params = Params { count: input.len() as u32, scale, bias, pad: 0 };
  let params_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
   label: Some("params"),
   contents: bytemuck::bytes_of(&params),
   usage: wgpu::BufferUsages::UNIFORM,
  });
  let layout = self.pipeline.get_bind_group_layout(0);
  let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
   label: Some("transform-bind-group"),
   layout: &layout,
   entries: &[
    wgpu::BindGroupEntry { binding: 0, resource: input_buffer.as_entire_binding() },
    wgpu::BindGroupEntry { binding: 1, resource: output_buffer.as_entire_binding() },
    wgpu::BindGroupEntry { binding: 2, resource: params_buffer.as_entire_binding() },
   ],
  });
  let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
   label: Some("readback"),
   size: (input.len() * 4) as u64,
   usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
   mapped_at_creation: false,
  });
  let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
   label: Some("transform-encoder"),
  });
  {
   let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
    label: Some("transform-pass"),
    timestamp_writes: None,
   });
   pass.set_pipeline(&self.pipeline);
   pass.set_bind_group(0, &bind_group, &[]);
   pass.dispatch_workgroups((input.len() as u32).div_ceil(256), 1, 1);
  }
  encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, (input.len() * 4) as u64);
  let submission_index = self.queue.submit(Some(encoder.finish()));
  let slice = readback.slice(..);
  let (tx, rx) = std::sync::mpsc::channel();
  slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
  self.device.poll(wgpu::PollType::Wait {
   submission_index,
   timeout: None,
  }).context("GPU poll failed")?;
  rx.recv().context("GPU readback callback dropped")?.context("GPU readback mapping failed")?;
  let mapped = slice.get_mapped_range().context("GPU readback range failed")?;
  let result = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
  drop(mapped);
  readback.unmap();
  Ok(result)
 }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
 wgpu::BindGroupLayoutEntry {
  binding,
  visibility: wgpu::ShaderStages::COMPUTE,
  ty: wgpu::BindingType::Buffer {
   ty: wgpu::BufferBindingType::Storage { read_only },
   has_dynamic_offset: false,
   min_binding_size: None,
  },
  count: None,
 }
}
