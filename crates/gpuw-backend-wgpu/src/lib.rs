use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};

const TRANSFORM_SHADER: &str = r#"
struct Params { count: u32, scale: f32, bias: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> input_data: array<f32>;
@group(0) @binding(1) var<storage, read_write> output_data: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.count) {
        output_data[i] = input_data[i] * params.scale + params.bias;
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    count: u32,
    scale: f32,
    bias: f32,
    pad: u32,
}

struct ScratchBuffers {
    capacity_bytes: u64,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
}

/// One independent dispatch in a batched GPU submission.
pub struct F32KernelJob<'a> {
    pub shader_source: &'a str,
    pub entry_point: &'a str,
    pub input: &'a [f32],
    pub uniform_data: &'a [u8],
    pub workgroups_x: u32,
}

fn can_retain_buffer(current_bytes: u64, buffer_bytes: u64, byte_limit: u64) -> bool {
    current_bytes
        .checked_add(buffer_bytes)
        .is_some_and(|total| total <= byte_limit)
}

fn best_fit_buffer_index(
    buffer_sizes: impl Iterator<Item = u64>,
    required_bytes: u64,
) -> Option<usize> {
    buffer_sizes
        .enumerate()
        .filter(|(_, size)| *size >= required_bytes)
        .min_by_key(|(_, size)| *size)
        .map(|(index, _)| index)
}

struct SubmissionBuffers {
    capacity_bytes: u64,
    uniform_capacity: u64,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    params: wgpu::Buffer,
}

struct BatchSlot {
    capacity_bytes: u64,
    uniform_capacity: u64,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_groups: HashMap<(String, String), wgpu::BindGroup>,
}

/// Submitted GPU work whose readback can be collected later.
///
/// The submission owns its readback buffers, so another batch can be submitted before
/// this one is collected without overwriting its results.
pub struct PendingF32KernelBatch {
    readbacks: Vec<Option<(wgpu::Buffer, usize)>>,
    readback_pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    _permit: Option<Arc<InFlightPermit>>,
}

struct InFlightPermit {
    counter: Arc<AtomicUsize>,
    bytes_counter: Arc<AtomicU64>,
    reserved_bytes: u64,
}

impl InFlightPermit {
    fn try_acquire(
        counter: Arc<AtomicUsize>,
        bytes_counter: Arc<AtomicU64>,
        count_limit: usize,
        byte_limit: u64,
        reserved_bytes: u64,
    ) -> Result<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= count_limit {
                bail!(
                    "Maximum in-flight GPU batches reached ({}); collect or drop a pending batch before submitting more work",
                    count_limit
                );
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }

        let mut current_bytes = bytes_counter.load(Ordering::Acquire);
        loop {
            let Some(next_bytes) = current_bytes.checked_add(reserved_bytes) else {
                counter.fetch_sub(1, Ordering::AcqRel);
                bail!("in-flight GPU memory accounting overflow");
            };
            if next_bytes > byte_limit {
                counter.fetch_sub(1, Ordering::AcqRel);
                bail!(
                    "In-flight GPU buffer budget exceeded: requesting {} bytes with {} of {} bytes already reserved",
                    reserved_bytes,
                    current_bytes,
                    byte_limit
                );
            }
            match bytes_counter.compare_exchange_weak(
                current_bytes,
                next_bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(Self {
                        counter,
                        bytes_counter,
                        reserved_bytes,
                    });
                }
                Err(observed) => current_bytes = observed,
            }
        }
    }
}

impl Drop for InFlightPermit {
    fn drop(&mut self) {
        self.bytes_counter
            .fetch_sub(self.reserved_bytes, Ordering::AcqRel);
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    adapter_identity: String,
    scratch: Option<ScratchBuffers>,
    batch_slots: Vec<BatchSlot>,
    pipelines: HashMap<(String, String), wgpu::ComputePipeline>,
    bind_groups: HashMap<(String, String), wgpu::BindGroup>,
    max_in_flight_batches: usize,
    in_flight_batches: Arc<AtomicUsize>,
    max_in_flight_bytes: u64,
    in_flight_bytes: Arc<AtomicU64>,
    readback_pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    max_readback_pool_bytes: u64,
    readback_pool_hits: Arc<AtomicU64>,
    readback_pool_misses: Arc<AtomicU64>,
    readback_pool_returns: Arc<AtomicU64>,
    readback_pool_evictions: Arc<AtomicU64>,
    submission_pool: Arc<Mutex<Vec<SubmissionBuffers>>>,
    max_submission_pool_bytes: Arc<AtomicU64>,
    submission_pool_hits: Arc<AtomicU64>,
    submission_pool_misses: Arc<AtomicU64>,
    submission_pool_returns: Arc<AtomicU64>,
    submission_pool_evictions: Arc<AtomicU64>,
}

impl WgpuBackend {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .context("No compatible GPU adapter found")?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("gpuw-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                default_queue: wgpu::QueueDescriptor {
                    label: Some("gpuw-queue"),
                },
            })
            .await
            .context("Failed to create GPU device")?;

        Ok(Self {
            device,
            queue,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            adapter_identity: format!(
                "{}|{}|{}|{:?}|{:?}|{}|{}",
                info.name,
                info.vendor,
                info.device,
                info.device_type,
                info.backend,
                info.driver,
                info.driver_info,
            ),
            scratch: None,
            batch_slots: Vec::new(),
            pipelines: HashMap::new(),
            bind_groups: HashMap::new(),
            max_in_flight_batches: 3,
            in_flight_batches: Arc::new(AtomicUsize::new(0)),
            max_in_flight_bytes: 256 * 1024 * 1024,
            in_flight_bytes: Arc::new(AtomicU64::new(0)),
            readback_pool: Arc::new(Mutex::new(Vec::new())),
            max_readback_pool_bytes: 64 * 1024 * 1024,
            readback_pool_hits: Arc::new(AtomicU64::new(0)),
            readback_pool_misses: Arc::new(AtomicU64::new(0)),
            readback_pool_returns: Arc::new(AtomicU64::new(0)),
            readback_pool_evictions: Arc::new(AtomicU64::new(0)),
            submission_pool: Arc::new(Mutex::new(Vec::new())),
            max_submission_pool_bytes: Arc::new(AtomicU64::new(64 * 1024 * 1024)),
            submission_pool_hits: Arc::new(AtomicU64::new(0)),
            submission_pool_misses: Arc::new(AtomicU64::new(0)),
            submission_pool_returns: Arc::new(AtomicU64::new(0)),
            submission_pool_evictions: Arc::new(AtomicU64::new(0)),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Stable-enough local calibration key including adapter and driver identity.
    /// This is intentionally not a portable hardware identifier.
    pub fn adapter_identity(&self) -> &str {
        &self.adapter_identity
    }

    /// Set the maximum number of submitted batches that may await collection.
    ///
    /// The default is three. Lowering the limit below the current in-flight count is
    /// rejected; a zero limit is invalid. When the limit is reached, submissions fail
    /// immediately rather than allocating unbounded buffers.
    pub fn set_max_in_flight_batches(&mut self, limit: usize) -> Result<()> {
        if limit == 0 {
            bail!("max in-flight batches must be greater than zero");
        }
        let active = self.in_flight_batches.load(Ordering::Acquire);
        if limit < active {
            bail!(
                "cannot set in-flight limit to {} while {} batches are pending",
                limit,
                active
            );
        }
        self.max_in_flight_batches = limit;
        Ok(())
    }

    /// Return the number of submitted batches not yet collected or dropped.
    pub fn in_flight_batch_count(&self) -> usize {
        self.in_flight_batches.load(Ordering::Acquire)
    }

    /// Set the maximum estimated GPU buffer memory reserved by pending batches.
    pub fn set_max_in_flight_bytes(&mut self, limit: u64) -> Result<()> {
        if limit == 0 {
            bail!("max in-flight GPU bytes must be greater than zero");
        }
        let active = self.in_flight_bytes.load(Ordering::Acquire);
        if limit < active {
            bail!(
                "cannot set in-flight GPU byte limit to {} while {} bytes are reserved",
                limit,
                active
            );
        }
        self.max_in_flight_bytes = limit;
        Ok(())
    }

    /// Return the estimated GPU buffer bytes reserved by pending submissions.
    pub fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes.load(Ordering::Acquire)
    }

    /// Set the maximum capacity retained by the split-phase readback pool.
    ///
    /// The default is 64 MiB. Lowering the limit immediately evicts available pooled
    /// buffers until the retained capacity fits; buffers currently leased by pending
    /// submissions are not affected and are considered against the limit when returned.
    pub fn set_max_readback_pool_bytes(&mut self, limit: u64) {
        self.max_readback_pool_bytes = limit;
        if let Ok(mut pool) = self.readback_pool.lock() {
            let mut retained = pool
                .iter()
                .fold(0_u64, |total, buffer| total.saturating_add(buffer.size()));
            while retained > limit {
                let Some(buffer) = pool.pop() else {
                    break;
                };
                self.readback_pool_evictions.fetch_add(1, Ordering::Relaxed);
                retained = retained.saturating_sub(buffer.size());
            }
        }
    }

    /// Return the maximum capacity retained by the split-phase readback pool.
    pub fn max_readback_pool_bytes(&self) -> u64 {
        self.max_readback_pool_bytes
    }

    /// Return the number of currently available buffers in the split-phase readback pool.
    pub fn readback_pool_buffer_count(&self) -> usize {
        self.readback_pool.lock().map_or(0, |pool| pool.len())
    }

    /// Return cumulative split-phase readback-pool acquisition hits.
    pub fn readback_pool_hits(&self) -> u64 {
        self.readback_pool_hits.load(Ordering::Relaxed)
    }

    /// Return cumulative split-phase readback-pool acquisition misses.
    pub fn readback_pool_misses(&self) -> u64 {
        self.readback_pool_misses.load(Ordering::Relaxed)
    }

    /// Return completed readback buffers retained by the pool.
    pub fn readback_pool_returns(&self) -> u64 {
        self.readback_pool_returns.load(Ordering::Relaxed)
    }

    /// Return readback buffers discarded at the cap or during cap reduction.
    pub fn readback_pool_evictions(&self) -> u64 {
        self.readback_pool_evictions.load(Ordering::Relaxed)
    }

    /// Return the total capacity of currently available split-phase readback buffers.
    pub fn readback_pool_bytes(&self) -> u64 {
        self.readback_pool.lock().map_or(0, |pool| {
            pool.iter()
                .fold(0_u64, |total, buffer| total.saturating_add(buffer.size()))
        })
    }

    /// Set the maximum capacity retained by completed split-phase submission buffers.
    ///
    /// The default is 64 MiB. Lowering the limit immediately evicts available buffers;
    /// buffers in use by submitted work are checked against the limit when returned.
    pub fn set_max_submission_pool_bytes(&mut self, limit: u64) {
        self.max_submission_pool_bytes
            .store(limit, Ordering::Release);
        if let Ok(mut pool) = self.submission_pool.lock() {
            let mut retained = pool.iter().fold(0_u64, |total, buffers| {
                total
                    .saturating_add(buffers.capacity_bytes.saturating_mul(2))
                    .saturating_add(buffers.uniform_capacity)
            });
            while retained > limit {
                let Some(buffers) = pool.pop() else {
                    break;
                };
                self.submission_pool_evictions
                    .fetch_add(1, Ordering::Relaxed);
                retained = retained.saturating_sub(
                    buffers
                        .capacity_bytes
                        .saturating_mul(2)
                        .saturating_add(buffers.uniform_capacity),
                );
            }
        }
    }

    /// Return the configured split-phase submission-pool retention limit.
    pub fn max_submission_pool_bytes(&self) -> u64 {
        self.max_submission_pool_bytes.load(Ordering::Acquire)
    }

    /// Return the number of split-phase submissions that reused pooled buffers.
    pub fn submission_pool_hits(&self) -> u64 {
        self.submission_pool_hits.load(Ordering::Relaxed)
    }

    /// Return the number of split-phase submissions that allocated fresh buffers.
    pub fn submission_pool_misses(&self) -> u64 {
        self.submission_pool_misses.load(Ordering::Relaxed)
    }

    /// Return the number of completed submission buffers retained by the pool.
    pub fn submission_pool_returns(&self) -> u64 {
        self.submission_pool_returns.load(Ordering::Relaxed)
    }

    /// Return the number of buffers discarded because the pool retention cap was reached.
    /// This also includes buffers evicted when lowering the configured cap.
    pub fn submission_pool_evictions(&self) -> u64 {
        self.submission_pool_evictions.load(Ordering::Relaxed)
    }

    /// Return the capacity of currently available split-phase submission buffers.
    pub fn submission_pool_bytes(&self) -> u64 {
        self.submission_pool.lock().map_or(0, |pool| {
            pool.iter().fold(0_u64, |total, buffers| {
                total
                    .saturating_add(buffers.capacity_bytes.saturating_mul(2))
                    .saturating_add(buffers.uniform_capacity)
            })
        })
    }

    /// Return the estimated capacity of buffers retained by the reusable memory pools.
    ///
    /// This includes single-kernel scratch buffers, synchronous batch slots, and available
    /// split-phase readback buffers, including input, output, uniform, and readback allocations.
    /// It excludes
    /// pipeline and bind-group metadata and driver-side allocation overhead.
    pub fn retained_buffer_bytes(&self) -> u64 {
        let scratch_bytes = self.scratch.as_ref().map_or(0, |buffers| {
            buffers
                .capacity_bytes
                .saturating_mul(3)
                .saturating_add(buffers.params.size())
        });
        let pooled_submission_bytes = self.submission_pool_bytes();
        let pooled_readback_bytes = self.readback_pool.lock().map_or(0, |pool| {
            pool.iter()
                .fold(0_u64, |total, buffer| total.saturating_add(buffer.size()))
        });
        self.batch_slots.iter().fold(
            scratch_bytes
                .saturating_add(pooled_readback_bytes)
                .saturating_add(pooled_submission_bytes),
            |total, slot| {
                total.saturating_add(
                    slot.capacity_bytes
                        .saturating_mul(3)
                        .saturating_add(slot.uniform_capacity),
                )
            },
        )
    }

    /// Release reusable scratch and synchronous batch buffers retained after peak workloads.
    ///
    /// This does not affect pending split-phase submissions, which own independent buffers. Available
    /// split-phase readback buffers are also released.
    /// Pipelines remain cached; bind groups tied to released buffers are cleared.
    /// Returns the estimated buffer capacity released.
    pub fn trim_memory_pools(&mut self) -> u64 {
        let released = self.retained_buffer_bytes();
        self.bind_groups.clear();
        self.scratch = None;
        self.batch_slots.clear();
        if let Ok(mut pool) = self.readback_pool.lock() {
            pool.clear();
        }
        if let Ok(mut pool) = self.submission_pool.lock() {
            pool.clear();
        }
        released
    }

    /// Execute the built-in affine transform, retaining GPU allocations between calls.
    pub fn transform(&mut self, input: &[f32], scale: f32, bias: f32) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        if input.len() > u32::MAX as usize {
            bail!("Input exceeds shader indexing limit");
        }
        let params = Params {
            count: input.len() as u32,
            scale,
            bias,
            pad: 0,
        };
        self.run_f32_kernel(
            TRANSFORM_SHADER,
            "main",
            input,
            bytemuck::bytes_of(&params),
            (input.len() as u32).div_ceil(256),
        )
    }

    /// Compile and cache a WGSL compute pipeline before it is needed for execution.
    ///
    /// Call this during application startup or a loading screen to move pipeline
    /// creation away from a latency-sensitive first dispatch.
    pub fn prewarm_f32_kernel(&mut self, shader_source: &str, entry_point: &str) -> Result<()> {
        let key = (shader_source.to_owned(), entry_point.to_owned());
        if let std::collections::hash_map::Entry::Vacant(entry) = self.pipelines.entry(key) {
            let shader = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("user-compute-shader"),
                    source: wgpu::ShaderSource::Wgsl(shader_source.into()),
                });
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("cached-user-compute-pipeline"),
                    layout: None,
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
            entry.insert(pipeline);
        }
        Ok(())
    }

    /// Run a caller-supplied WGSL kernel over one f32 input and output buffer.
    ///
    /// Binding contract:
    /// - group 0, binding 0: read-only storage array<f32> input
    /// - group 0, binding 1: read-write storage array<f32> output
    /// - group 0, binding 2: uniform buffer containing caller-defined parameters
    ///
    /// The caller owns bounds checking and workgroup sizing. Uniform data is padded to
    /// a 16-byte boundary. Pipelines are cached by the exact shader source and entry point.
    pub fn run_f32_kernel(
        &mut self,
        shader_source: &str,
        entry_point: &str,
        input: &[f32],
        uniform_data: &[u8],
        workgroups_x: u32,
    ) -> Result<Vec<f32>> {
        if input.is_empty() {
            return Ok(Vec::new());
        }
        if input.len() > u32::MAX as usize {
            bail!("Input exceeds shader indexing limit");
        }
        if workgroups_x == 0 {
            bail!("workgroups_x must be greater than zero");
        }
        if uniform_data.len() > 65_536 {
            bail!("Uniform data exceeds the portable 64 KiB limit");
        }
        if !uniform_data.len().is_multiple_of(4) {
            bail!("Uniform data length must be a multiple of 4 bytes");
        }

        let byte_len = std::mem::size_of_val(input) as u64;
        let limits = self.device.limits();
        if byte_len > limits.max_storage_buffer_binding_size {
            bail!("Input exceeds the device storage-buffer binding limit");
        }
        if workgroups_x > limits.max_compute_workgroups_per_dimension {
            bail!("workgroups_x exceeds the device dispatch limit");
        }
        let uniform_len = (uniform_data.len() as u64).max(16).next_multiple_of(16);
        self.ensure_scratch(byte_len, uniform_len);

        self.prewarm_f32_kernel(shader_source, entry_point)?;
        let key = (shader_source.to_owned(), entry_point.to_owned());
        let pipeline = self.pipelines.get(&key).expect("pipeline was inserted");
        let buffers = self
            .scratch
            .as_ref()
            .expect("scratch buffers were allocated");

        self.queue
            .write_buffer(&buffers.input, 0, bytemuck::cast_slice(input));
        let mut padded_uniform = vec![0_u8; uniform_len as usize];
        padded_uniform[..uniform_data.len()].copy_from_slice(uniform_data);
        self.queue.write_buffer(&buffers.params, 0, &padded_uniform);

        if let std::collections::hash_map::Entry::Vacant(entry) =
            self.bind_groups.entry(key.clone())
        {
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cached-user-kernel-bind-group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.params.as_entire_binding(),
                    },
                ],
            });
            entry.insert(bind_group);
        }
        let bind_group = self.bind_groups.get(&key).expect("bind group was inserted");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("user-kernel-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("user-kernel-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&buffers.output, 0, &buffers.readback, 0, byte_len);
        let submission_index = self.queue.submit(Some(encoder.finish()));

        let slice = buffers.readback.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index,
                timeout: None,
            })
            .context("GPU poll failed")?;
        rx.recv()
            .context("GPU readback callback dropped")?
            .context("GPU readback mapping failed")?;

        let mapped = slice
            .get_mapped_range()
            .context("GPU readback range failed")?;
        let result = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
        drop(mapped);
        buffers.readback.unmap();
        Ok(result)
    }

    /// Execute independent kernels in one command submission and wait/read back once.
    ///
    /// Batch slots retain their GPU buffers and bind groups between calls. A slot grows
    /// only when a later job needs more storage; growing a slot invalidates its bind groups.
    /// Empty inputs produce empty outputs and are omitted from the GPU submission.
    pub fn run_f32_kernels(&mut self, jobs: &[F32KernelJob<'_>]) -> Result<Vec<Vec<f32>>> {
        let mut outputs = vec![Vec::new(); jobs.len()];

        // Validate the entire batch and compile all pipelines before allocating resources.
        for job in jobs {
            if job.input.is_empty() {
                continue;
            }
            if job.input.len() > u32::MAX as usize {
                bail!("Input exceeds shader indexing limit");
            }
            if job.workgroups_x == 0 {
                bail!("workgroups_x must be greater than zero");
            }
            if job.uniform_data.len() > 65_536 {
                bail!("Uniform data exceeds the portable 64 KiB limit");
            }
            if !job.uniform_data.len().is_multiple_of(4) {
                bail!("Uniform data length must be a multiple of 4 bytes");
            }
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let limits = self.device.limits();
            if byte_len > limits.max_storage_buffer_binding_size {
                bail!("Input exceeds the device storage-buffer binding limit");
            }
            if job.workgroups_x > limits.max_compute_workgroups_per_dimension {
                bail!("workgroups_x exceeds the device dispatch limit");
            }
            self.prewarm_f32_kernel(job.shader_source, job.entry_point)?;
        }

        // Prepare stable per-position slots. The same batch shape can reuse all allocations.
        for (slot_index, job) in jobs.iter().enumerate() {
            if job.input.is_empty() {
                continue;
            }
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let uniform_len = (job.uniform_data.len() as u64).max(16).next_multiple_of(16);
            self.ensure_batch_slot(slot_index, byte_len, uniform_len);
            let slot = &mut self.batch_slots[slot_index];
            self.queue
                .write_buffer(&slot.input, 0, bytemuck::cast_slice(job.input));
            let mut padded_uniform = vec![0_u8; uniform_len as usize];
            padded_uniform[..job.uniform_data.len()].copy_from_slice(job.uniform_data);
            self.queue.write_buffer(&slot.params, 0, &padded_uniform);

            let key = (job.shader_source.to_owned(), job.entry_point.to_owned());
            if !slot.bind_groups.contains_key(&key) {
                let pipeline = self.pipelines.get(&key).expect("pipeline was prewarmed");
                let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cached-batch-kernel-bind-group"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slot.input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: slot.output.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: slot.params.as_entire_binding(),
                        },
                    ],
                });
                slot.bind_groups.insert(key, bind_group);
            }
        }

        if jobs.iter().all(|job| job.input.is_empty()) {
            return Ok(outputs);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("batched-kernel-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("batched-kernel-pass"),
                timestamp_writes: None,
            });
            for (slot_index, job) in jobs.iter().enumerate() {
                if job.input.is_empty() {
                    continue;
                }
                let key = (job.shader_source.to_owned(), job.entry_point.to_owned());
                let slot = &self.batch_slots[slot_index];
                let pipeline = self.pipelines.get(&key).expect("pipeline remains cached");
                let bind_group = slot.bind_groups.get(&key).expect("bind group was created");
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(job.workgroups_x, 1, 1);
            }
        }
        for (slot_index, job) in jobs.iter().enumerate() {
            if job.input.is_empty() {
                continue;
            }
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let slot = &self.batch_slots[slot_index];
            encoder.copy_buffer_to_buffer(&slot.output, 0, &slot.readback, 0, byte_len);
        }
        let submission_index = self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        let active_count = jobs.iter().filter(|job| !job.input.is_empty()).count();
        for (slot_index, job) in jobs.iter().enumerate() {
            if job.input.is_empty() {
                continue;
            }
            let tx = tx.clone();
            let byte_len = std::mem::size_of_val(job.input) as u64;
            self.batch_slots[slot_index]
                .readback
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send((slot_index, result));
                });
        }
        drop(tx);
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index,
                timeout: None,
            })
            .context("GPU batch poll failed")?;

        for _ in 0..active_count {
            let (slot_index, result) = rx.recv().context("GPU batch readback callback dropped")?;
            result.context("GPU batch readback mapping failed")?;
            let job = &jobs[slot_index];
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let slot = &self.batch_slots[slot_index];
            let mapped = slot
                .readback
                .slice(..byte_len)
                .get_mapped_range()
                .context("GPU batch readback range failed")?;
            outputs[slot_index] = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
            drop(mapped);
            self.batch_slots[slot_index].readback.unmap();
        }
        Ok(outputs)
    }

    /// Submit independent kernels without waiting for GPU completion or mapping results.
    ///
    /// Callers may perform CPU work or submit another batch before calling
    /// `read_f32_kernels`. Each pending batch owns its readback buffers, allowing
    /// multiple batches to remain in flight safely. This split-phase API allocates
    /// per-submission buffers; use `run_f32_kernels` when pooled allocation reuse
    /// and immediate results are more important than overlapping work.
    pub fn submit_f32_kernels(
        &mut self,
        jobs: &[F32KernelJob<'_>],
    ) -> Result<PendingF32KernelBatch> {
        let active_count = jobs.iter().filter(|job| !job.input.is_empty()).count();
        if active_count == 0 {
            return Ok(PendingF32KernelBatch {
                readbacks: std::iter::repeat_with(|| None).take(jobs.len()).collect(),
                readback_pool: Arc::clone(&self.readback_pool),
                _permit: None,
            });
        }

        // Validate the full batch and account for per-submission buffer allocations.
        let mut reserved_bytes = 0_u64;
        for job in jobs {
            if job.input.is_empty() {
                continue;
            }
            if job.input.len() > u32::MAX as usize {
                bail!("Input exceeds shader indexing limit");
            }
            if job.workgroups_x == 0 {
                bail!("workgroups_x must be greater than zero");
            }
            if job.uniform_data.len() > 65_536 {
                bail!("Uniform data exceeds the portable 64 KiB limit");
            }
            if !job.uniform_data.len().is_multiple_of(4) {
                bail!("Uniform data length must be a multiple of 4 bytes");
            }
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let limits = self.device.limits();
            if byte_len > limits.max_storage_buffer_binding_size {
                bail!("Input exceeds the device storage-buffer binding limit");
            }
            if job.workgroups_x > limits.max_compute_workgroups_per_dimension {
                bail!("workgroups_x exceeds the device dispatch limit");
            }
            let uniform_len = (job.uniform_data.len() as u64).max(16).next_multiple_of(16);
            // Account for the actual capacities of reusable buffers, not only the
            // requested length. Pool entries may be larger than this job.
            let (submission_capacity, uniform_capacity) = {
                let pool = self
                    .submission_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GPU submission pool mutex poisoned"))?;
                pool.iter()
                    .filter(|item| {
                        item.capacity_bytes >= byte_len && item.uniform_capacity >= uniform_len
                    })
                    .min_by_key(|item| {
                        item.capacity_bytes
                            .saturating_mul(2)
                            .saturating_add(item.uniform_capacity)
                    })
                    .map(|item| (item.capacity_bytes, item.uniform_capacity))
                    .unwrap_or((byte_len, uniform_len))
            };
            let readback_capacity = {
                let pool = self
                    .readback_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GPU readback pool mutex poisoned"))?;
                best_fit_buffer_index(pool.iter().map(wgpu::Buffer::size), byte_len)
                    .map(|index| pool[index].size())
                    .unwrap_or(byte_len)
            };
            let job_bytes = submission_capacity
                .checked_mul(2)
                .and_then(|bytes| bytes.checked_add(uniform_capacity))
                .and_then(|bytes| bytes.checked_add(readback_capacity))
                .context("in-flight GPU buffer size accounting overflow")?;
            reserved_bytes = reserved_bytes
                .checked_add(job_bytes)
                .context("in-flight GPU batch size accounting overflow")?;
            self.prewarm_f32_kernel(job.shader_source, job.entry_point)?;
        }

        let permit = InFlightPermit::try_acquire(
            Arc::clone(&self.in_flight_batches),
            Arc::clone(&self.in_flight_bytes),
            self.max_in_flight_batches,
            self.max_in_flight_bytes,
            reserved_bytes,
        )?;
        let mut readbacks = Vec::with_capacity(jobs.len());
        let mut resources = Vec::with_capacity(jobs.len());

        for job in jobs {
            if job.input.is_empty() {
                readbacks.push(None);
                resources.push(None);
                continue;
            }
            let byte_len = std::mem::size_of_val(job.input) as u64;
            let uniform_len = (job.uniform_data.len() as u64).max(16).next_multiple_of(16);
            let pooled = {
                let mut pool = self
                    .submission_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GPU submission pool mutex poisoned"))?;
                let index = pool
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| {
                        item.capacity_bytes >= byte_len && item.uniform_capacity >= uniform_len
                    })
                    .min_by_key(|(_, item)| {
                        item.capacity_bytes
                            .saturating_mul(2)
                            .saturating_add(item.uniform_capacity)
                    })
                    .map(|(index, _)| index);
                index.map(|index| pool.swap_remove(index))
            };
            if pooled.is_some() {
                self.submission_pool_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.submission_pool_misses.fetch_add(1, Ordering::Relaxed);
            }
            let buffers = pooled.unwrap_or_else(|| SubmissionBuffers {
                capacity_bytes: byte_len,
                uniform_capacity: uniform_len,
                input: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pooled-in-flight-kernel-input"),
                    size: byte_len,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                output: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pooled-in-flight-kernel-output"),
                    size: byte_len,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                params: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pooled-in-flight-kernel-params"),
                    size: uniform_len,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            });
            let input = &buffers.input;
            let output = &buffers.output;
            let params = &buffers.params;
            let pooled_readback = {
                let mut pool = self
                    .readback_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("GPU readback pool mutex poisoned"))?;
                best_fit_buffer_index(pool.iter().map(|buffer| buffer.size()), byte_len)
                    .map(|index| pool.swap_remove(index))
            };
            if pooled_readback.is_some() {
                self.readback_pool_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.readback_pool_misses.fetch_add(1, Ordering::Relaxed);
            }
            let readback = pooled_readback.unwrap_or_else(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pooled-in-flight-kernel-readback"),
                    size: byte_len,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            });
            self.queue
                .write_buffer(input, 0, bytemuck::cast_slice(job.input));
            let mut padded_uniform = vec![0_u8; uniform_len as usize];
            padded_uniform[..job.uniform_data.len()].copy_from_slice(job.uniform_data);
            self.queue.write_buffer(params, 0, &padded_uniform);

            let key = (job.shader_source.to_owned(), job.entry_point.to_owned());
            let pipeline = self.pipelines.get(&key).expect("pipeline was prewarmed");
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("in-flight-kernel-bind-group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            });
            readbacks.push(Some((readback, job.input.len())));
            resources.push(Some((buffers, bind_group)));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("in-flight-kernel-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("in-flight-kernel-pass"),
                timestamp_writes: None,
            });
            for (job, resource) in jobs.iter().zip(&resources) {
                if let Some((_, bind_group)) = resource {
                    let key = (job.shader_source.to_owned(), job.entry_point.to_owned());
                    let pipeline = self.pipelines.get(&key).expect("pipeline remains cached");
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(job.workgroups_x, 1, 1);
                }
            }
        }
        for ((job, resource), readback) in jobs.iter().zip(&resources).zip(&readbacks) {
            if let (Some((buffers, _)), Some((readback, _))) = (resource, readback) {
                let byte_len = std::mem::size_of_val(job.input) as u64;
                encoder.copy_buffer_to_buffer(&buffers.output, 0, readback, 0, byte_len);
            }
        }
        self.queue.submit(Some(encoder.finish()));
        // Keep the reservation until both the GPU has finished and the caller has
        // collected or dropped the pending readbacks. Dropping a pending batch early
        // must not allow replacement submissions to exceed the memory budget while
        // the original commands are still executing.
        let permit = Arc::new(permit);
        let completion_permit = Arc::clone(&permit);
        let submission_pool = Arc::clone(&self.submission_pool);
        let pool_limit = Arc::clone(&self.max_submission_pool_bytes);
        let pool_returns = Arc::clone(&self.submission_pool_returns);
        let pool_evictions = Arc::clone(&self.submission_pool_evictions);
        self.queue.on_submitted_work_done(move || {
            let Ok(mut pool) = submission_pool.lock() else {
                return;
            };
            for resource in resources.into_iter().flatten() {
                let (buffers, bind_group) = resource;
                drop(bind_group);
                let bytes = buffers
                    .capacity_bytes
                    .saturating_mul(2)
                    .saturating_add(buffers.uniform_capacity);
                let retained = pool.iter().fold(0_u64, |total, item| {
                    total
                        .saturating_add(item.capacity_bytes.saturating_mul(2))
                        .saturating_add(item.uniform_capacity)
                });
                if can_retain_buffer(retained, bytes, pool_limit.load(Ordering::Acquire)) {
                    pool.push(buffers);
                    pool_returns.fetch_add(1, Ordering::Relaxed);
                } else {
                    pool_evictions.fetch_add(1, Ordering::Relaxed);
                }
            }
            // Release the in-flight reservation only after returned buffers are
            // either retained by the pool or dropped because the pool is full.
            drop(completion_permit);
        });
        // Readback buffers remain owned by PendingF32KernelBatch until collection or drop.
        Ok(PendingF32KernelBatch {
            readbacks,
            readback_pool: Arc::clone(&self.readback_pool),
            _permit: Some(permit),
        })
    }

    /// Wait for a previously submitted batch and collect its outputs in job order.
    ///
    /// This convenience method blocks the calling thread. Async applications should use
    /// `read_f32_kernels_async` so the executor can schedule other work while the GPU runs.
    pub fn read_f32_kernels(&self, pending: PendingF32KernelBatch) -> Result<Vec<Vec<f32>>> {
        pollster::block_on(self.read_f32_kernels_async(pending))
    }

    /// Asynchronously wait for a submitted batch and collect its outputs in job order.
    ///
    /// The future drives wgpu's non-blocking device poll and yields while GPU work is pending.
    /// It does not occupy a thread waiting for the submission to finish.
    pub async fn read_f32_kernels_async(
        &self,
        pending: PendingF32KernelBatch,
    ) -> Result<Vec<Vec<f32>>> {
        use std::future::poll_fn;
        use std::sync::{Arc, Mutex};
        use std::task::Waker;

        let active_count = pending
            .readbacks
            .iter()
            .filter(|item| item.is_some())
            .count();
        let (tx, rx) = std::sync::mpsc::channel();
        let waker = Arc::new(Mutex::new(None::<Waker>));

        for (index, item) in pending.readbacks.iter().enumerate() {
            if let Some((buffer, elements)) = item {
                let tx = tx.clone();
                let callback_waker = Arc::clone(&waker);
                let byte_len = (*elements * std::mem::size_of::<f32>()) as u64;
                buffer
                    .slice(..byte_len)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = tx.send((index, result));
                        if let Some(waker) = callback_waker
                            .lock()
                            .expect("GPU readback waker mutex poisoned")
                            .take()
                        {
                            waker.wake();
                        }
                    });
            }
        }
        drop(tx);

        let mut mapped = Vec::with_capacity(active_count);
        while mapped.len() < active_count {
            let index = poll_fn(|context| {
                *waker.lock().expect("GPU readback waker mutex poisoned") =
                    Some(context.waker().clone());

                if let Err(error) = self.device.poll(wgpu::PollType::Poll) {
                    return std::task::Poll::Ready(Err(anyhow::anyhow!(
                        "GPU pending batch poll failed: {error}"
                    )));
                }

                match rx.try_recv() {
                    Ok((index, result)) => std::task::Poll::Ready(
                        result
                            .context("GPU pending readback mapping failed")
                            .map(|()| index),
                    ),
                    Err(std::sync::mpsc::TryRecvError::Empty) => std::task::Poll::Pending,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        std::task::Poll::Ready(Err(anyhow::anyhow!(
                            "GPU pending readback callback channel disconnected"
                        )))
                    }
                }
            })
            .await?;
            mapped.push(index);
        }

        let mut outputs = vec![Vec::new(); pending.readbacks.len()];
        let readback_pool = Arc::clone(&pending.readback_pool);
        let readback_pool_returns = Arc::clone(&self.readback_pool_returns);
        let readback_pool_evictions = Arc::clone(&self.readback_pool_evictions);
        let mapped_indices: std::collections::HashSet<_> = mapped.into_iter().collect();
        for (index, item) in pending.readbacks.into_iter().enumerate() {
            if let Some((buffer, elements)) = item {
                if mapped_indices.contains(&index) {
                    let byte_len = (elements * std::mem::size_of::<f32>()) as u64;
                    let view = buffer
                        .slice(..byte_len)
                        .get_mapped_range()
                        .context("GPU pending readback range failed")?;
                    outputs[index] = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
                    drop(view);
                    buffer.unmap();
                    let mut pool = readback_pool
                        .lock()
                        .map_err(|_| anyhow::anyhow!("GPU readback pool mutex poisoned"))?;
                    let retained = pool
                        .iter()
                        .fold(0_u64, |total, item| total.saturating_add(item.size()));
                    if can_retain_buffer(retained, buffer.size(), self.max_readback_pool_bytes) {
                        pool.push(buffer);
                        readback_pool_returns.fetch_add(1, Ordering::Relaxed);
                    } else {
                        readback_pool_evictions.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        Ok(outputs)
    }

    fn ensure_batch_slot(
        &mut self,
        slot_index: usize,
        required_bytes: u64,
        required_uniform_bytes: u64,
    ) {
        while self.batch_slots.len() <= slot_index {
            self.batch_slots
                .push(self.create_batch_slot(required_bytes, required_uniform_bytes));
        }
        let slot = &self.batch_slots[slot_index];
        if slot.capacity_bytes >= required_bytes && slot.uniform_capacity >= required_uniform_bytes
        {
            return;
        }

        let capacity_bytes = slot
            .capacity_bytes
            .max(required_bytes)
            .next_power_of_two()
            .max(4);
        let uniform_capacity = slot
            .uniform_capacity
            .max(required_uniform_bytes)
            .next_power_of_two()
            .max(16);
        self.batch_slots[slot_index] = self.create_batch_slot(capacity_bytes, uniform_capacity);
    }

    fn create_batch_slot(&self, capacity_bytes: u64, uniform_capacity: u64) -> BatchSlot {
        let input = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pooled-batch-input"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pooled-batch-output"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pooled-batch-params"),
            size: uniform_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pooled-batch-readback"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        BatchSlot {
            capacity_bytes,
            uniform_capacity,
            input,
            output,
            params,
            readback,
            bind_groups: HashMap::new(),
        }
    }

    fn ensure_scratch(&mut self, required_bytes: u64, required_uniform_bytes: u64) {
        if self.scratch.as_ref().is_some_and(|buffers| {
            buffers.capacity_bytes >= required_bytes
                && buffers.params.size() >= required_uniform_bytes
        }) {
            return;
        }

        let capacity_bytes = self
            .scratch
            .as_ref()
            .map_or(required_bytes, |buffers| {
                buffers.capacity_bytes.max(required_bytes)
            })
            .next_power_of_two()
            .max(4);
        let uniform_capacity = self
            .scratch
            .as_ref()
            .map_or(required_uniform_bytes, |buffers| {
                buffers.params.size().max(required_uniform_bytes)
            })
            .next_power_of_two()
            .max(16);

        let input = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reusable-input"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reusable-output"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reusable-params"),
            size: uniform_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reusable-readback"),
            size: capacity_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.bind_groups.clear();
        self.scratch = Some(ScratchBuffers {
            capacity_bytes,
            input,
            output,
            params,
            readback,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{InFlightPermit, best_fit_buffer_index, can_retain_buffer};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[test]
    fn in_flight_permits_enforce_limit_and_release_on_drop() {
        let counter = Arc::new(AtomicUsize::new(0));
        let bytes_counter = Arc::new(AtomicU64::new(0));
        let acquire = || {
            InFlightPermit::try_acquire(
                Arc::clone(&counter),
                Arc::clone(&bytes_counter),
                2,
                100,
                40,
            )
        };
        let first = acquire().unwrap();
        let second = acquire().unwrap();
        assert_eq!(counter.load(Ordering::Acquire), 2);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 80);
        assert!(acquire().is_err());
        assert!(
            InFlightPermit::try_acquire(
                Arc::clone(&counter),
                Arc::clone(&bytes_counter),
                3,
                100,
                30,
            )
            .is_err()
        );
        assert_eq!(counter.load(Ordering::Acquire), 2);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 80);

        drop(first);
        assert_eq!(counter.load(Ordering::Acquire), 1);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 40);
        let third = acquire().unwrap();
        drop(second);
        drop(third);
        assert_eq!(counter.load(Ordering::Acquire), 0);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 0);
    }

    #[test]
    fn in_flight_reservation_waits_for_completion_and_pending_release() {
        let counter = Arc::new(AtomicUsize::new(0));
        let bytes_counter = Arc::new(AtomicU64::new(0));
        let permit = Arc::new(
            InFlightPermit::try_acquire(
                Arc::clone(&counter),
                Arc::clone(&bytes_counter),
                1,
                100,
                64,
            )
            .unwrap(),
        );
        let completion_lease = Arc::clone(&permit);

        // Dropping the pending result alone cannot release the reservation while
        // the queue completion callback still owns its lease.
        drop(permit);
        assert_eq!(counter.load(Ordering::Acquire), 1);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 64);

        drop(completion_lease);
        assert_eq!(counter.load(Ordering::Acquire), 0);
        assert_eq!(bytes_counter.load(Ordering::Acquire), 0);
    }

    #[test]
    fn readback_pool_respects_retention_budget() {
        assert!(can_retain_buffer(0, 64, 64));
        assert!(can_retain_buffer(32, 32, 64));
        assert!(!can_retain_buffer(32, 33, 64));
        assert!(!can_retain_buffer(u64::MAX, 1, u64::MAX));
    }

    #[test]
    fn readback_pool_selects_smallest_sufficient_buffer() {
        assert_eq!(
            best_fit_buffer_index([128, 32, 64, 256].into_iter(), 48),
            Some(2)
        );
        assert_eq!(best_fit_buffer_index([16, 32].into_iter(), 64), None);
        assert_eq!(best_fit_buffer_index([64, 64, 64].into_iter(), 64), Some(0));
    }

    #[test]
    fn bundled_square_shader_is_valid_wgsl() {
        let source = include_str!("../../../examples/square.wgsl");
        let module = naga::front::wgsl::parse_str(source).expect("example WGSL should parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("example WGSL should validate");
    }

    #[test]
    fn bundled_square_root_shader_is_valid_wgsl() {
        let source = include_str!("../../../examples/sqrt.wgsl");
        let module = naga::front::wgsl::parse_str(source).expect("square-root WGSL should parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("square-root WGSL should validate");
    }
}
