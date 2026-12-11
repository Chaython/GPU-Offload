use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use gpuw_core::{
    CpuExecutor, ExecutionTarget, Transform, WorkloadExecutor, make_input, square, square_root,
};
#[cfg(any(feature = "gpu", test))]
use serde::{Deserialize, Serialize};
#[cfg(feature = "gpu")]
use std::fs;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
#[command(name = "gpuw", about = "CPU/GPU workload execution prototype")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Info,
    RunKernel {
        #[arg(long)]
        shader: PathBuf,
        #[arg(long, default_value = "main")]
        entry: String,
        #[arg(long, default_value_t = 1_000_000)]
        elements: usize,
        #[arg(long, default_value_t = 256)]
        workgroup_size: u32,
    },
    BenchBatch {
        /// Number of independent jobs in each batch.
        #[arg(long, default_value_t = 8)]
        jobs: usize,
        #[arg(long, default_value_t = 262_144)]
        elements: usize,
        /// Number of timed repetitions after warm-up.
        #[arg(long, default_value_t = 5)]
        iterations: usize,
        /// Maximum split-phase batches submitted before collecting results.
        #[arg(long, default_value_t = 3)]
        in_flight: usize,
        /// Maximum estimated memory reserved by pending GPU batches, in MiB.
        #[arg(long, default_value_t = 256)]
        in_flight_mib: u64,
        /// Maximum reusable split-phase submission buffer capacity, in MiB (0 disables retention).
        #[arg(long, default_value_t = 64)]
        submission_pool_mib: u64,
    },
    /// Measure CPU/GPU crossover for a built-in workload on this adapter.
    Calibrate {
        /// First workload size in f32 elements.
        #[arg(long, default_value_t = 1_024)]
        min_elements: usize,
        /// Largest workload size in f32 elements; sizes double until this bound.
        #[arg(long, default_value_t = 4_194_304)]
        max_elements: usize,
        /// Workload to calibrate; profiles are stored independently.
        #[arg(long, value_enum, default_value_t = Workload::Affine)]
        workload: Workload,
        /// Timed repetitions per backend and size (median is reported).
        #[arg(long, default_value_t = 7)]
        iterations: usize,
        #[arg(long, default_value_t = 2.0)]
        scale: f32,
        #[arg(long, default_value_t = 1.0)]
        bias: f32,
    },
    Bench {
        #[arg(long, value_enum, default_value_t = Target::Auto)]
        target: Target,
        /// Workload whose matching calibration profile controls auto selection.
        #[arg(long, value_enum, default_value_t = Workload::Affine)]
        workload: Workload,
        #[arg(long, default_value_t = 1_000_000)]
        elements: usize,
        #[arg(long, default_value_t = 2.0)]
        scale: f32,
        #[arg(long, default_value_t = 1.0)]
        bias: f32,
        /// Number of timed executions after one warm-up execution.
        #[arg(long, default_value_t = 5)]
        iterations: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Workload {
    Affine,
    Square,
    Sqrt,
}

#[derive(Clone, Copy)]
struct WorkloadDescriptor {
    spec: gpuw_core::WorkloadSpec,
    #[cfg(feature = "gpu")]
    gpu: GpuWorkload,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
enum GpuWorkload {
    AffineTransform,
    Wgsl {
        source: &'static str,
        entry: &'static str,
        workgroup_size: u32,
    },
}

fn affine_cpu(input: &[f32], scale: f32, bias: f32) -> Vec<f32> {
    Transform { scale, bias }.apply(input)
}

fn square_cpu(input: &[f32], _scale: f32, _bias: f32) -> Vec<f32> {
    square(input)
}

fn sqrt_cpu(input: &[f32], _scale: f32, _bias: f32) -> Vec<f32> {
    square_root(input)
}

const AFFINE_WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    spec: gpuw_core::WorkloadSpec::new("affine-f32-v1", affine_cpu),
    #[cfg(feature = "gpu")]
    gpu: GpuWorkload::AffineTransform,
};

const SQUARE_WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    spec: gpuw_core::WorkloadSpec::new("square-f32-v1", square_cpu),
    #[cfg(feature = "gpu")]
    gpu: GpuWorkload::Wgsl {
        source: include_str!("../../../examples/square.wgsl"),
        entry: "main",
        workgroup_size: 256,
    },
};

const SQRT_WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    spec: gpuw_core::WorkloadSpec::new("sqrt-f32-v1", sqrt_cpu),
    #[cfg(feature = "gpu")]
    gpu: GpuWorkload::Wgsl {
        source: include_str!("../../../examples/sqrt.wgsl"),
        entry: "main",
        workgroup_size: 256,
    },
};

impl Workload {
    fn descriptor(self) -> &'static WorkloadDescriptor {
        match self {
            Self::Affine => &AFFINE_WORKLOAD,
            Self::Square => &SQUARE_WORKLOAD,
            Self::Sqrt => &SQRT_WORKLOAD,
        }
    }

    fn profile_id(self) -> &'static str {
        self.descriptor().spec.profile_id()
    }

    fn apply_cpu(self, input: &[f32], scale: f32, bias: f32) -> Vec<f32> {
        let mut executor = CpuExecutor;
        executor
            .execute(self.descriptor().spec, input, scale, bias)
            .unwrap_or_else(|never| match never {})
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Target {
    Cpu,
    Gpu,
    Auto,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Info => {
            println!("GPU-Offload 0.1.0");
            #[cfg(feature = "gpu")]
            {
                let gpu = gpuw_backend_wgpu::WgpuBackend::new()?;
                println!("GPU adapter: {}", gpu.adapter_name());
            }
            #[cfg(not(feature = "gpu"))]
            println!("GPU backend not compiled. Rebuild with --features gpu.");
        }
        Command::RunKernel {
            shader,
            entry,
            elements,
            workgroup_size,
        } => {
            if workgroup_size == 0 {
                bail!("Workgroup size must be greater than zero");
            }
            #[cfg(feature = "gpu")]
            {
                if elements > u32::MAX as usize {
                    bail!("Element count exceeds the shader indexing limit");
                }
                let source = fs::read_to_string(&shader)?;
                let input = make_input(elements);
                // The example CLI ABI places element count in the first uniform u32.
                let uniform = [elements as u32, 0, 0, 0];
                let workgroups = (elements as u32).div_ceil(workgroup_size);
                let mut backend = gpuw_backend_wgpu::WgpuBackend::new()?;
                let output = backend.run_f32_kernel(
                    &source,
                    &entry,
                    &input,
                    bytemuck::cast_slice(&uniform),
                    workgroups,
                )?;
                println!("adapter: {}", backend.adapter_name());
                println!("shader: {}", shader.display());
                println!("elements: {}", output.len());
                println!("first outputs: {:?}", &output[..output.len().min(8)]);
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (shader, entry, elements, workgroup_size);
                bail!("GPU kernel execution requires --features gpu");
            }
        }
        Command::BenchBatch {
            jobs,
            elements,
            iterations,
            in_flight,
            in_flight_mib,
            submission_pool_mib,
        } => {
            if jobs == 0 || iterations == 0 || in_flight == 0 || in_flight_mib == 0 {
                bail!("Jobs, iterations, in-flight batches and in-flight MiB must be at least 1");
            }
            if elements > u32::MAX as usize {
                bail!("Element count exceeds the shader indexing limit");
            }
            #[cfg(feature = "gpu")]
            {
                let shader = include_str!("../../../examples/square.wgsl");
                let input = make_input(elements);
                let uniform = [elements as u32, 0, 0, 0];
                let uniform_bytes = bytemuck::cast_slice(&uniform);
                let workgroups = (elements as u32).div_ceil(256);
                let mut backend = gpuw_backend_wgpu::WgpuBackend::new()?;
                let batch_jobs: Vec<_> = (0..jobs)
                    .map(|_| gpuw_backend_wgpu::F32KernelJob {
                        shader_source: shader,
                        entry_point: "main",
                        input: &input,
                        uniform_data: uniform_bytes,
                        workgroups_x: workgroups,
                    })
                    .collect();

                // Warm each path so compilation and initial buffer growth are excluded.
                for job in &batch_jobs {
                    let _ = backend.run_f32_kernel(
                        job.shader_source,
                        job.entry_point,
                        job.input,
                        job.uniform_data,
                        job.workgroups_x,
                    )?;
                }
                let warm_batch = backend.run_f32_kernels(&batch_jobs)?;
                verify_square_output(&warm_batch[0], &input)?;
                backend.set_max_in_flight_batches(in_flight)?;
                let in_flight_bytes = in_flight_mib.checked_mul(1024 * 1024).ok_or_else(|| {
                    anyhow::anyhow!("In-flight MiB budget overflows byte accounting")
                })?;
                backend.set_max_in_flight_bytes(in_flight_bytes)?;
                let submission_pool_bytes = submission_pool_mib
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| {
                        anyhow::anyhow!("Submission-pool MiB budget overflows byte accounting")
                    })?;
                backend.set_max_submission_pool_bytes(submission_pool_bytes);
                let warm_pending = backend.submit_f32_kernels(&batch_jobs)?;
                let warm_outputs = backend.read_f32_kernels(warm_pending)?;
                verify_square_output(&warm_outputs[0], &input)?;

                let single_start = Instant::now();
                for _ in 0..iterations {
                    for job in &batch_jobs {
                        let output = backend.run_f32_kernel(
                            job.shader_source,
                            job.entry_point,
                            job.input,
                            job.uniform_data,
                            job.workgroups_x,
                        )?;
                        verify_square_output(&output, &input)?;
                    }
                }
                let single_elapsed = single_start.elapsed();

                let batch_start = Instant::now();
                for _ in 0..iterations {
                    let outputs = backend.run_f32_kernels(&batch_jobs)?;
                    for output in &outputs {
                        verify_square_output(output, &input)?;
                    }
                }
                let batch_elapsed = batch_start.elapsed();

                // Queue several independent submissions before collecting any result.
                // This measures split-phase overlap without exceeding the configured
                // in-flight limit or allowing unbounded pending allocations.
                let split_start = Instant::now();
                let mut completed_batches = 0usize;
                while completed_batches < iterations {
                    let wave_size = in_flight.min(iterations - completed_batches);
                    let mut pending = Vec::with_capacity(wave_size);
                    for _ in 0..wave_size {
                        pending.push(backend.submit_f32_kernels(&batch_jobs)?);
                    }
                    for submission in pending {
                        let outputs = backend.read_f32_kernels(submission)?;
                        for output in &outputs {
                            verify_square_output(output, &input)?;
                        }
                    }
                    completed_batches += wave_size;
                }
                let split_elapsed = split_start.elapsed();

                let total_dispatches = jobs * iterations;
                println!("adapter: {}", backend.adapter_name());
                println!("jobs per batch: {jobs}");
                println!("elements per job: {elements}");
                println!("iterations: {iterations} (+ warm-up)");
                println!(
                    "single calls total: {:.3} ms",
                    single_elapsed.as_secs_f64() * 1000.0
                );
                println!(
                    "single calls per dispatch: {:.3} ms",
                    single_elapsed.as_secs_f64() * 1000.0 / total_dispatches as f64
                );
                println!(
                    "pooled batches total: {:.3} ms",
                    batch_elapsed.as_secs_f64() * 1000.0
                );
                println!(
                    "pooled batch per dispatch: {:.3} ms",
                    batch_elapsed.as_secs_f64() * 1000.0 / total_dispatches as f64
                );
                println!(
                    "batch speedup: {:.2}x",
                    single_elapsed.as_secs_f64() / batch_elapsed.as_secs_f64()
                );
                println!(
                    "split-phase batches total: {:.3} ms",
                    split_elapsed.as_secs_f64() * 1000.0
                );
                println!(
                    "split-phase per dispatch: {:.3} ms",
                    split_elapsed.as_secs_f64() * 1000.0 / total_dispatches as f64
                );
                println!(
                    "split-phase speedup vs single calls: {:.2}x",
                    single_elapsed.as_secs_f64() / split_elapsed.as_secs_f64()
                );
                println!("max split-phase batches in flight: {in_flight}");
                println!("max estimated in-flight buffer budget: {in_flight_mib} MiB");
                println!("submission-pool retention budget: {submission_pool_mib} MiB");
                println!(
                    "readback pool: {} buffers, {} bytes retained ({} byte cap)",
                    backend.readback_pool_buffer_count(),
                    backend.readback_pool_bytes(),
                    backend.max_readback_pool_bytes()
                );
                println!(
                    "readback-pool reuse: {} hits, {} misses, {} returned, {} evicted",
                    backend.readback_pool_hits(),
                    backend.readback_pool_misses(),
                    backend.readback_pool_returns(),
                    backend.readback_pool_evictions()
                );
                println!(
                    "split-phase submission pool: {} bytes retained",
                    backend.submission_pool_bytes()
                );
                println!(
                    "submission-pool configured cap: {} bytes",
                    backend.max_submission_pool_bytes()
                );
                println!(
                    "submission-pool reuse: {} hits, {} misses, {} returned, {} evicted",
                    backend.submission_pool_hits(),
                    backend.submission_pool_misses(),
                    backend.submission_pool_returns(),
                    backend.submission_pool_evictions()
                );
                println!(
                    "reusable GPU buffers retained: {} bytes",
                    backend.retained_buffer_bytes()
                );
                println!(
                    "pending GPU reservations after collection: {} batches, {} bytes",
                    backend.in_flight_batch_count(),
                    backend.in_flight_bytes()
                );
                println!("timings include uploads, dispatch, synchronization and readback");
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (
                    jobs,
                    elements,
                    iterations,
                    in_flight,
                    in_flight_mib,
                    submission_pool_mib,
                );
                bail!("Batch benchmarking requires --features gpu");
            }
        }
        Command::Calibrate {
            min_elements,
            max_elements,
            workload,
            iterations,
            scale,
            bias,
        } => {
            if min_elements == 0 || max_elements < min_elements || iterations == 0 {
                bail!(
                    "Calibration requires min-elements > 0, max-elements >= min-elements, and iterations >= 1"
                );
            }
            if max_elements > u32::MAX as usize {
                bail!("Maximum calibration size exceeds the GPU shader indexing limit");
            }
            #[cfg(feature = "gpu")]
            {
                let mut backend = gpuw_backend_wgpu::WgpuBackend::new()?;
                println!("adapter: {}", backend.adapter_name());
                println!("workload: {}", workload.profile_id());
                println!(
                    "calibration: geometric sweep, {} timed repetitions per backend",
                    iterations
                );
                println!("elements,cpu_median_ms,gpu_median_ms,gpu_over_cpu");
                let mut elements = min_elements;
                let mut samples = Vec::new();
                while elements <= max_elements {
                    let input = make_input(elements);
                    let cpu_reference = workload.apply_cpu(&input, scale, bias);
                    let warm_gpu = run_workload_gpu(&mut backend, workload, &input, scale, bias)?;
                    verify_workload_output(workload, &warm_gpu, &cpu_reference)?;

                    // Warm both paths, then alternate measurement order to reduce
                    // systematic CPU-first/GPU-second thermal and scheduling bias.
                    let warm_cpu = workload.apply_cpu(&input, scale, bias);
                    verify_workload_output(workload, &warm_cpu, &cpu_reference)?;
                    let mut cpu_samples = Vec::with_capacity(iterations);
                    let mut gpu_samples = Vec::with_capacity(iterations);
                    for iteration in 0..iterations {
                        if iteration % 2 == 0 {
                            let start = Instant::now();
                            let gpu_output =
                                run_workload_gpu(&mut backend, workload, &input, scale, bias)?;
                            gpu_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                            verify_workload_output(workload, &gpu_output, &cpu_reference)?;

                            let start = Instant::now();
                            let cpu_output = workload.apply_cpu(&input, scale, bias);
                            cpu_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                            verify_workload_output(workload, &cpu_output, &cpu_reference)?;
                        } else {
                            let start = Instant::now();
                            let cpu_output = workload.apply_cpu(&input, scale, bias);
                            cpu_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                            verify_workload_output(workload, &cpu_output, &cpu_reference)?;

                            let start = Instant::now();
                            let gpu_output =
                                run_workload_gpu(&mut backend, workload, &input, scale, bias)?;
                            gpu_samples.push(start.elapsed().as_secs_f64() * 1000.0);
                            verify_workload_output(workload, &gpu_output, &cpu_reference)?;
                        }
                    }
                    let cpu_ms = median(&mut cpu_samples);
                    let gpu_ms = median(&mut gpu_samples);
                    let ratio = gpu_ms / cpu_ms.max(f64::MIN_POSITIVE);
                    println!("{elements},{cpu_ms:.4},{gpu_ms:.4},{ratio:.3}");
                    samples.push(CalibrationSample {
                        elements,
                        cpu_median_ms: cpu_ms,
                        gpu_median_ms: gpu_ms,
                        gpu_over_cpu: ratio,
                    });
                    if elements == max_elements {
                        break;
                    }
                    elements = elements.saturating_mul(2);
                    if elements == 0 {
                        break;
                    }
                    if elements > max_elements && max_elements > min_elements {
                        // Include the requested upper bound even when it is not a power of two.
                        elements = max_elements;
                    }
                }
                let crossover_elements = conservative_crossover(&samples);
                let profile = CalibrationProfile {
                    adapter: backend.adapter_identity().to_owned(),
                    workload: workload.profile_id().to_owned(),
                    samples,
                    crossover_elements,
                };
                save_calibration_profile(&profile)?;
                if let Some(first) = profile.crossover_elements {
                    println!("conservative sampled GPU crossover: {first} elements");
                } else {
                    println!("no stable GPU crossover found; auto will keep this workload on CPU");
                }
                println!(
                    "saved adapter profile: {}",
                    calibration_profile_path()?.display()
                );
                println!(
                    "timings include CPU scheduling or GPU upload, dispatch, synchronization and readback; adapter/device and first-use initialization are excluded"
                );
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (
                    min_elements,
                    max_elements,
                    workload,
                    iterations,
                    scale,
                    bias,
                );
                bail!("Calibration requires --features gpu");
            }
        }
        Command::Bench {
            target,
            workload,
            elements,
            scale,
            bias,
            iterations,
        } => {
            if iterations == 0 {
                bail!("Iterations must be at least 1");
            }

            let input = make_input(elements);
            if elements > u32::MAX as usize {
                bail!("Element count exceeds the GPU shader indexing limit");
            }
            let requested = match target {
                Target::Cpu => ExecutionTarget::Cpu,
                Target::Gpu => ExecutionTarget::Gpu,
                Target::Auto => ExecutionTarget::Auto,
            };
            #[cfg(feature = "gpu")]
            let (use_gpu, mut gpu_backend) = match requested {
                ExecutionTarget::Cpu => (false, None),
                ExecutionTarget::Gpu => (true, Some(gpuw_backend_wgpu::WgpuBackend::new()?)),
                ExecutionTarget::Auto => match gpuw_backend_wgpu::WgpuBackend::new() {
                    Err(error) => {
                        println!("auto: using CPU; GPU backend unavailable: {error:#}");
                        (false, None)
                    }
                    Ok(backend) => {
                        let profile = match load_calibration_profile(
                            backend.adapter_identity(),
                            workload.profile_id(),
                        ) {
                            Ok(profile) => profile,
                            Err(error) => {
                                eprintln!("Ignoring unreadable calibration profile: {error:#}");
                                None
                            }
                        };
                        let threshold = profile.and_then(|item| item.crossover_elements);
                        let selected = threshold.is_some_and(|minimum| elements >= minimum);
                        if selected {
                            let minimum = threshold.expect("selected threshold exists");
                            println!(
                                "auto: using calibrated GPU profile for {} (crossover: {} elements)",
                                backend.adapter_name(),
                                minimum
                            );
                            (true, Some(backend))
                        } else {
                            println!(
                                "auto: using CPU; no matching calibrated GPU crossover for {} at {elements} elements",
                                backend.adapter_name()
                            );
                            (false, None)
                        }
                    }
                },
            };
            #[cfg(not(feature = "gpu"))]
            let use_gpu = match requested {
                ExecutionTarget::Cpu | ExecutionTarget::Auto => false,
                ExecutionTarget::Gpu => {
                    bail!("GPU target requested but GPU feature is disabled; use --features gpu")
                }
            };

            let _warmup = if use_gpu {
                #[cfg(feature = "gpu")]
                {
                    run_workload_gpu(
                        gpu_backend.as_mut().expect("GPU backend initialized"),
                        workload,
                        &input,
                        scale,
                        bias,
                    )?
                }
                #[cfg(not(feature = "gpu"))]
                {
                    unreachable!()
                }
            } else {
                workload.apply_cpu(&input, scale, bias)
            };

            let start = Instant::now();
            let mut output = Vec::new();
            for _ in 0..iterations {
                output = if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        run_workload_gpu(
                            gpu_backend.as_mut().expect("GPU backend initialized"),
                            workload,
                            &input,
                            scale,
                            bias,
                        )?
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        unreachable!()
                    }
                } else {
                    workload.apply_cpu(&input, scale, bias)
                };
            }
            let elapsed = start.elapsed();

            let reference = workload.apply_cpu(&input, scale, bias);
            if output.len() != reference.len() {
                bail!(
                    "Result length mismatch: expected {}, got {}",
                    reference.len(),
                    output.len()
                );
            }
            let max_error = output
                .iter()
                .zip(&reference)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f32, f32::max);
            if max_error > 1.0e-4 {
                bail!("Result verification failed: max error {max_error}");
            }

            let total_ms = elapsed.as_secs_f64() * 1000.0;
            println!("workload: {}", workload.profile_id());
            println!("target: {}", if use_gpu { "GPU" } else { "CPU (Rayon)" });
            println!("elements: {elements}");
            println!("iterations: {iterations} (+ 1 warm-up)");
            println!("total: {total_ms:.3} ms");
            println!("average: {:.3} ms", total_ms / iterations as f64);
            println!("max error: {max_error:.8}");
        }
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CalibrationSample {
    elements: usize,
    cpu_median_ms: f64,
    gpu_median_ms: f64,
    gpu_over_cpu: f64,
}

#[cfg(any(feature = "gpu", test))]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CalibrationProfile {
    adapter: String,
    workload: String,
    samples: Vec<CalibrationSample>,
    crossover_elements: Option<usize>,
}

#[cfg(any(feature = "gpu", test))]
#[derive(Debug, Default, Serialize, Deserialize)]
struct CalibrationStore {
    version: u32,
    profiles: Vec<CalibrationProfile>,
}

#[cfg(any(feature = "gpu", test))]
fn matching_calibration_profile<'a>(
    profiles: &'a [CalibrationProfile],
    adapter: &str,
    workload: &str,
) -> Option<&'a CalibrationProfile> {
    profiles
        .iter()
        .find(|profile| profile.adapter == adapter && profile.workload == workload)
}

#[cfg(any(feature = "gpu", test))]
fn conservative_crossover(samples: &[CalibrationSample]) -> Option<usize> {
    samples.iter().enumerate().find_map(|(index, sample)| {
        samples[index..]
            .iter()
            .all(|candidate| candidate.gpu_over_cpu <= 0.95)
            .then_some(sample.elements)
    })
}

/// Reject profiles that could cause auto mode to select a backend using
/// malformed, stale, or internally inconsistent measurements.
#[cfg(any(feature = "gpu", test))]
fn validate_calibration_profile(profile: &CalibrationProfile) -> Result<()> {
    if profile.adapter.trim().is_empty() || profile.workload.trim().is_empty() {
        bail!("Calibration profile adapter and workload must not be empty");
    }
    if profile.samples.is_empty() {
        bail!("Calibration profile must contain at least one sample");
    }
    let mut previous_elements = 0;
    for sample in &profile.samples {
        if sample.elements == 0 || sample.elements <= previous_elements {
            bail!("Calibration sample sizes must be positive and strictly increasing");
        }
        previous_elements = sample.elements;
        if !sample.cpu_median_ms.is_finite()
            || sample.cpu_median_ms <= 0.0
            || !sample.gpu_median_ms.is_finite()
            || sample.gpu_median_ms <= 0.0
            || !sample.gpu_over_cpu.is_finite()
            || sample.gpu_over_cpu <= 0.0
        {
            bail!("Calibration timings and ratios must be finite and positive");
        }
        let measured_ratio = sample.gpu_median_ms / sample.cpu_median_ms;
        if !measured_ratio.is_finite() || measured_ratio <= 0.0 {
            bail!("Calibration timing ratio must be finite and positive");
        }
        let tolerance = 1.0e-9_f64.max(measured_ratio.abs() * 1.0e-6);
        if !tolerance.is_finite() || (sample.gpu_over_cpu - measured_ratio).abs() > tolerance {
            bail!("Calibration sample ratio does not match its recorded timings");
        }
    }
    if profile.crossover_elements != conservative_crossover(&profile.samples) {
        bail!("Calibration crossover does not match its recorded samples");
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn calibration_profile_path() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("GPUW_CALIBRATION_FILE") {
        return Ok(PathBuf::from(path));
    }
    #[cfg(windows)]
    let root = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("APPDATA is not set; set GPUW_CALIBRATION_FILE"))?;
    #[cfg(not(windows))]
    let root = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
        .ok_or_else(|| anyhow::anyhow!("No config directory found; set GPUW_CALIBRATION_FILE"))?;
    Ok(root.join("GPU-Offload").join("calibration.json"))
}

#[cfg(feature = "gpu")]
fn load_calibration_profile(adapter: &str, workload: &str) -> Result<Option<CalibrationProfile>> {
    let path = calibration_profile_path()?;
    if !path.exists() {
        return Ok(None);
    }
    let contents = fs::read_to_string(path)?;
    let store: CalibrationStore = serde_json::from_str(&contents)?;
    if store.version != 1 {
        bail!("Unsupported calibration profile version: {}", store.version);
    }
    let profile = matching_calibration_profile(&store.profiles, adapter, workload).cloned();
    if let Some(profile) = &profile {
        validate_calibration_profile(profile)?;
    }
    Ok(profile)
}

#[cfg(feature = "gpu")]
fn save_calibration_profile(profile: &CalibrationProfile) -> Result<()> {
    let path = calibration_profile_path()?;
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Calibration profile path has no parent directory"))?;
    fs::create_dir_all(parent)?;
    let mut store = if path.exists() {
        serde_json::from_slice::<CalibrationStore>(&fs::read(&path)?)?
    } else {
        CalibrationStore {
            version: 1,
            profiles: Vec::new(),
        }
    };
    if store.version != 1 {
        bail!("Unsupported calibration profile version: {}", store.version);
    }
    validate_calibration_profile(profile)?;
    store.profiles.retain(|existing| {
        existing.adapter != profile.adapter || existing.workload != profile.workload
    });
    store.profiles.push(profile.clone());
    fs::write(path, serde_json::to_vec_pretty(&store)?)?;
    Ok(())
}

#[cfg(test)]
mod calibration_tests {
    use super::{
        CalibrationProfile, CalibrationSample, Workload, conservative_crossover,
        matching_calibration_profile, validate_calibration_profile,
    };

    fn profile(samples: Vec<CalibrationSample>) -> CalibrationProfile {
        CalibrationProfile {
            adapter: "test-adapter".into(),
            workload: "affine-f32-v1".into(),
            crossover_elements: conservative_crossover(&samples),
            samples,
        }
    }

    fn sample(elements: usize, ratio: f64) -> CalibrationSample {
        CalibrationSample {
            elements,
            cpu_median_ms: 1.0,
            gpu_median_ms: ratio,
            gpu_over_cpu: ratio,
        }
    }

    #[test]
    fn workload_descriptors_have_stable_distinct_profile_ids() {
        assert_eq!(
            Workload::Affine.descriptor().spec.profile_id(),
            "affine-f32-v1"
        );
        assert_eq!(
            Workload::Square.descriptor().spec.profile_id(),
            "square-f32-v1"
        );
        assert_eq!(Workload::Sqrt.descriptor().spec.profile_id(), "sqrt-f32-v1");
        assert_ne!(
            Workload::Affine.descriptor().spec.profile_id(),
            Workload::Square.descriptor().spec.profile_id()
        );
        assert_ne!(
            Workload::Square.descriptor().spec.profile_id(),
            Workload::Sqrt.descriptor().spec.profile_id()
        );
    }

    #[test]
    fn workload_cpu_implementations_match_their_contracts() {
        assert_eq!(
            Workload::Affine.apply_cpu(&[1.0, 2.0], 2.0, 1.0),
            vec![3.0, 5.0]
        );
        assert_eq!(
            Workload::Square.apply_cpu(&[1.0, -2.0], 99.0, 42.0),
            vec![1.0, 4.0]
        );
        assert!(Workload::Square.apply_cpu(&[], 1.0, 0.0).is_empty());
        assert_eq!(
            Workload::Sqrt.apply_cpu(&[0.0, 1.0, 4.0, 9.0], 1.0, 0.0),
            vec![0.0, 1.0, 2.0, 3.0]
        );
        assert!(Workload::Sqrt.apply_cpu(&[], 1.0, 0.0).is_empty());
    }

    #[test]
    fn calibration_profiles_are_isolated_by_workload() {
        let affine_samples = vec![sample(1024, 0.8)];
        let square_samples = vec![sample(1024, 1.2)];
        let affine = profile(affine_samples);
        let mut square = profile(square_samples);
        square.workload = Workload::Square.profile_id().into();
        let profiles = vec![affine, square];

        assert_eq!(
            matching_calibration_profile(&profiles, "test-adapter", Workload::Affine.profile_id())
                .map(|item| item.workload.as_str()),
            Some("affine-f32-v1")
        );
        assert_eq!(
            matching_calibration_profile(&profiles, "test-adapter", Workload::Square.profile_id())
                .map(|item| item.workload.as_str()),
            Some("square-f32-v1")
        );
        assert!(
            matching_calibration_profile(&profiles, "other-adapter", Workload::Square.profile_id())
                .is_none()
        );
    }

    #[test]
    fn valid_profile_is_accepted() {
        let samples = vec![sample(1024, 1.2), sample(2048, 0.90), sample(4096, 0.92)];
        assert!(validate_calibration_profile(&profile(samples)).is_ok());
    }

    #[test]
    fn profile_rejects_non_increasing_sizes() {
        let mut samples = vec![sample(1024, 1.2), sample(2048, 0.9)];
        samples[1].elements = 1024;
        assert!(validate_calibration_profile(&profile(samples)).is_err());
    }

    #[test]
    fn profile_rejects_non_finite_or_non_positive_timings() {
        let mut invalid = sample(1024, 0.9);
        invalid.gpu_median_ms = f64::NAN;
        assert!(validate_calibration_profile(&profile(vec![invalid])).is_err());

        let mut invalid = sample(1024, 0.9);
        invalid.cpu_median_ms = 0.0;
        assert!(validate_calibration_profile(&profile(vec![invalid])).is_err());
    }

    #[test]
    fn profile_rejects_ratio_overflow_from_extreme_timings() {
        let mut invalid = sample(1024, 1.0);
        invalid.cpu_median_ms = f64::MIN_POSITIVE;
        invalid.gpu_median_ms = f64::MAX;
        invalid.gpu_over_cpu = 1.0;
        assert!(validate_calibration_profile(&profile(vec![invalid])).is_err());
    }

    #[test]
    fn profile_rejects_ratio_that_disagrees_with_timings() {
        let mut invalid = sample(1024, 0.9);
        invalid.gpu_over_cpu = 0.5;
        assert!(validate_calibration_profile(&profile(vec![invalid])).is_err());
    }

    #[test]
    fn profile_rejects_stale_crossover_value() {
        let samples = vec![sample(1024, 1.2), sample(2048, 0.9)];
        let mut invalid = profile(samples);
        invalid.crossover_elements = Some(1024);
        assert!(validate_calibration_profile(&invalid).is_err());
    }

    #[test]
    fn profile_rejects_empty_identity_and_samples() {
        let mut invalid = profile(Vec::new());
        invalid.adapter.clear();
        assert!(validate_calibration_profile(&invalid).is_err());
    }

    #[test]
    fn crossover_requires_consistent_gpu_advantage_with_noise_margin() {
        let samples = vec![
            sample(1024, 1.4),
            sample(2048, 0.90),
            sample(4096, 0.92),
            sample(8192, 0.80),
        ];
        assert_eq!(conservative_crossover(&samples), Some(2048));
    }

    #[test]
    fn crossover_rejects_isolated_gpu_win_and_noisy_tail() {
        let samples = vec![sample(1024, 0.90), sample(2048, 1.02), sample(4096, 0.80)];
        assert_eq!(conservative_crossover(&samples), Some(4096));
    }

    #[test]
    fn crossover_is_none_without_a_five_percent_gpu_advantage() {
        let samples = vec![sample(1024, 0.98), sample(2048, 1.0)];
        assert_eq!(conservative_crossover(&samples), None);
    }
}

#[cfg(feature = "gpu")]
fn run_workload_gpu(
    backend: &mut gpuw_backend_wgpu::WgpuBackend,
    workload: Workload,
    input: &[f32],
    scale: f32,
    bias: f32,
) -> Result<Vec<f32>> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    match workload.descriptor().gpu {
        GpuWorkload::AffineTransform => backend.transform(input, scale, bias),
        GpuWorkload::Wgsl {
            source,
            entry,
            workgroup_size,
        } => {
            if input.len() > u32::MAX as usize {
                bail!("Element count exceeds the GPU shader indexing limit");
            }
            let uniform = [input.len() as u32, 0, 0, 0];
            backend.run_f32_kernel(
                source,
                entry,
                input,
                bytemuck::cast_slice(&uniform),
                (input.len() as u32).div_ceil(workgroup_size),
            )
        }
    }
}

#[cfg(feature = "gpu")]
fn verify_workload_output(workload: Workload, actual: &[f32], expected: &[f32]) -> Result<()> {
    if actual.len() != expected.len() {
        bail!(
            "{:?} output length mismatch: expected {}, got {}",
            workload,
            expected.len(),
            actual.len()
        );
    }
    let max_error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if max_error > 1.0e-4 {
        bail!(
            "{:?} output verification failed: max error {max_error}",
            workload
        );
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let middle = samples.len() / 2;
    if samples.len() % 2 == 0 {
        (samples[middle - 1] + samples[middle]) / 2.0
    } else {
        samples[middle]
    }
}

#[cfg(feature = "gpu")]
fn verify_square_output(output: &[f32], input: &[f32]) -> Result<()> {
    if output.len() != input.len() {
        bail!(
            "Output length mismatch: expected {}, got {}",
            input.len(),
            output.len()
        );
    }
    let max_error = output
        .iter()
        .zip(input)
        .map(|(actual, value)| (actual - value * value).abs())
        .fold(0.0_f32, f32::max);
    if max_error > 1.0e-4 {
        bail!("Square kernel verification failed: max error {max_error}");
    }
    Ok(())
}
