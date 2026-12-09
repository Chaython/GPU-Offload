use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use gpuw_core::{ExecutionTarget, Transform, make_input, should_try_gpu};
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
    Bench {
        #[arg(long, value_enum, default_value_t = Target::Auto)]
        target: Target,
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
        Command::Bench {
            target,
            elements,
            scale,
            bias,
            iterations,
        } => {
            if iterations == 0 {
                bail!("Iterations must be at least 1");
            }

            let input = make_input(elements);
            let transform = Transform { scale, bias };
            let requested = match target {
                Target::Cpu => ExecutionTarget::Cpu,
                Target::Gpu => ExecutionTarget::Gpu,
                Target::Auto => ExecutionTarget::Auto,
            };
            let use_gpu = match requested {
                ExecutionTarget::Cpu => false,
                ExecutionTarget::Gpu => true,
                ExecutionTarget::Auto => should_try_gpu(elements),
            };

            #[cfg(feature = "gpu")]
            let mut gpu_backend = if use_gpu {
                Some(gpuw_backend_wgpu::WgpuBackend::new()?)
            } else {
                None
            };
            #[cfg(not(feature = "gpu"))]
            if use_gpu {
                bail!("GPU target requested but GPU feature is disabled; use --features gpu");
            }

            let _warmup = if use_gpu {
                #[cfg(feature = "gpu")]
                {
                    gpu_backend
                        .as_mut()
                        .expect("GPU backend initialized")
                        .transform(&input, scale, bias)?
                }
                #[cfg(not(feature = "gpu"))]
                {
                    unreachable!()
                }
            } else {
                transform.apply(&input)
            };

            let start = Instant::now();
            let mut output = Vec::new();
            for _ in 0..iterations {
                output = if use_gpu {
                    #[cfg(feature = "gpu")]
                    {
                        gpu_backend
                            .as_mut()
                            .expect("GPU backend initialized")
                            .transform(&input, scale, bias)?
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        unreachable!()
                    }
                } else {
                    transform.apply(&input)
                };
            }
            let elapsed = start.elapsed();

            let reference = transform.apply(&input);
            let max_error = output
                .iter()
                .zip(&reference)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f32, f32::max);
            if max_error > 1.0e-4 {
                bail!("Result verification failed: max error {max_error}");
            }

            let total_ms = elapsed.as_secs_f64() * 1000.0;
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
