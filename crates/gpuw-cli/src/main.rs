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
