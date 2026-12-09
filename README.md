# GPU-Offload

Rust-first CPU/GPU workload runtime and research project. The initial milestone is a correctness-checked compute backend; later milestones target reusable execution resources, workload scheduling, shader/pipeline caching and supported engine integrations.

## Current status

The MVP contains:
- Rayon CPU reference execution
- Optional portable GPU compute through wgpu
- A simple affine transform workload to verify dispatch and readback
- Caller-supplied WGSL compute kernels with an exact-source pipeline cache
- CLI diagnostics and correctness-checked benchmark
- Windows CI for CPU tests and GPU-feature compilation

This is a foundation, not yet a universal accelerator or shader-compiler replacement. GPU execution only helps suitable parallel workloads. Shader compilation has CPU-heavy parsing and optimization stages; the practical first wins are parallel compilation, content-addressed caching, deduplication and pipeline prewarming.

## Build and run

Install stable Rust 1.87 or newer.

```powershell
cargo fmt --all -- --check
cargo test --workspace
cargo run --release -p gpuw-cli -- info
cargo run --release -p gpuw-cli -- bench --target cpu --elements 1000000
cargo check -p gpuw-cli --features gpu
cargo run --release -p gpuw-cli --features gpu -- info
cargo run --release -p gpuw-cli --features gpu -- run-kernel --shader examples/square.wgsl --elements 1000000
cargo run --release -p gpuw-cli --features gpu -- bench --target gpu --elements 4000000 --iterations 20
cargo run --release -p gpuw-cli --features gpu -- bench --target auto --elements 4000000
cargo run --release -p gpuw-cli --features gpu -- calibrate --min-elements 1024 --max-elements 4194304 --iterations 7
cargo run --release -p gpuw-cli --features gpu -- bench-batch --jobs 8 --elements 262144 --iterations 10
```

The generic kernel API uses group 0 bindings 0/1 for read-only input and read-write output storage buffers, and binding 2 for caller-defined uniform parameters. `run-kernel` demonstrates this ABI; its example shader expects the element count in the first uniform u32 and uses 256 threads per workgroup. Pipelines are cached by exact WGSL source and entry point for the lifetime of the backend. The benchmark performs one warm-up execution, then times the requested number of iterations (default: 5) and reports total and average time. Adapter/device and pipeline initialization are excluded from the timed region. It currently includes input upload, dispatch, synchronization and readback; GPU buffers are retained and reused across calls, growing only when a larger workload arrives. Bind groups are cached per kernel and rebuilt only when scratch buffers grow; command encoders are still created per call. For workloads containing multiple independent kernels, `run_f32_kernels` records the dispatches into one command buffer, submits once and performs one completion wait for all readbacks. The split-phase `submit_f32_kernels` / `read_f32_kernels` pair lets applications submit work, perform CPU-side work or enqueue other batches, and collect results later. Async runtimes can use `read_f32_kernels_async` to await GPU completion without blocking an executor thread; pending batches own their readback buffers so their outputs cannot be overwritten by subsequent submissions. The backend limits pending split-phase batches to three by default and estimates their GPU buffer allocations against a 256 MiB in-flight budget. Configure the count with `set_max_in_flight_batches` and the byte budget with `set_max_in_flight_bytes`; `gpuw bench-batch` exposes these as `--in-flight` and `--in-flight-mib` (default 256 MiB), allowing overlap and memory pressure to be tested independently; inspect usage with `in_flight_batch_count` and `in_flight_bytes`. The reservation is released only after GPU completion and after the pending result is collected or dropped; dropping early cannot prematurely free the in-flight budget. Exceeding either limit returns an explicit error before per-submission buffers are allocated, providing bounded backpressure instead of unbounded GPU memory growth. The permit is released on collection, error, or drop. The overlap-oriented path leases input, output and uniform buffers from a bounded reusable pool. A submission keeps exclusive ownership of those buffers and its bind group until the queue completion callback runs; only then are the buffers returned to the pool (and the bind group dropped). Readback buffers remain separately leased until successful mapping, copying and unmapping. Configure the submission-pool retention cap with `set_max_submission_pool_bytes` (64 MiB by default), inspect the cap with `max_submission_pool_bytes` and available capacity with `submission_pool_bytes`, and trim available buffers with `trim_memory_pools`. `gpuw bench-batch` exposes the cap as `--submission-pool-mib` (default 64; use 0 to disable retention). Buffers still in use by submitted work are not affected by trimming and are checked against the cap when they return. The pool uses best-fit capacity matching and drops returned buffers that would exceed its budget. Inspect cumulative reuse with `submission_pool_hits`, `submission_pool_misses`, `submission_pool_returns` and `submission_pool_evictions`; `bench-batch` reports these counters after its split-phase run. Hits/misses count per-job buffer acquisitions, returns count completed buffers retained, and evictions count buffers discarded at completion or removed when lowering the cap. Available readback-pool capacity is included in `retained_buffer_bytes` and released by `trim_memory_pools`. The readback pool retains at most 64 MiB by default; configure it with `set_max_readback_pool_bytes` and inspect the active cap with `max_readback_pool_bytes`. Inspect available capacity with `readback_pool_buffer_count` and `readback_pool_bytes`; cumulative `readback_pool_hits`, `readback_pool_misses`, `readback_pool_returns` and `readback_pool_evictions` distinguish reuse from retention. `bench-batch` prints these counters after its split-phase run, along with total reusable-buffer capacity and any remaining in-flight reservation counts/bytes (normally zero after collection). Lowering the cap immediately evicts available buffers, and buffers returned later are discarded if they would exceed the new budget. Batch jobs use stable per-position buffer slots that retain input, output, uniform and readback allocations across calls; slots grow only when a larger job arrives, which invalidates and rebuilds that slot's cached bind groups. Repeated batches with the same shape therefore reuse both buffers and bind groups. Slots are retained until explicitly trimmed or the backend is dropped. `retained_buffer_bytes` reports estimated scratch and batch-pool buffer capacity, and `trim_memory_pools` releases those reusable allocations after a peak workload while keeping compiled pipelines cached. `bench-batch` compares repeated single-kernel calls, pooled synchronous batch submissions, and overlapping split-phase submissions for the same independent square-kernel jobs. Use `--in-flight N` (default 3) to control how many split-phase batches are submitted before collection; the backend's count and 256 MiB estimated-byte limits still apply. Every output is checked against the CPU square reference, and the report includes average time per dispatch and speedup versus separate calls. Timings include uploads, dispatch, synchronization and readback, but exclude adapter, pipeline and initial buffer warm-up. Split-phase submissions now reuse input/output/uniform buffer allocations after GPU completion; this benchmark measures overlap and warm-pool reuse, not a universal performance gain. `gpuw calibrate` measures the affine transform over a geometric range and persists a conservative crossover profile per adapter and driver identity (name, vendor/device IDs, backend, device type and driver metadata). `--target auto` uses that profile only for the matching built-in workload; without a matching profile it selects CPU rather than guessing. Profiles are stored under the user config directory and can be redirected with `GPUW_CALIBRATION_FILE`. The profile is a local measurement, not a universal threshold or a scheduler for arbitrary WGSL kernels.

## Workspace

- `gpuw-core`: workload contracts and CPU reference.
- `gpuw-backend-wgpu`: portable GPU compute backend.
- `gpuw-cli`: diagnostics and benchmark harness.

See [architecture](docs/ARCHITECTURE.md) and [benchmarking](docs/BENCHMARKING.md).
