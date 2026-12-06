# GPU-Offload

Rust-first CPU/GPU workload runtime and research project. The initial milestone is a correctness-checked compute backend; later milestones target reusable execution resources, workload scheduling, shader/pipeline caching and supported engine integrations.

## Current status

The MVP contains:
- Rayon CPU reference execution
- Optional portable GPU compute through wgpu
- A simple affine transform workload to verify dispatch and readback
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
cargo run --release -p gpuw-cli --features gpu -- bench --target gpu --elements 4000000 --iterations 20
cargo run --release -p gpuw-cli --features gpu -- bench --target auto --elements 4000000
```

The benchmark performs one warm-up execution, then times the requested number of iterations (default: 5) and reports total and average time. Adapter/device and pipeline initialization are excluded from the timed region. It currently includes input upload, dispatch, synchronization and readback; GPU buffers are retained and reused across calls, growing only when a larger workload arrives. Bind groups and command encoders are still created per call. The auto threshold is a placeholder, not a measured universal crossover.

## Workspace

- `gpuw-core`: workload contracts and CPU reference.
- `gpuw-backend-wgpu`: portable GPU compute backend.
- `gpuw-cli`: diagnostics and benchmark harness.

See [architecture](docs/ARCHITECTURE.md) and [benchmarking](docs/BENCHMARKING.md).
