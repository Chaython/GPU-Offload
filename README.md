# GPU-Offload

A Rust-first project exploring workload execution across CPU and GPU. The first milestone is a verified compute runtime, followed by shader/pipeline compilation acceleration through caching, parallel preparation, and supported application integrations.

> GPU execution is not a universal replacement for CPU work. Workloads must be parallelizable and have an appropriate GPU implementation. Shader compilation also includes CPU-heavy frontend and optimization stages; generic GPU offload is not assumed.

See the workspace crates and docs for the current MVP.