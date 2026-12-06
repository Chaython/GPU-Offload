# Architecture

- gpuw-core: workload contracts, deterministic inputs, CPU reference implementation and scheduling heuristics.
- gpuw-backend-wgpu: portable GPU compute backend. Current proof workload is an affine transform.
- gpuw-cli: diagnostics and repeatable correctness/performance checks.

The current GPU path includes allocation, upload, dispatch, synchronization and readback. It favors correctness over peak throughput. Next: reusable device buffers, asynchronous submission, batching, backend capability discovery and workload-size calibration.

## Shader compilation direction

Do not attempt to compile arbitrary shaders on the GPU. Reduce pipeline stalls with content-addressed shader/pipeline caches, parallel compilation, pipeline prewarming, deduplication and explicit engine integration. GPU-assisted compiler passes are a separate research track and require a concrete compiler IR/pass with enough parallel work to justify transfer and synchronization costs.
