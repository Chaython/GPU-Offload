# Architecture

- gpuw-core: workload contracts, deterministic inputs, CPU reference implementation and scheduling heuristics.
- gpuw-backend-wgpu: portable GPU compute backend. Current proof workload is an affine transform.
- gpuw-cli: diagnostics and repeatable correctness/performance checks.

The current GPU path reuses input, output, parameter and readback buffers, growing them only when a larger request arrives. Each call still creates a bind group and command encoder, uploads input, dispatches, waits for completion and reads results back synchronously. It favors correctness and a simple reference path over peak throughput. Next: asynchronous submission, batched workloads, backend capability discovery and measured workload-size calibration.

## Shader compilation direction

Do not attempt to compile arbitrary shaders on the GPU. Reduce pipeline stalls with content-addressed shader/pipeline caches, parallel compilation, pipeline prewarming, deduplication and explicit engine integration. GPU-assisted compiler passes are a separate research track and require a concrete compiler IR/pass with enough parallel work to justify transfer and synchronization costs.
