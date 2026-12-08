# Architecture

- gpuw-core: workload contracts, deterministic inputs, CPU reference implementation and scheduling heuristics.
- gpuw-backend-wgpu: portable GPU compute backend with caller-supplied WGSL kernels and a per-backend compute-pipeline cache. The affine transform remains the correctness reference workload.
- gpuw-cli: diagnostics and repeatable correctness/performance checks.

The current GPU path reuses input, output, parameter and readback buffers, growing them only when a larger request arrives. Each call reuses cached bind groups when scratch buffers are unchanged, but still creates a command encoder, uploads input, dispatches, waits for completion and reads results back synchronously. It favors correctness and a simple reference path over peak throughput. Next: batched workloads, asynchronous submission/readback, backend capability discovery and measured workload-size calibration.

## Shader compilation direction

Do not attempt to compile arbitrary shaders on the GPU. Reduce pipeline stalls with content-addressed shader/pipeline caches, parallel compilation, pipeline prewarming, deduplication and explicit engine integration. GPU-assisted compiler passes are a separate research track and require a concrete compiler IR/pass with enough parallel work to justify transfer and synchronization costs.


## Generic WGSL kernel ABI

The first general kernel interface is deliberately narrow: one contiguous f32 input storage buffer, one contiguous f32 output storage buffer, and one uniform parameter buffer. Kernels use bind group 0, bindings 0, 1 and 2 respectively. The caller supplies uniform bytes and the X workgroup count; the runtime pads uniform data to a 16-byte boundary and rejects data above 64 KiB. The caller is responsible for bounds checks and choosing a dispatch size that covers the input without exceeding device limits.

Pipelines can be explicitly prewarmed with `prewarm_f32_kernel` during startup/loading, then reused by dispatch. Pipelines and their bind groups are cached for the lifetime of a WgpuBackend using the exact WGSL source and entry-point string as the key. Bind groups are invalidated whenever scratch buffers grow and are recreated against the new buffers. This avoids repeated pipeline and bind-group creation for identical kernels but is not yet a persistent disk cache. A cache size/eviction policy and stable content hashes are future work.
