# Architecture

- gpuw-core: workload contracts, deterministic inputs, CPU reference implementation and scheduling heuristics.
- gpuw-backend-wgpu: portable GPU compute backend with caller-supplied WGSL kernels and a per-backend compute-pipeline cache. The affine transform remains the correctness reference workload.
- gpuw-cli: diagnostics and repeatable correctness/performance checks.

The current GPU path reuses input, output, parameter and readback buffers, growing them only when a larger request arrives. The single-kernel path reuses cached bind groups when scratch buffers are unchanged, but still creates a command encoder, submits, waits for completion and reads results back synchronously. `run_f32_kernels` accepts independent jobs, records all dispatches and copies into one command buffer, submits once, then maps all outputs and performs one device wait. Batch jobs use per-position resource slots retained by the backend: input/output/uniform/readback buffers and bind groups are reused across calls, growing only when a larger job arrives. Growth recreates that slot and invalidates its bind groups. Slots retain their high-water allocation until explicitly released. `retained_buffer_bytes` reports estimated reusable buffer capacity and `trim_memory_pools` clears scratch/batch buffers and buffer-dependent bind groups while preserving compiled pipelines. Split-phase submission and asynchronous readback are implemented; pending submissions are bounded by count (default three) and estimated GPU buffer bytes (default 256 MiB). RAII permits retain both reservations until GPU completion and pending-result collection/drop, so early cancellation cannot prematurely release the in-flight budget; callers can configure and inspect both limits. The batch API is useful when an application has several independent kernels ready together, not as a way to make one kernel itself faster. Next: pooled resources for split-phase submissions, backend capability discovery and measured workload-size calibration.

## Shader compilation direction

Do not attempt to compile arbitrary shaders on the GPU. Reduce pipeline stalls with content-addressed shader/pipeline caches, parallel compilation, pipeline prewarming, deduplication and explicit engine integration. GPU-assisted compiler passes are a separate research track and require a concrete compiler IR/pass with enough parallel work to justify transfer and synchronization costs.


## Generic WGSL kernel ABI

The first general kernel interface is deliberately narrow: one contiguous f32 input storage buffer, one contiguous f32 output storage buffer, and one uniform parameter buffer. Kernels use bind group 0, bindings 0, 1 and 2 respectively. The caller supplies uniform bytes and the X workgroup count; the runtime pads uniform data to a 16-byte boundary and rejects data above 64 KiB. The caller is responsible for bounds checks and choosing a dispatch size that covers the input without exceeding device limits.

Pipelines can be explicitly prewarmed with `prewarm_f32_kernel` during startup/loading, then reused by dispatch. Pipelines and their bind groups are cached for the lifetime of a WgpuBackend using the exact WGSL source and entry-point string as the key. Bind groups are invalidated whenever scratch buffers grow and are recreated against the new buffers. This avoids repeated pipeline and bind-group creation for identical kernels but is not yet a persistent disk cache. A cache size/eviction policy and stable content hashes are future work.
