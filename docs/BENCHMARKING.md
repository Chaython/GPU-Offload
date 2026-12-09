# Benchmarking

Run release builds and compare CPU/GPU at multiple sizes. The CLI performs one warm-up execution, then times repeated iterations (default 5). Adapter/device and pipeline initialization are excluded. GPU timing includes input upload, dispatch, device synchronization and readback. GPU buffers are retained between iterations; bind groups and command encoders are created per call. Record adapter, driver, OS, backend, power mode and warm/cold state.

    cargo run --release -p gpuw-cli -- info
    cargo run --release -p gpuw-cli -- bench --target cpu --elements 1000000
    cargo run --release -p gpuw-cli --features gpu -- info
    cargo run --release -p gpuw-cli --features gpu -- bench --target gpu --elements 4000000
    cargo run --release -p gpuw-cli --features gpu -- bench --target auto --elements 4000000
    cargo run --release -p gpuw-cli --features gpu -- bench-batch --jobs 8 --elements 262144 --iterations 10 --in-flight 3

`--target auto` now uses a persisted calibration profile only when the current adapter has a matching `affine-f32-v1` profile; without one it conservatively selects CPU. Profiles are stored in `%APPDATA%\\GPU-Offload\\calibration.json` on Windows or `$XDG_CONFIG_HOME/GPU-Offload/calibration.json` (falling back to `~/.config`) elsewhere. Set `GPUW_CALIBRATION_FILE` to override the path. Profiles are scoped to adapter name, vendor/device IDs, backend, device type, driver metadata and workload version; they are local hints, not portable guarantees. One workload is not representative of arbitrary applications.

## Per-adapter crossover calibration

Run `cargo run --release -p gpuw-cli --features gpu -- calibrate --min-elements 1024 --max-elements 4194304 --iterations 7` to sweep geometrically increasing input sizes for the built-in affine transform. The command warms each size, verifies CPU and GPU outputs against the same CPU reference, and reports median end-to-end timings and the GPU/CPU ratio. It includes the requested maximum size even when it is not a power of two. A crossover is accepted only when the GPU is at least 5% faster at that sampled size and every larger sampled size also meets that margin. This conservative threshold avoids selecting an isolated noisy win. The resulting profile is persisted for this adapter and workload version and is used by `--target auto`; rerun calibration after driver, hardware, power-mode or major runtime changes. It remains specific to this affine transform and should not be generalized to arbitrary kernels. GPU timings include upload, dispatch, synchronization and readback; CPU timings include Rayon execution and output allocation. Adapter/device and first-use initialization are excluded.


## Repeated batch comparison

`bench-batch` compares two paths using identical independent square-kernel jobs:

- **Single calls:** each job is submitted and synchronized separately.
- **Pooled batches:** all jobs are recorded into one command buffer and submitted with one completion wait; per-position GPU buffers and bind groups are reused after warm-up.

Every output is checked against the CPU square reference. The report includes total time, average time per dispatch and batch speedup. These are end-to-end timings (upload + dispatch + synchronization + readback), not isolated shader execution times. Run several job counts and element sizes, repeat on each target adapter, and record power mode/driver details. A single sample is not enough to tune automatic scheduling.

## Split-phase overlap comparison

The same `bench-batch` command also measures `submit_f32_kernels` followed by delayed collection through `read_f32_kernels`. It submits up to `--in-flight` batches before collecting that wave, then verifies every result. The default is three in-flight batches; zero is rejected. The pending-buffer budget defaults to 256 MiB and can be tuned independently with `--in-flight-mib`; `--in-flight` controls queue depth. For example, compare `--in-flight 1 --in-flight-mib 64`, `--in-flight 3 --in-flight-mib 256`, and `--in-flight 5 --in-flight-mib 512` on the same workload to separate queue-depth effects from memory-budget limits. This is an overlap experiment, not a claim that more in-flight work is always faster: queue depth, workload size, adapter scheduling and the estimated 256 MiB pending-buffer budget all affect the result. The split-phase path reuses input/output/uniform buffers after GPU completion and recycles readback buffers after collection. The submission pool retains at most 64 MiB by default; tune it independently with `--submission-pool-mib` (use `0` to disable retention). The in-flight reservation accounts for the actual capacities of selected pooled buffers, including oversized best-fit entries. Compare the three reported paths on the same adapter and workload, and do not infer a universal threshold from one run. After the timed section, the command reports available readback-buffer count/capacity, available submission-pool capacity and its configured cap, cumulative submission- and readback-pool hits/misses/returns/evictions, total reusable-buffer capacity, and in-flight batch/byte reservations. Hits and misses are per-job acquisition outcomes; returns count completed buffers retained, while evictions include completed buffers rejected by the cap and buffers removed when lowering it. Counters are cumulative for the backend lifetime. The latter should normally be zero after all results have been collected; nonzero values indicate work or leases still outstanding. Retained-capacity figures describe buffers held by the runtime, not total driver/GPU memory consumption. The submission-pool cap applies only to available buffers; buffers leased by in-flight submissions are returned or discarded against the current cap from the GPU completion callback. `trim_memory_pools` clears currently available submission buffers without invalidating resources still in use by submitted work.
