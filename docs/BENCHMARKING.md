# Benchmarking

Run release builds and compare CPU/GPU at multiple sizes. The CLI performs one warm-up execution, then times repeated iterations (default 5). Adapter/device and pipeline initialization are excluded. GPU timing includes input upload, dispatch, device synchronization and readback. GPU buffers are retained between iterations; bind groups and command encoders are created per call. Record adapter, driver, OS, backend, power mode and warm/cold state.

    cargo run --release -p gpuw-cli -- info
    cargo run --release -p gpuw-cli -- bench --target cpu --elements 1000000
    cargo run --release -p gpuw-cli --features gpu -- info
    cargo run --release -p gpuw-cli --features gpu -- bench --target gpu --elements 4000000
    cargo run --release -p gpuw-cli --features gpu -- bench --target auto --elements 4000000
    cargo run --release -p gpuw-cli --features gpu -- bench-batch --jobs 8 --elements 262144 --iterations 10

Auto uses a placeholder threshold, not a measured universal crossover. One workload is not representative of arbitrary applications.


## Repeated batch comparison

`bench-batch` compares two paths using identical independent square-kernel jobs:

- **Single calls:** each job is submitted and synchronized separately.
- **Pooled batches:** all jobs are recorded into one command buffer and submitted with one completion wait; per-position GPU buffers and bind groups are reused after warm-up.

Every output is checked against the CPU square reference. The report includes total time, average time per dispatch and batch speedup. These are end-to-end timings (upload + dispatch + synchronization + readback), not isolated shader execution times. Run several job counts and element sizes, repeat on each target adapter, and record power mode/driver details. A single sample is not enough to tune automatic scheduling.
