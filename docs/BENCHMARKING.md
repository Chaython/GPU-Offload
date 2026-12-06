# Benchmarking

Run release builds and compare CPU/GPU at multiple sizes. The CLI performs one warm-up execution, then times repeated iterations (default 5). Adapter/device and pipeline initialization are excluded. GPU timing includes input upload, dispatch, device synchronization and readback. GPU buffers are retained between iterations; bind groups and command encoders are created per call. Record adapter, driver, OS, backend, power mode and warm/cold state.

    cargo run --release -p gpuw-cli -- info
    cargo run --release -p gpuw-cli -- bench --target cpu --elements 1000000
    cargo run --release -p gpuw-cli --features gpu -- info
    cargo run --release -p gpuw-cli --features gpu -- bench --target gpu --elements 4000000
    cargo run --release -p gpuw-cli --features gpu -- bench --target auto --elements 4000000

Auto uses a placeholder threshold, not a measured universal crossover. One workload is not representative of arbitrary applications.
