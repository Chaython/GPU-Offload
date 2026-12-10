use gpuw_core::{WorkloadRegistry, WorkloadSpec};

fn relu(input: &[f32], _scale: f32, _bias: f32) -> Vec<f32> {
    input.iter().map(|&value| value.max(0.0)).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut workloads = WorkloadRegistry::new();
    workloads.register(WorkloadSpec::new("relu-f32-v1", relu))?;

    let relu = workloads
        .get("relu-f32-v1")
        .expect("registered workload is available");
    let output = relu.apply_cpu(&[-2.0, -0.5, 0.0, 1.5], 1.0, 0.0);

    assert_eq!(output, vec![0.0, 0.0, 0.0, 1.5]);
    println!("{}: {output:?}", relu.profile_id());
    Ok(())
}
