use std::convert::Infallible;

use crate::WorkloadSpec;

/// Executes a registered workload using a host-selected implementation.
///
/// Implementations may represent CPU, GPU, or another accelerator. Hosts are
/// responsible for ensuring that non-CPU implementations preserve the
/// semantics of the workload's authoritative CPU reference before using them
/// for calibration or automatic backend selection.
pub trait WorkloadExecutor {
    /// Error type returned by this execution implementation.
    type Error;

    /// Executes the workload over the supplied f32 input.
    fn execute(
        &mut self,
        workload: WorkloadSpec,
        input: &[f32],
        scale: f32,
        bias: f32,
    ) -> Result<Vec<f32>, Self::Error>;
}

/// Infallible executor that runs the workload's authoritative CPU reference.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuExecutor;

impl WorkloadExecutor for CpuExecutor {
    type Error = Infallible;

    fn execute(
        &mut self,
        workload: WorkloadSpec,
        input: &[f32],
        scale: f32,
        bias: f32,
    ) -> Result<Vec<f32>, Self::Error> {
        Ok(workload.apply_cpu(input, scale, bias))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    fn affine(input: &[f32], scale: f32, bias: f32) -> Vec<f32> {
        input.iter().map(|value| value * scale + bias).collect()
    }

    #[test]
    fn cpu_executor_runs_the_registered_reference() {
        let mut executor = CpuExecutor;
        let spec = WorkloadSpec::new("affine-f32-v1", affine);
        assert_eq!(
            executor.execute(spec, &[1.0, 2.0], 2.0, 1.0).unwrap(),
            vec![3.0, 5.0]
        );
    }

    #[test]
    fn cpu_executor_preserves_empty_input() {
        let mut executor = CpuExecutor;
        let spec = WorkloadSpec::new("affine-f32-v1", affine);
        assert!(executor.execute(spec, &[], 2.0, 1.0).unwrap().is_empty());
    }
}
