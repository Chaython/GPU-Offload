use rayon::prelude::*;

/// A reusable CPU reference contract for a stable, versioned workload.
///
/// GPU execution metadata intentionally lives in the backend/integration layer:
/// the core crate stays independent of wgpu and can be used by CPU-only hosts.
/// The profile ID must change whenever the workload's semantics change.
#[derive(Clone, Copy)]
pub struct WorkloadSpec {
    profile_id: &'static str,
    cpu_reference: fn(&[f32], f32, f32) -> Vec<f32>,
}

impl WorkloadSpec {
    /// Defines a workload using a stable profile ID and its authoritative CPU reference.
    pub const fn new(
        profile_id: &'static str,
        cpu_reference: fn(&[f32], f32, f32) -> Vec<f32>,
    ) -> Self {
        Self {
            profile_id,
            cpu_reference,
        }
    }

    /// Stable, versioned identity used to keep calibration profiles workload-specific.
    pub const fn profile_id(self) -> &'static str {
        self.profile_id
    }

    /// Executes the workload's CPU reference implementation.
    pub fn apply_cpu(self, input: &[f32], scale: f32, bias: f32) -> Vec<f32> {
        (self.cpu_reference)(input, scale, bias)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy)]
pub struct Transform {
    pub scale: f32,
    pub bias: f32,
}

impl Transform {
    pub fn apply(self, input: &[f32]) -> Vec<f32> {
        input
            .par_iter()
            .map(|&value| value.mul_add(self.scale, self.bias))
            .collect()
    }
}

/// Temporary fallback until the runtime can calibrate per-device crossover points.
pub const INITIAL_GPU_THRESHOLD_ELEMENTS: usize = 262_144;

pub fn should_try_gpu(elements: usize) -> bool {
    elements >= INITIAL_GPU_THRESHOLD_ELEMENTS
}

pub fn square(input: &[f32]) -> Vec<f32> {
    input.par_iter().map(|&value| value * value).collect()
}

pub fn square_root(input: &[f32]) -> Vec<f32> {
    input.par_iter().map(|&value| value.sqrt()).collect()
}

pub fn make_input(elements: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| ((index % 10_000) as f32) / 10_000.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_is_correct() {
        let transform = Transform {
            scale: 2.0,
            bias: 1.0,
        };
        assert_eq!(transform.apply(&[0.0, 1.0, 2.0]), vec![1.0, 3.0, 5.0]);
    }

    #[test]
    fn auto_threshold_is_stable() {
        assert!(!should_try_gpu(INITIAL_GPU_THRESHOLD_ELEMENTS - 1));
        assert!(should_try_gpu(INITIAL_GPU_THRESHOLD_ELEMENTS));
    }

    #[test]
    fn square_is_correct_and_preserves_empty_input() {
        assert_eq!(square(&[0.0, 1.0, -2.0, 0.5]), vec![0.0, 1.0, 4.0, 0.25]);
        assert!(square(&[]).is_empty());
    }

    #[test]
    fn square_root_is_correct_and_preserves_empty_input() {
        assert_eq!(square_root(&[0.0, 1.0, 4.0, 9.0]), vec![0.0, 1.0, 2.0, 3.0]);
        assert!(square_root(&[]).is_empty());
    }

    #[test]
    fn empty_input_stays_empty() {
        assert!(
            Transform {
                scale: 1.0,
                bias: 0.0,
            }
            .apply(&[])
            .is_empty()
        );
    }
}
