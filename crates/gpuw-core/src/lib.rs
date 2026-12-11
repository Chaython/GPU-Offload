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

/// Error returned when a workload cannot be added to a registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadRegistrationError {
    EmptyProfileId,
    DuplicateProfileId,
}

impl std::fmt::Display for WorkloadRegistrationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyProfileId => formatter.write_str("workload profile ID cannot be empty"),
            Self::DuplicateProfileId => {
                formatter.write_str("workload profile ID is already registered")
            }
        }
    }
}

impl std::error::Error for WorkloadRegistrationError {}

/// Application-owned collection of CPU-reference workload specifications.
/// GPU execution metadata remains in the host's backend integration layer.
#[derive(Default)]
pub struct WorkloadRegistry {
    specs: Vec<WorkloadSpec>,
}

impl WorkloadRegistry {
    /// Creates an empty workload registry.
    pub const fn new() -> Self {
        Self { specs: Vec::new() }
    }

    /// Registers a workload, rejecting empty or duplicate profile identities.
    pub fn register(&mut self, spec: WorkloadSpec) -> Result<(), WorkloadRegistrationError> {
        if spec.profile_id().trim().is_empty() {
            return Err(WorkloadRegistrationError::EmptyProfileId);
        }
        if self
            .specs
            .iter()
            .any(|registered| registered.profile_id() == spec.profile_id())
        {
            return Err(WorkloadRegistrationError::DuplicateProfileId);
        }
        self.specs.push(spec);
        Ok(())
    }

    /// Finds a registered workload by its stable profile identity.
    pub fn get(&self, profile_id: &str) -> Option<WorkloadSpec> {
        self.specs
            .iter()
            .copied()
            .find(|spec| spec.profile_id() == profile_id)
    }

    /// Iterates over registered workload specifications in registration order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &WorkloadSpec> {
        self.specs.iter()
    }

    /// Returns the number of registered workloads.
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Returns whether the registry contains no workloads.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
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

    fn identity_cpu(input: &[f32], scale: f32, bias: f32) -> Vec<f32> {
        input.iter().map(|value| value * scale + bias).collect()
    }

    #[test]
    fn workload_spec_exposes_identity_and_cpu_reference() {
        let spec = WorkloadSpec::new("identity-f32-v1", identity_cpu);
        assert_eq!(spec.profile_id(), "identity-f32-v1");
        assert_eq!(spec.apply_cpu(&[1.0, 2.0], 2.0, 1.0), vec![3.0, 5.0]);
    }

    #[test]
    fn registry_registers_and_resolves_workloads() {
        let mut registry = WorkloadRegistry::new();
        assert!(registry.is_empty());
        registry
            .register(WorkloadSpec::new("identity-f32-v1", identity_cpu))
            .unwrap();
        assert_eq!(registry.len(), 1);
        assert_eq!(registry.iter().count(), 1);
        assert_eq!(
            registry
                .get("identity-f32-v1")
                .unwrap()
                .apply_cpu(&[2.0], 3.0, 1.0),
            vec![7.0]
        );
        assert!(registry.get("missing-f32-v1").is_none());
    }

    #[test]
    fn registry_rejects_empty_and_duplicate_profile_ids() {
        let mut registry = WorkloadRegistry::new();
        assert_eq!(
            registry.register(WorkloadSpec::new("  ", identity_cpu)),
            Err(WorkloadRegistrationError::EmptyProfileId)
        );
        let spec = WorkloadSpec::new("identity-f32-v1", identity_cpu);
        registry.register(spec).unwrap();
        assert_eq!(
            registry.register(spec),
            Err(WorkloadRegistrationError::DuplicateProfileId)
        );
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn registration_errors_implement_standard_error_traits() {
        let error: Box<dyn std::error::Error> = Box::new(WorkloadRegistrationError::EmptyProfileId);
        assert!(error.to_string().contains("cannot be empty"));
    }

    #[test]
    fn transform_is_correct() {
        assert_eq!(
            Transform {
                scale: 2.0,
                bias: 1.0,
            }
            .apply(&[0.0, 1.0, 2.0]),
            vec![1.0, 3.0, 5.0]
        );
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

mod runtime;
pub use runtime::{CpuExecutor, WorkloadExecutor};
