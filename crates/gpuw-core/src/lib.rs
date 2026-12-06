use rayon::prelude::*;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget { Cpu, Gpu, Auto }
#[derive(Debug, Clone, Copy)]
pub struct Transform { pub scale: f32, pub bias: f32 }
impl Transform {
    pub fn apply(self, input: &[f32]) -> Vec<f32> {
        input.par_iter().map(|&x| x.mul_add(self.scale, self.bias)).collect()
    }
}
pub fn should_try_gpu(elements: usize) -> bool { elements >= 262_144 }
pub fn make_input(elements: usize) -> Vec<f32> {
    (0..elements).map(|i| ((i % 10_000) as f32) / 10_000.0).collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn transform_is_correct() {
        assert_eq!(Transform { scale: 2.0, bias: 1.0 }.apply(&[0.0,1.0,2.0]), vec![1.0,3.0,5.0]);
    }
    #[test] fn auto_threshold_is_stable() {
        assert!(!should_try_gpu(262_143)); assert!(should_try_gpu(262_144));
    }
}
