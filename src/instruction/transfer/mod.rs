use crate::tensor::{ComputeTarget, TensorId, TensorStore};

#[derive(Debug)]
pub struct TransferToDevice {
    pub source_device: ComputeTarget,
    pub target_device: ComputeTarget,
}

impl TransferToDevice {
    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
        let (src, dst) = (inputs[0], outputs[0]);
        let data = tensors.read(src).read();
        tensors.write(dst).write(&data);
    }
}
