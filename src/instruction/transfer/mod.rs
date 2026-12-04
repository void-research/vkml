use crate::{
    ComputeManager, instruction::Dispatch, tensor::ComputeTarget, tensor_graph::TensorId,
    utils::error::VKMLError,
};

#[derive(Debug)]
pub struct TransferToDevice {
    pub source_device: ComputeTarget,
    pub target_device: ComputeTarget,
}

impl TransferToDevice {
    pub fn select_operation(
        &self,
        _inputs: &[TensorId],
        _outputs: &[TensorId],
        target: &ComputeTarget,
        _cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        match target {
            ComputeTarget::Cpu => Ok(Some(Dispatch::Cpu)),
            ComputeTarget::Gpu(_) => Ok(None),
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
        let (src, dst) = (inputs[0], outputs[0]);
        let data = cm.tensor_read(src).read();
        cm.tensor_write(dst).write(&data);
    }
}
