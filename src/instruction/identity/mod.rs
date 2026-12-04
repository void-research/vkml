use crate::VKMLError;
use crate::{
    ComputeManager,
    instruction::{Dispatch, VkOperation},
    tensor::ComputeTarget,
    tensor_graph::TensorId,
};

pub fn select_operation(
    inputs: &[TensorId],
    outputs: &[TensorId],
    target: &ComputeTarget,
    _cm: &ComputeManager,
) -> Result<Option<Dispatch>, VKMLError> {
    let (src, dst) = (inputs[0], outputs[0]);
    match target {
        ComputeTarget::Cpu => Ok(Some(Dispatch::Cpu)),
        ComputeTarget::Gpu(_) => Ok(Some(Dispatch::Gpu(VkOperation::Copy { src, dst }))),
    }
}

pub fn execute_cpu(inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
    let (src, dst) = (inputs[0], outputs[0]);
    let src_tensor = cm.tensor_read(src);
    let dst_tensor = cm.tensor_write(dst);

    dst_tensor.write(&src_tensor.read());
}
