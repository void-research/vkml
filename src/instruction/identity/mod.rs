use vulkanalia::vk;

use crate::{
    VKMLError,
    gpu::Gpu,
    tensor::{TensorId, TensorStore},
};

pub fn record_gpu(
    inputs: &[TensorId],
    outputs: &[TensorId],
    gpu: &Gpu,
    cb: vk::CommandBuffer,
    tensors: &TensorStore,
) -> Result<(), VKMLError> {
    let (src, dst) = (inputs[0], outputs[0]);
    gpu.record_copy(
        cb,
        tensors.read(src).get_gpu_memory_or_panic(),
        tensors.read(dst).get_gpu_memory_or_panic(),
    );
    Ok(())
}

pub fn execute_cpu(inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
    let (src, dst) = (inputs[0], outputs[0]);
    let src_tensor = tensors.read(src);
    let dst_tensor = tensors.write(dst);

    dst_tensor.write(&src_tensor.read());
}
