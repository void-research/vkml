mod f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::utils::math::{broadcast_shape, broadcast_strides};
use crate::{
    instruction::{PushConstants, sigmoid::f32_f32_cpu::f32_f32_cpu},
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

pub static SHADER: Shader = shader!("sigmoid", Float);

pub fn supports(
    inputs: &[TensorId],
    outputs: &[TensorId],
    target: &ComputeTarget,
    descs: &[TensorDesc],
) -> Result<bool, VKMLError> {
    let (src, dst) = (inputs[0], outputs[0]);
    let src_dtype = descs[src].data_type();
    let dst_dtype = descs[dst].data_type();

    match target {
        ComputeTarget::Gpu(gpu) => {
            Ok(src_dtype == dst_dtype && gpu.get_spirv(&SHADER, dst_dtype).is_some())
        }
        ComputeTarget::Cpu => Ok(src_dtype == DataType::Float && dst_dtype == DataType::Float),
    }
}

pub fn record_gpu(
    inputs: &[TensorId],
    outputs: &[TensorId],
    gpu: &Gpu,
    cb: vk::CommandBuffer,
    tensors: &TensorStore,
) -> Result<(), VKMLError> {
    let (src, dst) = (inputs[0], outputs[0]);
    let dst_desc = tensors.read(dst).desc();
    let dst_dtype = dst_desc.data_type();

    let spv = gpu.get_spirv(&SHADER, dst_dtype).ok_or_else(|| {
        VKMLError::Instruction(format!(
            "Sigmoid: unsupported dtype {:?} on {}",
            dst_dtype,
            gpu.device_name()
        ))
    })?;

    let num_elements = dst_desc.num_elements() as u32;
    let push_constants = PushConstants::new()
        .push(tensors.gpu_addr(src))
        .push(tensors.gpu_addr(dst))
        .push(num_elements);

    gpu.record_dispatch(
        cb,
        spv,
        gpu.workgroup_size_1d(),
        [num_elements, 1, 1],
        push_constants.as_bytes(),
    );
    Ok(())
}

pub fn execute_cpu(inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
    let (src, dst) = (inputs[0], outputs[0]);
    assert!(src != dst, "Cannot use Sigmoid for in-place operation");

    let src_tensor = tensors.read(src);
    let dst_tensor = tensors.write(dst);

    let a = src_tensor.desc().dims();
    let c = dst_tensor.desc().dims().to_vec();

    let bc = broadcast_shape(a, &c).unwrap_or_else(|| panic!("Can't broadcast {:?} vs {:?}", a, c));
    assert_eq!(bc.as_slice(), c, "Broadcast {:?} != dst {:?}", bc, c);

    let sa = broadcast_strides(a, &c);

    let src_dtype = src_tensor.desc().data_type();
    let dst_dtype = dst_tensor.desc().data_type();

    let src_bytes = src_tensor.get_cpu_memory_slice_or_panic();
    let dst_ptr = dst_tensor.get_cpu_memory_mut_slice_or_panic();

    match (src_dtype, dst_dtype) {
        (DataType::Float, DataType::Float) => f32_f32_cpu(sa, vec![], c, src_bytes, &[], dst_ptr),
        _ => unimplemented!(
            "sigmoid.rs unimplemented cpu instruction for DataType src:{:?}, dst:{:?}",
            src_dtype,
            dst_dtype
        ),
    }
}
