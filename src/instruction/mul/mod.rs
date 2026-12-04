mod f32_f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::utils::math::{broadcast_shape, broadcast_strides};
use crate::{
    instruction::{PushConstants, mul::f32_f32_f32_cpu::f32_f32_f32_cpu},
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

pub static SHADER: Shader = shader!("mul");

pub fn supports(
    inputs: &[TensorId],
    outputs: &[TensorId],
    target: &ComputeTarget,
    descs: &[TensorDesc],
) -> Result<bool, VKMLError> {
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    let src1_desc = &descs[src1];
    let src2_desc = &descs[src2];
    let dst_desc = &descs[dst];
    let dst_dtype = dst_desc.data_type();

    if broadcast_shape(src1_desc.dims(), src2_desc.dims()).is_none() {
        return Err(VKMLError::Instruction(format!(
            "Mul({src1}, {src2} -> {dst}): cannot broadcast shapes {:?} and {:?}",
            src1_desc.dims(),
            src2_desc.dims()
        )));
    }

    if dst_desc.ndim() > 8 {
        return Err(VKMLError::Instruction(format!(
            "Mul({src1}, {src2} -> {dst}): tensor rank exceeds max supported 8 (got {})",
            dst_desc.ndim()
        )));
    }

    match target {
        ComputeTarget::Gpu(gpu) => Ok(src1_desc.data_type() == dst_dtype
            && src2_desc.data_type() == dst_dtype
            && gpu.get_spirv(&SHADER, dst_dtype).is_some()),
        ComputeTarget::Cpu => Ok(src1_desc.data_type() == DataType::Float
            && src2_desc.data_type() == DataType::Float
            && dst_dtype == DataType::Float),
    }
}

pub fn record_gpu(
    inputs: &[TensorId],
    outputs: &[TensorId],
    gpu: &Gpu,
    cb: vk::CommandBuffer,
    tensors: &TensorStore,
) -> Result<(), VKMLError> {
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    let src1_desc = tensors.read(src1).desc();
    let src2_desc = tensors.read(src2).desc();
    let dst_desc = tensors.read(dst).desc();
    let dst_dims = dst_desc.dims();
    let dst_dtype = dst_desc.data_type();

    let spv = gpu.get_spirv(&SHADER, dst_dtype).ok_or_else(|| {
        VKMLError::Instruction(format!(
            "Mul: unsupported dtype {:?} on {}",
            dst_dtype,
            gpu.device_name()
        ))
    })?;

    let mut dims_arr = [0u32; 8];
    for (i, &d) in dst_dims.iter().enumerate().take(8) {
        dims_arr[i] = d as u32;
    }

    let strides_a_usize = broadcast_strides(src1_desc.dims(), dst_dims);
    let strides_b_usize = broadcast_strides(src2_desc.dims(), dst_dims);

    let mut strides_a_arr = [0u32; 8];
    for (i, &s) in strides_a_usize.iter().enumerate().take(8) {
        strides_a_arr[i] = s as u32;
    }

    let mut strides_b_arr = [0u32; 8];
    for (i, &s) in strides_b_usize.iter().enumerate().take(8) {
        strides_b_arr[i] = s as u32;
    }

    let num_elements = dst_desc.num_elements() as u32;
    let push_constants = PushConstants::new()
        .push(tensors.gpu_addr(src1))
        .push(tensors.gpu_addr(src2))
        .push(tensors.gpu_addr(dst))
        .push(num_elements)
        .push(dst_dims.len() as u32)
        .push(dims_arr)
        .push(strides_a_arr)
        .push(strides_b_arr);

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
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    assert!(
        src1 != dst && src2 != dst,
        "Cannot use Mul for in-place operation. Use MulInplace instead."
    );

    let src1_tensor = tensors.read(src1);
    let src2_tensor = tensors.read(src2);
    let dst_tensor = tensors.write(dst);

    let a = src1_tensor.desc().dims();
    let b = src2_tensor.desc().dims();
    let c = dst_tensor.desc().dims().to_vec();

    let bc = broadcast_shape(a, b).unwrap_or_else(|| panic!("Can't broadcast {:?} vs {:?}", a, b));
    assert_eq!(bc, c, "Broadcast {:?} != dst {:?}", bc, c);

    let sa = broadcast_strides(a, &c);
    let sb = broadcast_strides(b, &c);

    let src1_dtype = src1_tensor.desc().data_type();
    let src2_dtype = src2_tensor.desc().data_type();
    let dst_dtype = dst_tensor.desc().data_type();

    let src1_bytes = src1_tensor.get_cpu_memory_slice_or_panic();
    let src2_bytes = src2_tensor.get_cpu_memory_slice_or_panic();
    let dst_ptr = dst_tensor.get_cpu_memory_mut_slice_or_panic();

    match (src1_dtype, src2_dtype, dst_dtype) {
        (DataType::Float, DataType::Float, DataType::Float) => {
            f32_f32_f32_cpu(sa, sb, c, src1_bytes, src2_bytes, dst_ptr)
        }
        _ => unimplemented!(
            "mul.rs unimplemented cpu instruction for DataType src1:{:?}, src2:{:?}, dst:{:?}",
            src1_dtype,
            src2_dtype,
            dst_dtype
        ),
    }
}
