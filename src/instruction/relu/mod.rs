mod f32_f32_cpu;

use crate::ComputeManager;
use crate::VKMLError;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::{Dispatch, PushConstants, VkOperation, relu::f32_f32_cpu::f32_f32_cpu};
use crate::tensor::ComputeTarget;
use crate::tensor_graph::TensorId;
use crate::utils::math::{broadcast_shape, broadcast_strides};
use onnx_extractor::DataType;

pub static SHADER: Shader = shader!("relu");

pub fn select_operation(
    inputs: &[TensorId],
    outputs: &[TensorId],
    target: &ComputeTarget,
    cm: &ComputeManager,
) -> Result<Option<Dispatch>, VKMLError> {
    let (src, dst) = (inputs[0], outputs[0]);
    let src_desc = cm.tensor_desc(src);
    let dst_desc = cm.tensor_desc(dst);
    let dst_dtype = dst_desc.data_type();

    match target {
        ComputeTarget::Gpu(gpu) => {
            if src_desc.data_type() != dst_dtype {
                return Ok(None);
            }

            let Some(spv) = gpu.get_spirv(&SHADER, dst_dtype) else {
                return Ok(None);
            };

            let num_elements = dst_desc.num_elements() as u32;
            let local_size = gpu.workgroup_size_1d();

            Ok(Some(Dispatch::Gpu(VkOperation::Compute {
                spv,
                local_size,
                work_size: [num_elements, 1, 1],
                push_constants: PushConstants::new()
                    .buffer(src)
                    .buffer(dst)
                    .push(num_elements),
            })))
        }
        ComputeTarget::Cpu => {
            if src_desc.data_type() == DataType::Float && dst_dtype == DataType::Float {
                Ok(Some(Dispatch::Cpu))
            } else {
                Ok(None)
            }
        }
    }
}

pub fn execute_cpu(inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
    let (src, dst) = (inputs[0], outputs[0]);
    assert!(src != dst, "Cannot use ReLU for in-place operation");

    let src_tensor = cm.tensor_read(src);
    let dst_tensor = cm.tensor_write(dst);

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
        (DataType::Float, DataType::Float) => {
            f32_f32_cpu(sa, c, src_bytes, dst_ptr);
        }
        _ => unimplemented!(
            "relu.rs unimplemented cpu instruction for DataType src:{:?}, dst:{:?}",
            src_dtype,
            dst_dtype
        ),
    }
}
