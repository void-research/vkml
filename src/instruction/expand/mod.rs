mod f32_f32_cpu;

use crate::ComputeManager;
use crate::VKMLError;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::expand::f32_f32_cpu::f32_f32_cpu;
use crate::utils::math::broadcast_strides;
use crate::{
    instruction::{Dispatch, PushConstants, VkOperation},
    tensor::ComputeTarget,
    tensor_graph::TensorId,
};
use onnx_extractor::DataType;

pub static SHADER: Shader = shader!("expand");

#[derive(Debug)]
pub struct Expand {
    pub shape_values: Vec<i64>,
}

impl Expand {
    pub fn select_operation(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_desc = cm.tensor_desc(src);
        let dst_desc = cm.tensor_desc(dst);
        let dst_dims = dst_desc.dims();
        let dst_dtype = dst_desc.data_type();

        if dst_dims.len() > 8 {
            return Err(VKMLError::Instruction(format!(
                "Expand instruction {:?}: tensor rank exceeds max supported 8 (got {})",
                self,
                dst_dims.len()
            )));
        }

        match target {
            ComputeTarget::Gpu(gpu) => {
                if src_desc.data_type() != dst_dtype {
                    return Ok(None);
                }

                let Some(spv) = gpu.get_spirv(&SHADER, dst_dtype) else {
                    return Ok(None);
                };

                let rank = dst_dims.len() as u32;

                let mut dims_arr = [0u32; 8];
                for (i, &d) in dst_dims.iter().enumerate().take(8) {
                    dims_arr[i] = d as u32;
                }

                let strides_src_usize = broadcast_strides(src_desc.dims(), dst_dims);

                let mut strides_src_arr = [0u32; 8];
                for (i, &s) in strides_src_usize.iter().enumerate().take(8) {
                    strides_src_arr[i] = s as u32;
                }

                let num_elements = dst_desc.num_elements() as u32;
                let local_size = gpu.workgroup_size_1d();

                Ok(Some(Dispatch::Gpu(VkOperation::Compute {
                    spv,
                    local_size,
                    work_size: [num_elements, 1, 1],
                    push_constants: PushConstants::new()
                        .buffer(src)
                        .buffer(dst)
                        .push(num_elements)
                        .push(rank)
                        .push(dims_arr)
                        .push(strides_src_arr),
                })))
            }
            ComputeTarget::Cpu => {
                let compatible =
                    src_desc.data_type() == DataType::Float && dst_dtype == DataType::Float;
                if compatible {
                    Ok(Some(Dispatch::Cpu))
                } else {
                    Ok(None)
                }
            }
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_tensor = cm.tensor_read(src);
        let dst_tensor = cm.tensor_write(dst);

        let src_dims = src_tensor.desc().dims();
        let dst_dims = dst_tensor.desc().dims().to_vec();

        let src_rank = src_dims.len();
        let dst_rank = dst_dims.len();

        let mut padded_src_dims = vec![1; dst_rank];
        let offset = dst_rank.saturating_sub(src_rank);
        for (i, &dim) in src_dims.iter().enumerate() {
            padded_src_dims[offset + i] = dim;
        }

        for i in 0..dst_rank {
            let src_dim = padded_src_dims[i];
            let dst_dim = dst_dims[i];
            if src_dim != dst_dim && src_dim != 1 {
                panic!(
                    "Expand: incompatible shapes src={:?} (padded={:?}), dst={:?}",
                    src_dims, padded_src_dims, dst_dims
                );
            }
        }

        let strides_src = broadcast_strides(src_dims, &dst_dims);

        let src_dtype = src_tensor.desc().data_type();
        let dst_dtype = dst_tensor.desc().data_type();

        let src_bytes = src_tensor.get_cpu_memory_slice_or_panic();
        let dst_ptr = dst_tensor.get_cpu_memory_mut_slice_or_panic();

        match (src_dtype, dst_dtype) {
            (DataType::Float, DataType::Float) => {
                f32_f32_cpu(strides_src, dst_dims, src_bytes, dst_ptr)
            }
            _ => unimplemented!(
                "expand.rs unimplemented cpu instruction for DataType src:{:?}, dst:{:?}",
                src_dtype,
                dst_dtype
            ),
        }
    }
}
