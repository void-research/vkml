mod f32_f32_cpu;

use crate::ComputeManager;
use crate::VKMLError;
use crate::gpu::shader::{Shader, shader};
use crate::{
    instruction::{Dispatch, PushConstants, VkOperation, softmax::f32_f32_cpu::f32_f32_cpu},
    tensor::ComputeTarget,
    tensor_graph::TensorId,
};
use onnx_extractor::DataType;

pub static SHADER: Shader = shader!("softmax", Float);

#[derive(Debug)]
pub struct Softmax {
    pub axis: Option<i64>,
}

impl Softmax {
    fn resolve_axis(&self, rank: usize) -> usize {
        let axis = self.axis.unwrap_or(-1);
        if axis < 0 {
            (rank as i64 + axis) as usize
        } else {
            axis as usize
        }
    }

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
        let dst_dtype = dst_desc.data_type();

        match target {
            ComputeTarget::Gpu(gpu) => {
                if src_desc.data_type() != dst_dtype {
                    return Ok(None);
                }

                let Some(spv) = gpu.get_spirv(&SHADER, dst_dtype) else {
                    return Ok(None);
                };

                let dims = src_desc.dims();
                let dim = self.resolve_axis(dims.len());

                let feature_size = dims[dim] as usize;
                let batch_size = src_desc.num_elements() / feature_size;

                let local_size = [256, 1, 1];

                Ok(Some(Dispatch::Gpu(VkOperation::Compute {
                    spv,
                    local_size,
                    work_size: [(batch_size * local_size[0] as usize) as u32, 1, 1],
                    push_constants: PushConstants::new()
                        .buffer(src)
                        .buffer(dst)
                        .push(batch_size as u32)
                        .push(feature_size as u32),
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
        assert!(src != dst, "Cannot use Softmax for in-place operation");

        let src_tensor = cm.tensor_read(src);
        let dst_tensor = cm.tensor_write(dst);

        let dims = src_tensor.desc().dims();
        let dim = self.resolve_axis(dims.len());

        assert_eq!(
            dim,
            dims.len() - 1,
            "CPU Softmax currently only supports the last dimension"
        );

        let src_dtype = src_tensor.desc().data_type();
        let dst_dtype = dst_tensor.desc().data_type();

        let src_bytes = src_tensor.get_cpu_memory_slice_or_panic();
        let dst_ptr = dst_tensor.get_cpu_memory_mut_slice_or_panic();

        match (src_dtype, dst_dtype) {
            (DataType::Float, DataType::Float) => {
                f32_f32_cpu(dims, dim, src_bytes, dst_ptr);
            }
            _ => unimplemented!(
                "softmax.rs unimplemented cpu instruction for DataType src:{:?}, dst:{:?}",
                src_dtype,
                dst_dtype
            ),
        }
    }
}
