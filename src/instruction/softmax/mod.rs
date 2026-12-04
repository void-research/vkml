mod f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::{
    instruction::{PushConstants, softmax::f32_f32_cpu::f32_f32_cpu},
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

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

    pub fn supports(
        &self,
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
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        gpu: &Gpu,
        cb: vk::CommandBuffer,
        tensors: &TensorStore,
    ) -> Result<(), VKMLError> {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_desc = tensors.read(src).desc();
        let dst_dtype = tensors.read(dst).desc().data_type();

        let spv = gpu.get_spirv(&SHADER, dst_dtype).ok_or_else(|| {
            VKMLError::Instruction(format!(
                "Softmax: unsupported dtype {:?} on {}",
                dst_dtype,
                gpu.device_name()
            ))
        })?;

        let dims = src_desc.dims();
        let dim = self.resolve_axis(dims.len());
        let feature_size = dims[dim] as usize;
        let batch_size = src_desc.num_elements() / feature_size;
        let local_size = [256, 1, 1];

        let push_constants = PushConstants::new()
            .push(tensors.gpu_addr(src))
            .push(tensors.gpu_addr(dst))
            .push(batch_size as u32)
            .push(feature_size as u32);

        gpu.record_dispatch(
            cb,
            spv,
            local_size,
            [(batch_size * local_size[0] as usize) as u32, 1, 1],
            push_constants.as_bytes(),
        );
        Ok(())
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
        let (src, dst) = (inputs[0], outputs[0]);
        assert!(src != dst, "Cannot use Softmax for in-place operation");

        let src_tensor = tensors.read(src);
        let dst_tensor = tensors.write(dst);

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
