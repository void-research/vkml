mod f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::utils::{OnnxAutoPad, calc_begin_and_end_pads};
use crate::{
    instruction::{PushConstants, maxpool::f32_f32_cpu::f32_f32_cpu},
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

pub static MAXPOOL_1D_SHADER: Shader = shader!("maxpool_1d");
pub static MAXPOOL_2D_SHADER: Shader = shader!("maxpool_2d");
pub static MAXPOOL_3D_SHADER: Shader = shader!("maxpool_3d");

#[derive(Debug)]
pub struct MaxPool {
    pub auto_pad: OnnxAutoPad,
    pub dilations: Vec<i64>,
    pub kernel_shape: Vec<i64>,
    pub pads: Vec<i64>,
    pub strides: Vec<i64>,
    pub ceil_mode: bool,
}

impl MaxPool {
    fn compute_pads(&self, src_desc: &TensorDesc) -> Vec<i64> {
        let (pb, _pe) = calc_begin_and_end_pads(
            self.auto_pad.clone(),
            &self.pads,
            &self.kernel_shape,
            &self.strides,
            &self.dilations,
            src_desc.dims(),
        );
        pb
    }

    pub fn supports(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        descs: &[TensorDesc],
    ) -> Result<bool, VKMLError> {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_desc = &descs[src];
        let dst_desc = &descs[dst];
        let spatial_rank = src_desc.ndim().saturating_sub(2);
        if !(1..=3).contains(&spatial_rank) {
            return Err(VKMLError::Instruction(format!(
                "MaxPool instruction {:?}: spatial rank must be 1, 2, or 3, got {}",
                self, spatial_rank
            )));
        }

        let dtype = src_desc.data_type();
        match target {
            ComputeTarget::Cpu => {
                Ok(dtype == DataType::Float && dst_desc.data_type() == DataType::Float)
            }
            ComputeTarget::Gpu(gpu) => {
                Ok(dst_desc.data_type() == dtype
                    && gpu.get_spirv(&MAXPOOL_2D_SHADER, dtype).is_some())
            }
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
        let dst_desc = tensors.read(dst).desc();
        let spatial_rank = src_desc.ndim().saturating_sub(2);
        let dtype = src_desc.data_type();
        let src_dims = src_desc.dims();
        let dst_dims = dst_desc.dims();
        let pb = self.compute_pads(src_desc);

        let (shader, local_size, push_constants, work_size) = match spatial_rank {
            1 => {
                let input_len = src_dims.get(2).copied().unwrap_or(1) as u32;
                let output_len = dst_dims.get(2).copied().unwrap_or(1) as u32;

                let pc = PushConstants::new()
                    .push(tensors.gpu_addr(src))
                    .push(tensors.gpu_addr(dst))
                    .push(src_dims[0] as u32)
                    .push(src_dims[1] as u32)
                    .push(input_len)
                    .push(output_len)
                    .push(self.kernel_shape.first().copied().unwrap_or(1) as u32)
                    .push(self.strides.first().copied().unwrap_or(1) as u32)
                    .push(self.dilations.first().copied().unwrap_or(1) as u32)
                    .push(pb.first().copied().unwrap_or(0) as u32);

                let total = (src_dims[0] as u32) * (src_dims[1] as u32) * output_len;
                (
                    &MAXPOOL_1D_SHADER,
                    gpu.workgroup_size_1d(),
                    pc,
                    [total, 1, 1],
                )
            }
            2 => {
                let pc = PushConstants::new()
                    .push(tensors.gpu_addr(src))
                    .push(tensors.gpu_addr(dst))
                    .push(src_dims[0] as u32)
                    .push(src_dims[1] as u32)
                    .push(src_dims[2] as u32)
                    .push(src_dims[3] as u32)
                    .push(dst_dims[2] as u32)
                    .push(dst_dims[3] as u32)
                    .push(self.kernel_shape.first().copied().unwrap_or(1) as u32)
                    .push(self.kernel_shape.get(1).copied().unwrap_or(1) as u32)
                    .push(self.strides.first().copied().unwrap_or(1) as u32)
                    .push(self.strides.get(1).copied().unwrap_or(1) as u32)
                    .push(self.dilations.first().copied().unwrap_or(1) as u32)
                    .push(self.dilations.get(1).copied().unwrap_or(1) as u32)
                    .push(pb.first().copied().unwrap_or(0) as u32)
                    .push(pb.get(1).copied().unwrap_or(0) as u32);

                let out_w = dst_dims[3] as u32;
                let out_h = dst_dims[2] as u32;
                let batch_nc = (dst_dims[0] as u32) * (dst_dims[1] as u32);

                (
                    &MAXPOOL_2D_SHADER,
                    gpu.workgroup_size_2d(),
                    pc,
                    [out_w, out_h, batch_nc],
                )
            }
            3 => {
                let pc = PushConstants::new()
                    .push(tensors.gpu_addr(src))
                    .push(tensors.gpu_addr(dst))
                    .push(src_dims[0] as u32)
                    .push(src_dims[1] as u32)
                    .push(src_dims[2] as u32)
                    .push(src_dims[3] as u32)
                    .push(src_dims[4] as u32)
                    .push(dst_dims[2] as u32)
                    .push(dst_dims[3] as u32)
                    .push(dst_dims[4] as u32)
                    .push(self.kernel_shape.first().copied().unwrap_or(1) as u32)
                    .push(self.kernel_shape.get(1).copied().unwrap_or(1) as u32)
                    .push(self.kernel_shape.get(2).copied().unwrap_or(1) as u32)
                    .push(self.strides.first().copied().unwrap_or(1) as u32)
                    .push(self.strides.get(1).copied().unwrap_or(1) as u32)
                    .push(self.strides.get(2).copied().unwrap_or(1) as u32)
                    .push(self.dilations.first().copied().unwrap_or(1) as u32)
                    .push(self.dilations.get(1).copied().unwrap_or(1) as u32)
                    .push(self.dilations.get(2).copied().unwrap_or(1) as u32)
                    .push(pb.first().copied().unwrap_or(0) as u32)
                    .push(pb.get(1).copied().unwrap_or(0) as u32)
                    .push(pb.get(2).copied().unwrap_or(0) as u32);

                let out_w = dst_dims[4] as u32;
                let out_h = dst_dims[3] as u32;
                let out_d = dst_dims[2] as u32;
                let total_z = out_d * (dst_dims[0] as u32) * (dst_dims[1] as u32);

                (
                    &MAXPOOL_3D_SHADER,
                    gpu.workgroup_size_3d(),
                    pc,
                    [out_w, out_h, total_z],
                )
            }
            _ => unreachable!(),
        };

        let spv = gpu.get_spirv(shader, dtype).ok_or_else(|| {
            VKMLError::Instruction(format!(
                "MaxPool: unsupported dtype {:?} on {}",
                dtype,
                gpu.device_name()
            ))
        })?;

        gpu.record_dispatch(cb, spv, local_size, work_size, push_constants.as_bytes());
        Ok(())
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_guard = tensors.read(src);
        let src_desc = src_guard.desc();
        let src_bytes = src_guard.get_cpu_memory_slice_or_panic();

        let dst_guard = tensors.write(dst);
        let dst_desc = dst_guard.desc().clone();
        let dst_ptr = dst_guard.get_cpu_memory_mut_slice_or_panic();

        let pads_begin = self.compute_pads(src_desc);

        let src_dtype = src_desc.data_type();
        let dst_dtype = dst_desc.data_type();
        match (src_dtype, dst_dtype) {
            (DataType::Float, DataType::Float) => {
                f32_f32_cpu(
                    src_desc.dims(),
                    dst_desc.dims(),
                    src_bytes,
                    dst_ptr,
                    &self.kernel_shape,
                    &self.strides,
                    &pads_begin,
                    &self.dilations,
                );
            }
            _ => unimplemented!(
                "MaxPool: unimplemented CPU for DataType src:{:?}, dst:{:?}",
                src_dtype,
                dst_dtype
            ),
        }
    }
}
