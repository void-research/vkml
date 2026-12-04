mod f32_cpu;

use crate::VKMLError;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::reducemean::f32_cpu::f32_cpu;
use crate::instruction::{Dispatch, PushConstants, VkOperation};
use crate::{
    ComputeManager,
    tensor::{ComputeTarget, TensorDesc},
    tensor_graph::TensorId,
};
use onnx_extractor::DataType;

pub static SHADER: Shader = shader!("reducemean");

#[derive(Debug)]
pub struct ReduceMean {
    pub axes: Option<Vec<i64>>,
    pub keepdims: i64,
    pub noop_with_empty_axes: i64,
}

impl ReduceMean {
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

                let rank = src_desc.ndim() as i64;
                let axes_vec: Vec<i64> = if let Some(a) = &self.axes {
                    a.clone()
                } else if self.noop_with_empty_axes != 0 {
                    Vec::new()
                } else {
                    (0..rank).collect()
                };

                if axes_vec.is_empty() && self.noop_with_empty_axes != 0 {
                    return Ok(Some(Dispatch::Gpu(VkOperation::Copy { src, dst })));
                }

                let mut reduction_size: u64 = 1;
                for &a in &axes_vec {
                    reduction_size *= src_desc.dims()[a as usize] as u64;
                }

                let out_elements = dst_desc.num_elements() as u32;
                let local_size = gpu.workgroup_size_1d();

                Ok(Some(Dispatch::Gpu(VkOperation::Compute {
                    spv,
                    local_size,
                    work_size: [out_elements, 1, 1],
                    push_constants: PushConstants::new()
                        .buffer(src)
                        .buffer(dst)
                        .push(out_elements)
                        .push(reduction_size as u32),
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
        let src_t = cm.tensor_read(src);
        let src_desc = src_t.desc();
        let src_dims = src_desc.dims().to_vec();
        let rank = src_dims.len() as i64;

        let axes_vec: Vec<i64> = if let Some(a) = &self.axes {
            a.clone()
        } else if self.noop_with_empty_axes != 0 {
            Vec::new()
        } else {
            (0..rank).collect()
        };

        if axes_vec.is_empty() && self.noop_with_empty_axes != 0 {
            let src_bytes = src_t.get_cpu_memory_slice_or_panic();
            let dst_t = cm.tensor_write(dst);
            *dst_t.desc_mut() = src_desc.clone();
            dst_t
                .get_cpu_memory_mut_slice_or_panic()
                .copy_from_slice(src_bytes);
            return;
        }

        let keep = self.keepdims != 0;
        let mut out_dims: Vec<i64> = Vec::new();
        for (i, &d) in src_dims.iter().enumerate() {
            if axes_vec.contains(&(i as i64)) {
                if keep {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(d);
            }
        }
        if !keep && out_dims.is_empty() {
            out_dims.push(1);
        }

        let dst_t = cm.tensor_write(dst);
        *dst_t.desc_mut() = TensorDesc::new(out_dims.clone(), src_desc.data_type());

        let src_bytes = src_t.get_cpu_memory_slice_or_panic();
        let out_bytes = dst_t.get_cpu_memory_mut_slice_or_panic();

        match src_desc.data_type() {
            DataType::Float => {
                f32_cpu(src_bytes, &src_dims, &axes_vec, keep, out_bytes);
            }
            _ => unimplemented!(
                "ReduceMean CPU: DataType {:?} not implemented",
                src_desc.data_type()
            ),
        }
    }
}
