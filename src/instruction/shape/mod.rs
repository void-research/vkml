use crate::VKMLError;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::{Dispatch, PushConstants, VkOperation};
use crate::tensor::{ComputeTarget, TensorDesc};
use crate::{ComputeManager, tensor_graph::TensorId};
use onnx_extractor::DataType;

pub static SHADER: Shader = shader!("shape", [Int64]);

#[derive(Debug)]
pub struct Shape {
    pub start: Option<i64>,
    pub end: Option<i64>,
}

impl Shape {
    pub fn select_operation(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        let (src, dst) = (inputs[0], outputs[0]);
        let dst_desc = cm.tensor_desc(dst);
        let dst_dtype = dst_desc.data_type();

        if dst_dtype != DataType::Int64 {
            return Err(VKMLError::Instruction(format!(
                "Shape instruction {:?}: destination tensor must be Int64, got {:?}",
                self, dst_dtype
            )));
        }

        match target {
            ComputeTarget::Gpu(gpu) => {
                let Some(spv) = gpu.get_spirv(&SHADER, DataType::Int64) else {
                    return Ok(None);
                };

                let src_desc = cm.tensor_desc(src);
                let rank = src_desc.ndim() as i64;

                let start = match self.start {
                    Some(s) => {
                        if s < 0 {
                            s + rank
                        } else {
                            s
                        }
                    }
                    None => 0,
                };

                let end = match self.end {
                    Some(e) => {
                        if e < 0 {
                            e + rank
                        } else {
                            e
                        }
                    }
                    None => rank,
                };

                let start = start.clamp(0, rank);
                let end = end.clamp(start, rank);
                let slice_len = end - start;

                let mut dims_lo = [0u32; 8];
                let mut dims_hi = [0u32; 8];
                for (i, &d) in src_desc.dims().iter().enumerate().take(8) {
                    let bytes = d.to_le_bytes();
                    dims_lo[i] = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    dims_hi[i] = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                }

                let local_size = gpu.workgroup_size_1d();

                Ok(Some(Dispatch::Gpu(VkOperation::Compute {
                    spv,
                    local_size,
                    work_size: [slice_len as u32, 1, 1],
                    push_constants: PushConstants::new()
                        .buffer(dst)
                        .push(slice_len as u32)
                        .push(start as u32)
                        .push(dims_lo)
                        .push(dims_hi),
                })))
            }
            ComputeTarget::Cpu => Ok(Some(Dispatch::Cpu)),
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
        let (src, dst) = (inputs[0], outputs[0]);
        let src_desc = cm.tensor_read(src).desc().clone();
        let rank = src_desc.ndim() as i64;

        let mut start = self.start.unwrap_or(0);
        let mut end = self.end.unwrap_or(rank);

        if start < 0 {
            start += rank;
        }
        if end < 0 {
            end += rank;
        }

        start = start.clamp(0, rank);
        end = end.clamp(0, rank);

        let slice_len = if start >= end {
            0usize
        } else {
            (end - start) as usize
        };

        let mut out_vals: Vec<i64> = Vec::with_capacity(slice_len);
        if slice_len > 0 {
            let dims = src_desc.dims();
            for i in start..end {
                let idx = i as usize;
                let v = *dims.get(idx).unwrap_or(&0);
                out_vals.push(v);
            }
        }

        let dst_t = cm.tensor_write(dst);
        *dst_t.desc_mut() = TensorDesc::new(vec![slice_len as i64], DataType::Int64);

        let dst_bytes = dst_t.get_cpu_memory_mut_slice_or_panic();
        let expected = slice_len.saturating_mul(8);
        if dst_bytes.len() != expected {
            panic!(
                "Shape: destination buffer size {} does not match expected {}",
                dst_bytes.len(),
                expected
            );
        }

        let mut off = 0usize;
        for &val in &out_vals {
            let be = val.to_le_bytes();
            dst_bytes[off..off + 8].copy_from_slice(&be);
            off += 8;
        }
    }
}
