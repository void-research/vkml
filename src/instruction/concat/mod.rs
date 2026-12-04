mod f32_cpu;

use crate::{
    ComputeManager,
    instruction::{Dispatch, concat::f32_cpu::f32_cpu},
    tensor::ComputeTarget,
    tensor_graph::TensorId,
    utils::error::VKMLError,
};
use onnx_extractor::DataType;

#[derive(Debug)]
pub struct Concat {
    pub dim: usize,
}

impl Concat {
    pub fn select_operation(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        let dst = outputs[0];
        if inputs.is_empty() {
            return Err(VKMLError::Instruction("Concat has no sources".into()));
        }

        match target {
            ComputeTarget::Gpu(_) => Ok(None),
            ComputeTarget::Cpu => {
                if self.dim != 1 {
                    return Ok(None);
                }
                let first_desc = cm.tensor_desc(inputs[0]);
                if first_desc.dims().len() != 2 || first_desc.data_type() != DataType::Float {
                    return Ok(None);
                }
                if cm.tensor_desc(dst).data_type() != DataType::Float {
                    return Ok(None);
                }
                for &src_id in inputs {
                    let desc = cm.tensor_desc(src_id);
                    if desc.data_type() != DataType::Float || desc.dims().len() != 2 {
                        return Ok(None);
                    }
                }
                Ok(Some(Dispatch::Cpu))
            }
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
        let dst = outputs[0];
        assert_eq!(
            self.dim, 1,
            "CPU Concat only implemented for dimension 1, got {}",
            self.dim
        );
        assert!(
            !inputs.is_empty(),
            "Concat requires at least one source tensor"
        );

        let first_source = inputs[0];
        let first_desc = cm.tensor_read(first_source).desc().dims();
        assert_eq!(first_desc.len(), 2, "Concat only supports 2D tensors");
        let batch_size = first_desc[0] as usize;

        let mut total_features: usize = 0;
        let mut source_features: Vec<usize> = Vec::with_capacity(inputs.len());
        for &src_id in inputs {
            let src_desc = cm.tensor_read(src_id).desc().dims();
            assert_eq!(
                src_desc.len(),
                2,
                "All source tensors must be 2D for Concat"
            );
            assert_eq!(
                src_desc[0] as usize, batch_size,
                "All source tensors must have same batch size"
            );
            let feat = src_desc[1] as usize;
            source_features.push(feat);
            total_features += feat;
        }

        let dst_desc = cm.tensor_read(dst).desc().dims();
        assert_eq!(dst_desc.len(), 2, "Destination tensor must be 2D");
        assert_eq!(
            dst_desc[0] as usize, batch_size,
            "Destination batch size mismatch"
        );
        assert_eq!(
            dst_desc[1] as usize, total_features,
            "Destination feature size mismatch"
        );

        let mut owned_src_bytes: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());
        let mut src_dims_vec: Vec<Vec<i64>> = Vec::with_capacity(inputs.len());
        for &src_id in inputs {
            let src_tensor = cm.tensor_read(src_id);
            let src_slice = src_tensor.get_cpu_memory_slice_or_panic();
            owned_src_bytes.push(src_slice.to_vec());
            src_dims_vec.push(src_tensor.desc().dims().to_vec());
        }

        let src_bytes_vec: Vec<&[u8]> = owned_src_bytes.iter().map(|v| v.as_slice()).collect();

        let dst_tensor = cm.tensor_write(dst);
        let op_datatype = dst_tensor.desc().data_type();

        let dst_bytes = dst_tensor.get_cpu_memory_mut_slice_or_panic();

        match op_datatype {
            DataType::Float => {
                f32_cpu(&src_bytes_vec, &src_dims_vec, self.dim, dst_desc, dst_bytes);
            }
            _ => unimplemented!(
                "concat.rs unimplemented cpu instruction for DataType {:?}",
                dst_tensor.desc().data_type()
            ),
        }
    }
}
