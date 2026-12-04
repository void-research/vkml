mod f32_cpu;

use crate::{
    instruction::concat::f32_cpu::f32_cpu,
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
    utils::error::VKMLError,
};
use onnx_extractor::DataType;

#[derive(Debug)]
pub struct Concat {
    pub dim: usize,
}

impl Concat {
    pub fn supports(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        descs: &[TensorDesc],
    ) -> Result<bool, VKMLError> {
        let dst = outputs[0];
        if inputs.is_empty() {
            return Err(VKMLError::Instruction("Concat has no sources".into()));
        }

        match target {
            ComputeTarget::Gpu(_) => Ok(false),
            ComputeTarget::Cpu => {
                if self.dim != 1 {
                    return Ok(false);
                }
                let first_desc = &descs[inputs[0]];
                if first_desc.dims().len() != 2 || first_desc.data_type() != DataType::Float {
                    return Ok(false);
                }
                if descs[dst].data_type() != DataType::Float {
                    return Ok(false);
                }
                for &src_id in inputs {
                    let desc = &descs[src_id];
                    if desc.data_type() != DataType::Float || desc.dims().len() != 2 {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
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
        let first_desc = tensors.read(first_source).desc().dims();
        assert_eq!(first_desc.len(), 2, "Concat only supports 2D tensors");
        let batch_size = first_desc[0] as usize;

        let mut total_features: usize = 0;
        let mut source_features: Vec<usize> = Vec::with_capacity(inputs.len());
        for &src_id in inputs {
            let src_desc = tensors.read(src_id).desc().dims();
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

        let dst_desc = tensors.read(dst).desc().dims();
        assert_eq!(dst_desc.len(), 2, "Destination tensor must be 2D");
        assert_eq!(
            dst_desc[0] as usize, batch_size,
            "Destination batch size mismatch"
        );
        assert_eq!(
            dst_desc[1] as usize, total_features,
            "Destination feature size mismatch"
        );

        let mut src_bytes_vec: Vec<&[u8]> = Vec::with_capacity(inputs.len());
        let mut src_dims_vec: Vec<Vec<i64>> = Vec::with_capacity(inputs.len());
        for &src_id in inputs {
            let src_tensor = tensors.read(src_id);
            src_bytes_vec.push(src_tensor.get_cpu_memory_slice_or_panic());
            src_dims_vec.push(src_tensor.desc().dims().to_vec());
        }

        let dst_tensor = tensors.write(dst);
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
