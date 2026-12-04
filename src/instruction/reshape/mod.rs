use crate::VKMLError;
use crate::utils::math::product;
use crate::{
    ComputeManager,
    instruction::{Dispatch, VkOperation},
    tensor::ComputeTarget,
    tensor_graph::TensorId,
};

#[derive(Debug)]
pub struct Reshape {
    // The target shape values as provided by the instruction (int64 values). May contain -1 and 0.
    pub shape_values: Vec<i64>,
    // allowzero forwarded from ONNX attribute
    pub allowzero: Option<i64>,
}

impl Reshape {
    pub fn select_operation(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        _cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        let (src, dst) = (inputs[0], outputs[0]);
        match target {
            ComputeTarget::Cpu => Ok(Some(Dispatch::Cpu)),
            ComputeTarget::Gpu(_) => Ok(Some(Dispatch::Gpu(VkOperation::Copy { src, dst }))),
        }
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], cm: &ComputeManager) {
        let (src, dst) = (inputs[0], outputs[0]);
        let mut new_dims = self.shape_values.clone();

        let allowzero_flag = self.allowzero.unwrap_or(0) != 0;

        if !allowzero_flag {
            let src_desc = cm.tensor_read(src).desc().clone();
            let src_dims = src_desc.dims();
            for (i, val) in new_dims.iter_mut().enumerate() {
                if *val == 0 {
                    *val = *src_dims.get(i).unwrap_or(&1);
                }
            }
        } else if new_dims.contains(&0) && new_dims.contains(&(-1)) {
            panic!("Reshape: 'allowzero' set but shape contains both 0 and -1");
        }

        let src_desc = cm.tensor_read(src).desc().clone();
        let src_num = src_desc.num_elements();
        let neg1_count = new_dims.iter().filter(|&&d| d == -1).count();
        if neg1_count > 1 {
            panic!("Reshape: more than one -1 in shape is not allowed");
        }
        if neg1_count == 1 {
            let mut prod = 1usize;
            for &d in &new_dims {
                if d == -1 {
                    continue;
                }
                if d < 0 {
                    panic!("Reshape: negative dimensions other than -1 not allowed");
                }
                prod = prod.saturating_mul(d as usize);
            }
            if prod == 0 || !src_num.is_multiple_of(prod) {
                panic!("Reshape: cannot infer -1 dimension at runtime");
            }
            let inferred = (src_num / prod) as i64;
            for v in new_dims.iter_mut() {
                if *v == -1 {
                    *v = inferred;
                }
            }
        } else {
            let prod: usize = product(&new_dims);
            if prod != src_num {
                panic!("Reshape: total elements do not match input tensor at runtime");
            }
        }

        {
            let dst_t = cm.tensor_write(dst);
            dst_t
                .desc_mut()
                .reshape(new_dims)
                .expect("Invalid reshape at runtime");
        }

        let src_tensor = cm.tensor_read(src);
        let dst_tensor = cm.tensor_write(dst);

        dst_tensor.write(&src_tensor.read());
    }
}
