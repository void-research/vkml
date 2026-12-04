mod f32_f32_f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::gemm::f32_f32_f32_f32_cpu::f32_f32_f32_f32_cpu;
use crate::utils::broadcast_strides;
use crate::{
    instruction::PushConstants,
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

pub static GEMM_SHADER: Shader = shader!("gemm");
pub static GEMM_TILED_SHADER: Shader = shader!("gemm_tiled");

/// GEMM (General Matrix Multiplication) instruction
/// Computes Y = alpha * op(A) * op(B) + beta * C
/// where op(X) is either X or X^T depending on transpose flags
#[derive(Debug)]
pub struct Gemm {
    pub alpha: f32,
    pub beta: f32,
    pub trans_a: bool,
    pub trans_b: bool,
}

impl Gemm {
    pub fn supports(
        &self,
        inputs: &[TensorId],
        outputs: &[TensorId],
        target: &ComputeTarget,
        descs: &[TensorDesc],
    ) -> Result<bool, VKMLError> {
        let (a, b, c, y) = (inputs[0], inputs[1], inputs.get(2).copied(), outputs[0]);
        let a_desc = &descs[a];
        let b_desc = &descs[b];
        let y_desc = &descs[y];
        let c_desc = c.map(|c| &descs[c]);

        compute_gemm_dimensions(
            a_desc.dims(),
            b_desc.dims(),
            y_desc.dims(),
            self.trans_a,
            self.trans_b,
        )?;

        match target {
            ComputeTarget::Cpu => {
                let c_ok = c_desc.is_none_or(|c| c.data_type() == DataType::Float);
                Ok(a_desc.data_type() == DataType::Float
                    && b_desc.data_type() == DataType::Float
                    && y_desc.data_type() == DataType::Float
                    && c_ok)
            }
            ComputeTarget::Gpu(gpu) => {
                let y_dtype = y_desc.data_type();
                let c_ok = c_desc.is_none_or(|c| c.data_type() == y_dtype);
                Ok(a_desc.data_type() == y_dtype
                    && b_desc.data_type() == y_dtype
                    && c_ok
                    && gpu.get_spirv(&GEMM_SHADER, y_dtype).is_some())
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
        let (a, b, c, y) = (inputs[0], inputs[1], inputs.get(2).copied(), outputs[0]);
        let a_desc = tensors.read(a).desc();
        let b_desc = tensors.read(b).desc();
        let y_desc = tensors.read(y).desc();
        let c_desc = c.map(|c| tensors.read(c).desc());

        let (m, k, n) = compute_gemm_dimensions(
            a_desc.dims(),
            b_desc.dims(),
            y_desc.dims(),
            self.trans_a,
            self.trans_b,
        )?;

        let y_dtype = y_desc.data_type();

        let (shader, local_size, work_size) = if m == 1 {
            (
                &GEMM_SHADER,
                [gpu.workgroup_size_1d()[0], 1, 1],
                [n as u32, 1, 1],
            )
        } else if n == 1 {
            let wg_y = gpu
                .subgroup_size()
                .min(gpu.max_workgroup_invocations())
                .min(gpu.max_workgroup_size()[1])
                .max(1);
            (&GEMM_SHADER, [1, wg_y, 1], [1, m as u32, 1])
        } else if gpu.max_shared_memory_size() >= 512 && (m as u64) >= 8 && (n as u64) >= 8 {
            let bytes_per_thread = 2 * y_dtype.size_in_bytes().unwrap_or(4);
            let tile_dim = gpu.optimal_tiled_matrix_size(m as u32, n as u32, bytes_per_thread);
            (
                &GEMM_TILED_SHADER,
                [tile_dim, tile_dim, 1],
                [n as u32, m as u32, 1],
            )
        } else {
            (
                &GEMM_SHADER,
                gpu.workgroup_size_2d(),
                [n as u32, m as u32, 1],
            )
        };

        let spv = gpu.get_spirv(shader, y_dtype).ok_or_else(|| {
            VKMLError::Instruction(format!(
                "Gemm: unsupported dtype {:?} on {}",
                y_dtype,
                gpu.device_name()
            ))
        })?;

        let a_strides = a_desc.strides();
        let b_strides = b_desc.strides();
        let y_strides = y_desc.strides();

        let c_strides = c_desc
            .as_ref()
            .map(|c| {
                let bs = broadcast_strides(c.dims(), y_desc.dims());
                match bs.as_slice() {
                    [s0, s1] => (*s0 as u32, *s1 as u32),
                    [s1] => (0u32, *s1 as u32),
                    _ => (0u32, 0u32),
                }
            })
            .unwrap_or((0, 0));

        let has_c = c.is_some();
        let push_constants = PushConstants::new()
            .push(tensors.gpu_addr(a))
            .push(tensors.gpu_addr(b))
            .push(tensors.gpu_addr_opt(c))
            .push(tensors.gpu_addr(y))
            .push(m as u32)
            .push(k as u32)
            .push(n as u32)
            .push(a_strides[0] as u32)
            .push(a_strides[1] as u32)
            .push(b_strides[0] as u32)
            .push(b_strides[1] as u32)
            .push(y_strides[0] as u32)
            .push(y_strides[1] as u32)
            .push(c_strides.0)
            .push(c_strides.1)
            .push(if self.trans_a { 1u32 } else { 0u32 })
            .push(if self.trans_b { 1u32 } else { 0u32 })
            .push(self.alpha)
            .push(self.beta)
            .push(if has_c { 1u32 } else { 0u32 });

        gpu.record_dispatch(cb, spv, local_size, work_size, push_constants.as_bytes());
        Ok(())
    }

    pub fn execute_cpu(&self, inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
        let (a, b, c, y) = (inputs[0], inputs[1], inputs.get(2).copied(), outputs[0]);
        let a_tensor = tensors.read(a);
        let b_tensor = tensors.read(b);
        let c_tensor = c.map(|c| tensors.read(c));
        let y_tensor = tensors.write(y);

        let a_dims = a_tensor.desc().dims_usize();
        let b_dims = b_tensor.desc().dims_usize();
        let y_dims = y_tensor.desc().dims_usize();

        let a_dtype = a_tensor.desc().data_type();
        let b_dtype = b_tensor.desc().data_type();
        let c_dtype_opt = c_tensor.as_ref().map(|t| t.desc().data_type());
        let y_dtype = y_tensor.desc().data_type();

        let a_bytes = a_tensor.get_cpu_memory_slice_or_panic();
        let b_bytes = b_tensor.get_cpu_memory_slice_or_panic();
        let c_bytes = c_tensor.map(|t| t.get_cpu_memory_slice_or_panic());
        let y_bytes = y_tensor.get_cpu_memory_mut_slice_or_panic();

        match (a_dtype, b_dtype, c_dtype_opt, y_dtype) {
            (DataType::Float, DataType::Float, None, DataType::Float)
            | (DataType::Float, DataType::Float, Some(DataType::Float), DataType::Float) => {
                f32_f32_f32_f32_cpu(
                    a_dims,
                    b_dims,
                    y_dims,
                    a_bytes,
                    b_bytes,
                    c_bytes,
                    y_bytes,
                    self.alpha,
                    self.beta,
                    self.trans_a,
                    self.trans_b,
                );
            }
            _ => unimplemented!(
                "Gemm: unimplemented for DataType a:{:?}, b:{:?}, c:{}, y:{:?}",
                a_dtype,
                b_dtype,
                c_dtype_opt
                    .map(|dt| format!("{:?}", dt))
                    .unwrap_or_else(|| "None".to_string()),
                y_dtype
            ),
        }
    }
}

fn compute_gemm_dimensions(
    a_dims: &[i64],
    b_dims: &[i64],
    y_dims: &[i64],
    trans_a: bool,
    trans_b: bool,
) -> Result<(usize, usize, usize), VKMLError> {
    if a_dims.len() != 2 || b_dims.len() != 2 || y_dims.len() != 2 {
        return Err(VKMLError::Instruction(format!(
            "GEMM requires 2D tensors, got A: {:?}, B: {:?}, Y: {:?}",
            a_dims, b_dims, y_dims
        )));
    }

    // A is (M, K) or (K, M) if trans_a
    let (a_dim0, a_dim1) = (a_dims[0] as usize, a_dims[1] as usize);
    let (m, k_a) = if trans_a {
        (a_dim1, a_dim0)
    } else {
        (a_dim0, a_dim1)
    };

    // B is (K, N) or (N, K) if trans_b
    let (b_dim0, b_dim1) = (b_dims[0] as usize, b_dims[1] as usize);
    let (k_b, n) = if trans_b {
        (b_dim1, b_dim0)
    } else {
        (b_dim0, b_dim1)
    };

    // Verify K dimension matches
    if k_a != k_b {
        return Err(VKMLError::Instruction(format!(
            "GEMM: K dimension mismatch: A gives K={}, B gives K={}",
            k_a, k_b
        )));
    }

    // Verify output dimensions
    if y_dims[0] as usize != m || y_dims[1] as usize != n {
        return Err(VKMLError::Instruction(format!(
            "GEMM: output shape mismatch: expected ({}, {}), got ({}, {})",
            m, n, y_dims[0], y_dims[1]
        )));
    }

    Ok((m, k_a, n))
}
