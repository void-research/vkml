mod f32_f32_f32_cpu;

use crate::VKMLError;
use crate::gpu::Gpu;
use crate::gpu::shader::{Shader, shader};
use crate::instruction::matmul::f32_f32_f32_cpu::f32_f32_f32_cpu;
use crate::{
    instruction::PushConstants,
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
};
use onnx_extractor::DataType;
use vulkanalia::vk;

pub static MATMUL_1D2D: Shader = shader!("matmul_1d2d");
pub static MATMUL_1D2D_ATOMIC: Shader = shader!("matmul_1d2d_atomic", [Float, Float16]);
pub static MATMUL_2D1D: Shader = shader!("matmul_2d1d");
pub static MATMUL_2D1D_ATOMIC: Shader = shader!("matmul_2d1d_atomic", [Float, Float16]);
pub static MATMUL_2D2D: Shader = shader!("matmul_2d2d");
pub static MATMUL_3D1D: Shader = shader!("matmul_3d1d");
pub static MATMUL_1D3D: Shader = shader!("matmul_1d3d");
pub static MATMUL_TILED: Shader = shader!("matmul_tiled");

#[derive(PartialEq)]
pub enum MatMulVariant {
    D1D2,
    D2D1,
    D2D2,
    D3D1,
    D1D3,
    Tiled,
}

impl MatMulVariant {
    pub fn shader(&self) -> &'static Shader {
        match self {
            Self::D1D2 => &MATMUL_1D2D,
            Self::D2D1 => &MATMUL_2D1D,
            Self::D2D2 => &MATMUL_2D2D,
            Self::D3D1 => &MATMUL_3D1D,
            Self::D1D3 => &MATMUL_1D3D,
            Self::Tiled => &MATMUL_TILED,
        }
    }
}

pub fn supports(
    inputs: &[TensorId],
    outputs: &[TensorId],
    target: &ComputeTarget,
    descs: &[TensorDesc],
) -> Result<bool, VKMLError> {
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    let src1_desc = &descs[src1];
    let src2_desc = &descs[src2];
    let dst_desc = &descs[dst];

    let a_rank = src1_desc.dims().len();
    let b_rank = src2_desc.dims().len();

    if a_rank == 0 || b_rank == 0 {
        return Err(VKMLError::Instruction(format!(
            "MatMul({src1}, {src2} -> {dst}): 0-rank tensors unsupported (a_rank={a_rank}, b_rank={b_rank})"
        )));
    }

    if a_rank == 1 && b_rank == 1 {
        return Err(VKMLError::Instruction(format!(
            "MatMul({src1}, {src2} -> {dst}): 1D x 1D dot product unsupported (a_rank=1, b_rank=1)"
        )));
    }

    match target {
        ComputeTarget::Cpu => Ok(src1_desc.data_type() == DataType::Float
            && src2_desc.data_type() == DataType::Float
            && dst_desc.data_type() == DataType::Float),
        ComputeTarget::Gpu(gpu) => {
            let dst_dtype = dst_desc.data_type();
            if src1_desc.data_type() != dst_dtype || src2_desc.data_type() != dst_dtype {
                return Ok(false);
            }

            let Some(op) = select_variant(a_rank, b_rank, src1_desc, src2_desc, gpu) else {
                return Ok(false);
            };

            Ok(gpu.get_spirv(op.shader(), dst_dtype).is_some())
        }
    }
}

fn select_variant(
    a_rank: usize,
    b_rank: usize,
    src1_desc: &TensorDesc,
    src2_desc: &TensorDesc,
    gpu: &Gpu,
) -> Option<MatMulVariant> {
    let mut op = match (a_rank, b_rank) {
        (1, 2) => MatMulVariant::D1D2,
        (2, 1) => MatMulVariant::D2D1,
        (2, 2) => MatMulVariant::D2D2,
        (2, 3) | (3, 2) | (3, 3) => MatMulVariant::Tiled,
        (3, 1) => MatMulVariant::D3D1,
        (1, 3) => MatMulVariant::D1D3,
        _ => return None,
    };

    if op == MatMulVariant::D2D2 {
        let m = src1_desc.dims()[0] as u64;
        let n = src2_desc.dims()[1] as u64;
        if m == 1 {
            op = MatMulVariant::D1D2;
        } else if n == 1 {
            op = MatMulVariant::D2D1;
        } else if gpu.max_shared_memory_size() >= 512 && m >= 8 && n >= 8 {
            op = MatMulVariant::Tiled;
        }
    }

    Some(op)
}

pub fn record_gpu(
    inputs: &[TensorId],
    outputs: &[TensorId],
    gpu: &Gpu,
    cb: vk::CommandBuffer,
    tensors: &TensorStore,
) -> Result<(), VKMLError> {
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    let src1_desc = tensors.read(src1).desc();
    let src2_desc = tensors.read(src2).desc();
    let dst_desc = tensors.read(dst).desc();
    let dst_dtype = dst_desc.data_type();
    let a_rank = src1_desc.dims().len();
    let b_rank = src2_desc.dims().len();

    let op = select_variant(a_rank, b_rank, src1_desc, src2_desc, gpu).ok_or_else(|| {
        VKMLError::Instruction(format!(
            "MatMul: unsupported ranks ({a_rank}, {b_rank}) on {}",
            gpu.device_name()
        ))
    })?;

    let spv = gpu.get_spirv(op.shader(), dst_dtype).ok_or_else(|| {
        VKMLError::Instruction(format!(
            "MatMul: unsupported dtype {:?} on {}",
            dst_dtype,
            gpu.device_name()
        ))
    })?;

    let src1_dims = src1_desc.dims();
    let src2_dims = src2_desc.dims();
    let src1_strides = src1_desc.strides();
    let src2_strides = src2_desc.strides();
    let dst_strides = dst_desc.strides();

    let (local_size, push_constants, work_size) = match op {
        MatMulVariant::D1D2 => {
            let k = *src1_dims.last().unwrap();
            let n = src2_dims[1];

            let num_slices = 64u32;
            let max_y = gpu.max_workgroup_size()[1].max(1);
            let local_y = 1 << (128u32.min(max_y)).ilog2();
            // For Split-K to amortize workgroup barrier and atomic add overhead,
            // each thread in the slice must have at least 2 reduction iterations.
            let min_k = (num_slices * local_y * 2) as i64;

            if gpu.extensions().supports_atomic_float(dst_dtype)
                && n <= gpu.subgroup_size() as i64
                && k >= min_k
                && let Some(atomic_spv) = gpu.get_spirv(&MATMUL_1D2D_ATOMIC, dst_dtype)
            {
                let pc = PushConstants::new()
                    .push(tensors.gpu_addr(src1))
                    .push(tensors.gpu_addr(src2))
                    .push(tensors.gpu_addr(dst))
                    .push(k as u32)
                    .push(n as u32)
                    .push(num_slices)
                    .push(*src1_strides.last().unwrap() as u32)
                    .push(src2_strides[0] as u32)
                    .push(src2_strides[1] as u32)
                    .push(*dst_strides.last().unwrap() as u32);

                let local = [1, local_y, 1];
                let work = [n as u32, num_slices * local_y, 1];

                gpu.record_fill_zero_and_barrier(cb, tensors.read(dst).get_gpu_memory_or_panic());
                gpu.record_dispatch(cb, atomic_spv, local, work, pc.as_bytes());
                return Ok(());
            }

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(k as u32)
                .push(n as u32)
                .push(*src1_strides.last().unwrap() as u32)
                .push(src2_strides[0] as u32)
                .push(src2_strides[1] as u32)
                .push(*dst_strides.last().unwrap() as u32);

            let local = gpu.workgroup_size_gemv(n as u32);
            let work = [n as u32, local[1], 1];
            (local, pc, work)
        }
        MatMulVariant::D2D1 => {
            let m = src1_dims[0];
            let k = src1_dims[1];

            let num_slices = 64u32;
            let max_y = gpu.max_workgroup_size()[1].max(1);
            let local_y = 1 << (128u32.min(max_y)).ilog2();
            // For Split-K to amortize workgroup barrier and atomic add overhead,
            // each thread in the slice must have at least 2 reduction iterations.
            let min_k = (num_slices * local_y * 2) as i64;

            if gpu.extensions().supports_atomic_float(dst_dtype)
                && m <= gpu.subgroup_size() as i64
                && k >= min_k
                && let Some(atomic_spv) = gpu.get_spirv(&MATMUL_2D1D_ATOMIC, dst_dtype)
            {
                let pc = PushConstants::new()
                    .push(tensors.gpu_addr(src1))
                    .push(tensors.gpu_addr(src2))
                    .push(tensors.gpu_addr(dst))
                    .push(m as u32)
                    .push(k as u32)
                    .push(num_slices)
                    .push(src1_strides[0] as u32)
                    .push(src1_strides[1] as u32)
                    .push(*src2_strides.last().unwrap() as u32)
                    .push(*dst_strides.last().unwrap() as u32);

                let local = [1, local_y, 1];
                let work = [m as u32, num_slices * local_y, 1];

                gpu.record_fill_zero_and_barrier(cb, tensors.read(dst).get_gpu_memory_or_panic());
                gpu.record_dispatch(cb, atomic_spv, local, work, pc.as_bytes());
                return Ok(());
            }

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(m as u32)
                .push(k as u32)
                .push(src1_strides[0] as u32)
                .push(src1_strides[1] as u32)
                .push(*src2_strides.last().unwrap() as u32)
                .push(*dst_strides.last().unwrap() as u32);

            let local = gpu.workgroup_size_gemv(m as u32);
            let work = [m as u32, local[1], 1];
            (local, pc, work)
        }
        MatMulVariant::D2D2 => {
            let m = src1_dims[0];
            let k = src1_dims[1];
            let n = src2_dims[1];

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(m as u32)
                .push(k as u32)
                .push(n as u32)
                .push(src1_strides[0] as u32)
                .push(src1_strides[1] as u32)
                .push(src2_strides[0] as u32)
                .push(src2_strides[1] as u32)
                .push(dst_strides[0] as u32)
                .push(dst_strides[1] as u32);

            (gpu.workgroup_size_2d(), pc, [n as u32, m as u32, 1])
        }
        MatMulVariant::Tiled => {
            let a_rank = src1_dims.len();
            let b_rank = src2_dims.len();

            let (
                batch,
                m,
                k,
                n,
                stride_a_batch,
                stride_a0,
                stride_a1,
                stride_b_batch,
                stride_b0,
                stride_b1,
                stride_c_batch,
                stride_c0,
                stride_c1,
            ) = match (a_rank, b_rank) {
                (2, 2) => {
                    let m = src1_dims[0] as u32;
                    let k = src1_dims[1] as u32;
                    let n = src2_dims[1] as u32;
                    (
                        1,
                        m,
                        k,
                        n,
                        0,
                        src1_strides[0] as u32,
                        src1_strides[1] as u32,
                        0,
                        src2_strides[0] as u32,
                        src2_strides[1] as u32,
                        0,
                        dst_strides[0] as u32,
                        dst_strides[1] as u32,
                    )
                }
                (2, 3) => {
                    let m = src1_dims[0] as u32;
                    let k = src1_dims[1] as u32;
                    let batch = src2_dims[0] as u32;
                    let n = src2_dims[2] as u32;
                    (
                        batch,
                        m,
                        k,
                        n,
                        0,
                        src1_strides[0] as u32,
                        src1_strides[1] as u32,
                        src2_strides[0] as u32,
                        src2_strides[1] as u32,
                        src2_strides[2] as u32,
                        dst_strides[0] as u32,
                        dst_strides[1] as u32,
                        dst_strides[2] as u32,
                    )
                }
                (3, 2) => {
                    let batch = src1_dims[0] as u32;
                    let m = src1_dims[1] as u32;
                    let k = src1_dims[2] as u32;
                    let n = src2_dims[1] as u32;
                    (
                        batch,
                        m,
                        k,
                        n,
                        src1_strides[0] as u32,
                        src1_strides[1] as u32,
                        src1_strides[2] as u32,
                        0,
                        src2_strides[0] as u32,
                        src2_strides[1] as u32,
                        dst_strides[0] as u32,
                        dst_strides[1] as u32,
                        dst_strides[2] as u32,
                    )
                }
                (3, 3) => {
                    let batch_a = src1_dims[0] as u32;
                    let batch_b = src2_dims[0] as u32;
                    let batch = batch_a.max(batch_b);
                    let m = src1_dims[1] as u32;
                    let k = src1_dims[2] as u32;
                    let n = src2_dims[2] as u32;
                    let stride_a_batch = if batch_a == 1 {
                        0
                    } else {
                        src1_strides[0] as u32
                    };
                    let stride_b_batch = if batch_b == 1 {
                        0
                    } else {
                        src2_strides[0] as u32
                    };
                    (
                        batch,
                        m,
                        k,
                        n,
                        stride_a_batch,
                        src1_strides[1] as u32,
                        src1_strides[2] as u32,
                        stride_b_batch,
                        src2_strides[1] as u32,
                        src2_strides[2] as u32,
                        dst_strides[0] as u32,
                        dst_strides[1] as u32,
                        dst_strides[2] as u32,
                    )
                }
                _ => {
                    return Err(VKMLError::Instruction(format!(
                        "Unsupported MatMul_Tiled dimensions: a_rank={}, b_rank={}",
                        a_rank, b_rank
                    )));
                }
            };

            let bytes_per_thread = 2 * dst_dtype.size_in_bytes().unwrap_or(4);
            let tile_dim = gpu.optimal_tiled_matrix_size(m, n, bytes_per_thread);

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(batch)
                .push(m)
                .push(k)
                .push(n)
                .push(stride_a_batch)
                .push(stride_a0)
                .push(stride_a1)
                .push(stride_b_batch)
                .push(stride_b0)
                .push(stride_b1)
                .push(stride_c_batch)
                .push(stride_c0)
                .push(stride_c1);

            ([tile_dim, tile_dim, 1], pc, [n, m, batch])
        }
        MatMulVariant::D3D1 => {
            let batch = src1_dims[0];
            let m = src1_dims[1];
            let k = src1_dims[2];
            let total = (batch * m) as u32;

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(batch as u32)
                .push(m as u32)
                .push(k as u32)
                .push(total)
                .push(src1_strides[0] as u32)
                .push(src1_strides[1] as u32)
                .push(src1_strides[2] as u32)
                .push(src2_strides[0] as u32)
                .push(dst_strides[0] as u32)
                .push(dst_strides[1] as u32);

            let local_size = gpu.workgroup_size_1d();
            (local_size, pc, [total, 1, 1])
        }
        MatMulVariant::D1D3 => {
            let k = src1_dims[0];
            let batch = src2_dims[0];
            let n = src2_dims[2];
            let total = (batch * n) as u32;

            let pc = PushConstants::new()
                .push(tensors.gpu_addr(src1))
                .push(tensors.gpu_addr(src2))
                .push(tensors.gpu_addr(dst))
                .push(batch as u32)
                .push(k as u32)
                .push(n as u32)
                .push(total)
                .push(src1_strides[0] as u32)
                .push(src2_strides[0] as u32)
                .push(src2_strides[1] as u32)
                .push(src2_strides[2] as u32)
                .push(dst_strides[0] as u32)
                .push(dst_strides[1] as u32);

            let local_size = gpu.workgroup_size_1d();
            (local_size, pc, [total, 1, 1])
        }
    };

    gpu.record_dispatch(cb, spv, local_size, work_size, push_constants.as_bytes());
    Ok(())
}

pub fn execute_cpu(inputs: &[TensorId], outputs: &[TensorId], tensors: &TensorStore) {
    let (src1, src2, dst) = (inputs[0], inputs[1], outputs[0]);
    let src1_tensor = tensors.read(src1);
    let src2_tensor = tensors.read(src2);
    let dst_tensor = tensors.write(dst);

    let src1_dtype = src1_tensor.desc().data_type();
    let src2_dtype = src2_tensor.desc().data_type();
    let dst_dtype = dst_tensor.desc().data_type();

    let src1_dims = src1_tensor.desc().dims_usize();
    let src2_dims = src2_tensor.desc().dims_usize();
    let dst_dims = dst_tensor.desc().dims_usize();

    let src1_bytes = src1_tensor.get_cpu_memory_slice_or_panic();
    let src2_bytes = src2_tensor.get_cpu_memory_slice_or_panic();
    let dst_bytes = dst_tensor.get_cpu_memory_mut_slice_or_panic();

    match (src1_dtype, src2_dtype, dst_dtype) {
        (DataType::Float, DataType::Float, DataType::Float) => {
            f32_f32_f32_cpu(
                src1_dims, src2_dims, dst_dims, src1_bytes, src2_bytes, dst_bytes,
            );
        }
        _ => unimplemented!(
            "CPU MatMul: unimplemented for DataType src1:{:?}, src2:{:?}, dst:{:?}",
            src1_dtype,
            src2_dtype,
            dst_dtype
        ),
    }
}
