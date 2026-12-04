pub mod add;
pub mod concat;
pub mod conv;
pub mod div;
pub mod expand;
pub mod gemm;
pub mod identity;
pub mod matmul;
pub mod max;
pub mod maxpool;
pub mod min;
pub mod mul;
pub mod reducemean;
pub mod relu;
pub mod reshape;
pub mod shape;
pub mod sigmoid;
pub mod softmax;
pub mod sub;
pub mod transfer;

pub use concat::Concat;
pub use conv::Conv;
pub use expand::Expand;
pub use gemm::Gemm;
pub use maxpool::MaxPool;
pub use reducemean::ReduceMean;
pub use reshape::Reshape;
pub use shape::Shape;
pub use softmax::Softmax;
pub use transfer::TransferToDevice;

pub use crate::gpu::PushConstants;

use vulkanalia::vk;

use crate::{
    gpu::Gpu,
    tensor::{ComputeTarget, TensorDesc, TensorId, TensorStore},
    utils::{Optimisations, error::VKMLError},
};

#[derive(Debug)]
pub struct Instruction {
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub op: Op,
}

#[derive(Debug)]
pub enum Op {
    Add,
    Concat(Concat),
    Conv(Conv),
    Div,
    Expand(Expand),
    Gemm(Gemm),
    Identity,
    MatMul,
    Max,
    MaxPool(MaxPool),
    Min,
    Mul,
    ReduceMean(ReduceMean),
    ReLU,
    Reshape(Reshape),
    Shape(Shape),
    Sigmoid,
    Softmax(Softmax),
    Sub,
    TransferToDevice(TransferToDevice),
}

impl Instruction {
    pub fn supports(
        &self,
        target: &ComputeTarget,
        descs: &[TensorDesc],
    ) -> Result<bool, VKMLError> {
        match &self.op {
            Op::Add => add::supports(&self.inputs, &self.outputs, target, descs),
            Op::Concat(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Conv(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Div => div::supports(&self.inputs, &self.outputs, target, descs),
            Op::Expand(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Gemm(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Identity => Ok(true),
            Op::MatMul => matmul::supports(&self.inputs, &self.outputs, target, descs),
            Op::Max => max::supports(&self.inputs, &self.outputs, target, descs),
            Op::MaxPool(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Min => min::supports(&self.inputs, &self.outputs, target, descs),
            Op::Mul => mul::supports(&self.inputs, &self.outputs, target, descs),
            Op::ReduceMean(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::ReLU => relu::supports(&self.inputs, &self.outputs, target, descs),
            Op::Reshape(_) => Ok(true),
            Op::Shape(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Sigmoid => sigmoid::supports(&self.inputs, &self.outputs, target, descs),
            Op::Softmax(op) => op.supports(&self.inputs, &self.outputs, target, descs),
            Op::Sub => sub::supports(&self.inputs, &self.outputs, target, descs),
            Op::TransferToDevice(_) => Ok(matches!(target, ComputeTarget::Cpu)),
        }
    }

    pub fn record_gpu(
        &self,
        gpu: &Gpu,
        cb: vk::CommandBuffer,
        tensors: &TensorStore,
        opts: &Optimisations,
    ) -> Result<(), VKMLError> {
        match &self.op {
            Op::Add => add::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Conv(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors, opts),
            Op::Div => div::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Expand(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Gemm(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Identity => identity::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::MatMul => matmul::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Max => max::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::MaxPool(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Min => min::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Mul => mul::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::ReduceMean(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::ReLU => relu::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Reshape(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Shape(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Sigmoid => sigmoid::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Softmax(op) => op.record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Sub => sub::record_gpu(&self.inputs, &self.outputs, gpu, cb, tensors),
            Op::Concat(_) | Op::TransferToDevice(_) => Err(VKMLError::Instruction(format!(
                "Cannot record CPU-only instruction {:?} on {}",
                self,
                gpu.device_name()
            ))),
        }
    }

    pub fn execute_cpu(&self, tensors: &TensorStore) {
        match &self.op {
            Op::Add => add::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Concat(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Conv(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Div => div::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Expand(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Gemm(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Identity => identity::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::MatMul => matmul::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Max => max::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::MaxPool(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Min => min::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Mul => mul::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::ReduceMean(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::ReLU => relu::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Reshape(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Shape(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Sigmoid => sigmoid::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Softmax(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::Sub => sub::execute_cpu(&self.inputs, &self.outputs, tensors),
            Op::TransferToDevice(op) => op.execute_cpu(&self.inputs, &self.outputs, tensors),
        }
    }
}
