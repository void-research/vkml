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

use crate::{
    ComputeManager, tensor::ComputeTarget, tensor_graph::TensorId, utils::error::VKMLError,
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
    pub fn select_operation(
        &self,
        target: &ComputeTarget,
        cm: &ComputeManager,
    ) -> Result<Option<Dispatch>, VKMLError> {
        match &self.op {
            Op::Add => add::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Concat(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Conv(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Div => div::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Expand(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Gemm(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Identity => identity::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::MatMul => matmul::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Max => max::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::MaxPool(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Min => min::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Mul => mul::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::ReduceMean(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::ReLU => relu::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Reshape(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Shape(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Sigmoid => sigmoid::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Softmax(op) => op.select_operation(&self.inputs, &self.outputs, target, cm),
            Op::Sub => sub::select_operation(&self.inputs, &self.outputs, target, cm),
            Op::TransferToDevice(op) => {
                op.select_operation(&self.inputs, &self.outputs, target, cm)
            }
        }
    }

    pub fn execute_cpu(&self, cm: &ComputeManager) {
        match &self.op {
            Op::Add => add::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Concat(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Conv(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Div => div::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Expand(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Gemm(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Identity => identity::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::MatMul => matmul::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Max => max::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::MaxPool(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Min => min::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Mul => mul::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::ReduceMean(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::ReLU => relu::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Reshape(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Shape(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Sigmoid => sigmoid::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Softmax(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
            Op::Sub => sub::execute_cpu(&self.inputs, &self.outputs, cm),
            Op::TransferToDevice(op) => op.execute_cpu(&self.inputs, &self.outputs, cm),
        }
    }
}

pub enum Dispatch {
    Gpu(VkOperation),
    Cpu,
}

pub enum VkOperation {
    Compute {
        spv: &'static [u8],
        local_size: [u32; 3],
        work_size: [u32; 3],
        push_constants: PushConstants,
    },
    ClearAndCompute {
        clear_dst: TensorId,
        spv: &'static [u8],
        local_size: [u32; 3],
        work_size: [u32; 3],
        push_constants: PushConstants,
    },
    Copy {
        src: TensorId,
        dst: TensorId,
    },
}
