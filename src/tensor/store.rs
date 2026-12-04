use std::cell::UnsafeCell;

use crate::tensor::{Tensor, TensorId};

pub struct TensorStore {
    cells: Vec<UnsafeCell<Tensor>>,
}

unsafe impl Sync for TensorStore {}

impl TensorStore {
    pub fn from_vec(tensors: Vec<Tensor>) -> Self {
        Self {
            cells: tensors.into_iter().map(UnsafeCell::new).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn read(&self, id: TensorId) -> &Tensor {
        unsafe { &*self.cells[id].get() }
    }

    // safety: uses UnsafeCell; scheduler guarantees exclusive mutable access
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn write(&self, id: TensorId) -> &mut Tensor {
        unsafe { &mut *self.cells[id].get() }
    }

    pub fn gpu_addr(&self, id: TensorId) -> u64 {
        self.read(id).get_gpu_memory_or_panic().device_address
    }

    pub fn gpu_addr_opt(&self, id: Option<TensorId>) -> u64 {
        id.map_or(0, |id| self.gpu_addr(id))
    }
}
