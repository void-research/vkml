use crate::gpu::device::MAX_PUSH_CONSTANT_BYTES;

pub struct PushConstants {
    data: [u8; MAX_PUSH_CONSTANT_BYTES],
    len: usize,
}

impl PushConstants {
    pub fn new() -> Self {
        Self {
            data: [0; MAX_PUSH_CONSTANT_BYTES],
            len: 0,
        }
    }

    pub fn push<T: Copy>(mut self, val: T) -> Self {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        let start = (self.len + align - 1) & !(align - 1);
        assert!(
            start + size <= MAX_PUSH_CONSTANT_BYTES,
            "Push constants limit exceeded"
        );
        unsafe {
            std::ptr::write_unaligned(self.data.as_mut_ptr().add(start) as *mut T, val);
        }
        self.len = start + size;
        self
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

impl Default for PushConstants {
    fn default() -> Self {
        Self::new()
    }
}
