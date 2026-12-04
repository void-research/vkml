use std::{ffi::c_void, ptr};
use vulkanalia::vk::{self, DeviceV1_0, DeviceV1_3, Handle};

use crate::gpu::{Gpu, GpuMemory};

impl Gpu {
    fn create_pipeline(&self, shader_code: &[u8], local_size: [u32; 3]) -> vk::Pipeline {
        unsafe {
            let shader_info = vk::ShaderModuleCreateInfo {
                s_type: vk::StructureType::SHADER_MODULE_CREATE_INFO,
                next: std::ptr::null(),
                flags: vk::ShaderModuleCreateFlags::empty(),
                code_size: shader_code.len(),
                code: shader_code.as_ptr() as *const u32,
            };

            let shader_module = self
                .device
                .create_shader_module(&shader_info, None)
                .expect("Failed to create shader module");

            // Prepare specialization constants so shaders compiled to use
            // specialization IDs 0,1,2 for local_size_x/y/z will receive
            // the chosen local workgroup sizes at pipeline creation time.
            let spec_entries = [
                vk::SpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: 4,
                },
                vk::SpecializationMapEntry {
                    constant_id: 1,
                    offset: 4,
                    size: 4,
                },
                vk::SpecializationMapEntry {
                    constant_id: 2,
                    offset: 8,
                    size: 4,
                },
            ];

            let spec_info = vk::SpecializationInfo {
                map_entry_count: spec_entries.len() as u32,
                map_entries: spec_entries.as_ptr(),
                data_size: (local_size.len() * std::mem::size_of::<u32>()),
                data: local_size.as_ptr() as *const c_void,
            };

            let pipeline_info = vk::ComputePipelineCreateInfo {
                s_type: vk::StructureType::COMPUTE_PIPELINE_CREATE_INFO,
                next: std::ptr::null(),
                flags: vk::PipelineCreateFlags::empty(),
                stage: vk::PipelineShaderStageCreateInfo {
                    s_type: vk::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO,
                    next: std::ptr::null(),
                    flags: vk::PipelineShaderStageCreateFlags::empty(),
                    stage: vk::ShaderStageFlags::COMPUTE,
                    module: shader_module,
                    name: c"main".as_ptr(),
                    specialization_info: &spec_info,
                },
                layout: self.pipeline_layout,
                base_pipeline_handle: vk::Pipeline::null(),
                base_pipeline_index: -1,
            };

            let pipeline = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                .expect("Failed to create compute pipeline")
                .0[0];

            self.device.destroy_shader_module(shader_module, None);

            pipeline
        }
    }

    fn get_or_create_pipeline(&self, spv: &'static [u8], local_size: [u32; 3]) -> vk::Pipeline {
        let key = (spv.as_ptr() as usize, local_size);
        let mut pipelines = self.pipelines.lock().unwrap();

        if let Some(&pipeline) = pipelines.get(&key) {
            return pipeline;
        }

        let pipeline = self.create_pipeline(spv, local_size);
        pipelines.insert(key, pipeline);
        pipeline
    }

    pub fn record_dispatch(
        &self,
        command_buffer: vk::CommandBuffer,
        spv: &'static [u8],
        local_size: [u32; 3],
        work_size: [u32; 3],
        push_constants: &[u8],
    ) {
        let pipeline = self.get_or_create_pipeline(spv, local_size);
        let dispatch_x = work_size[0].div_ceil(local_size[0]);
        let dispatch_y = work_size[1].div_ceil(local_size[1]);
        let dispatch_z = work_size[2].div_ceil(local_size[2]);

        unsafe {
            self.device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::COMPUTE, pipeline);

            if !push_constants.is_empty() {
                self.device.cmd_push_constants(
                    command_buffer,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }

            self.device
                .cmd_dispatch(command_buffer, dispatch_x, dispatch_y, dispatch_z);
        }
    }

    pub fn record_fill_zero_and_barrier(&self, command_buffer: vk::CommandBuffer, dst: &GpuMemory) {
        unsafe {
            self.device
                .cmd_fill_buffer(command_buffer, dst.buffer, 0, dst.size, 0);

            let buffer_barrier = vk::BufferMemoryBarrier2 {
                s_type: vk::StructureType::BUFFER_MEMORY_BARRIER_2,
                next: ptr::null(),
                src_stage_mask: vk::PipelineStageFlags2::ALL_TRANSFER,
                src_access_mask: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage_mask: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access_mask: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                buffer: dst.buffer,
                offset: 0,
                size: dst.size,
            };
            let dep_info = vk::DependencyInfo {
                s_type: vk::StructureType::DEPENDENCY_INFO,
                next: ptr::null(),
                dependency_flags: vk::DependencyFlags::empty(),
                memory_barrier_count: 0,
                memory_barriers: ptr::null(),
                buffer_memory_barrier_count: 1,
                buffer_memory_barriers: &buffer_barrier,
                image_memory_barrier_count: 0,
                image_memory_barriers: ptr::null(),
            };
            self.device.cmd_pipeline_barrier2(command_buffer, &dep_info);
        }
    }

    pub fn record_copy(&self, command_buffer: vk::CommandBuffer, src: &GpuMemory, dst: &GpuMemory) {
        let copy_region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: src.size,
        };

        unsafe {
            self.device
                .cmd_copy_buffer(command_buffer, src.buffer, dst.buffer, &[copy_region]);
        }
    }
}
