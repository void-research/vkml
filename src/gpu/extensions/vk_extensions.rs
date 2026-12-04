use crate::gpu::extensions::dtype::{bool_to_vk_bool32, vk_to_onnx_dtype};
use crate::gpu::extensions::nv_coop_matrix2::{
    CoopMatrixNV2Capabilities, query_cooperative_matrix_nv2_limits,
};
use crate::utils::error::VKMLError;
use onnx_extractor::DataType;
use std::ffi::{CStr, c_void};
use std::os::raw::c_char;
use std::ptr;
use vulkanalia::vk::{InstanceV1_0, InstanceV1_1};
use vulkanalia::{Instance, vk};

#[derive(Clone, Debug)]
pub struct CoopMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: DataType,
    pub b_type: DataType,
    pub c_type: DataType,
    pub result_type: DataType,
}

#[derive(Debug, Default)]
pub struct VkExtensions {
    memory_budget: bool,
    shader_float_16_int8: bool,
    storage_16bit: bool,
    shader_bfloat16: bool,
    shader_atomic_float: bool,
    shader_atomic_float2: bool,
    cooperative_matrix: Option<Vec<CoopMatrixShape>>,
    cooperative_matrix_nv2: Option<CoopMatrixNV2Capabilities>,
}

impl VkExtensions {
    pub const VK_KHR_COOPERATIVE_MATRIX: &'static CStr = c"VK_KHR_cooperative_matrix";
    pub const VK_NV_COOPERATIVE_MATRIX2: &'static CStr = c"VK_NV_cooperative_matrix2";
    pub const VK_EXT_MEMORY_BUDGET: &'static CStr = c"VK_EXT_memory_budget";
    pub const VK_KHR_SHADER_FLOAT16_INT8: &'static CStr = c"VK_KHR_shader_float16_int8";
    pub const VK_KHR_16BIT_STORAGE: &'static CStr = c"VK_KHR_16bit_storage";
    pub const VK_KHR_SHADER_BFLOAT16: &'static CStr = c"VK_KHR_shader_bfloat16";
    pub const VK_EXT_SHADER_ATOMIC_FLOAT: &'static CStr = c"VK_EXT_shader_atomic_float";
    pub const VK_EXT_SHADER_ATOMIC_FLOAT2: &'static CStr = c"VK_EXT_shader_atomic_float2";

    pub fn from_extension_properties(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        props: &[vk::ExtensionProperties],
    ) -> Result<Self, VKMLError> {
        let mut res = Self::default();

        for p in props {
            let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };

            match name.to_bytes() {
                b"VK_KHR_cooperative_matrix" => {
                    res.cooperative_matrix =
                        Self::query_cooperative_matrix_limits(instance, physical_device);
                }
                b"VK_NV_cooperative_matrix2" => {
                    res.cooperative_matrix_nv2 =
                        query_cooperative_matrix_nv2_limits(instance, physical_device);
                }
                b"VK_EXT_memory_budget" => res.memory_budget = true,
                b"VK_KHR_shader_float16_int8" => res.shader_float_16_int8 = true,
                b"VK_KHR_16bit_storage" => res.storage_16bit = true,
                b"VK_KHR_shader_bfloat16" => res.shader_bfloat16 = true,
                b"VK_EXT_shader_atomic_float" => {
                    res.shader_atomic_float =
                        Self::query_atomic_float_support(instance, physical_device);
                }
                b"VK_EXT_shader_atomic_float2" => {
                    res.shader_atomic_float2 =
                        Self::query_atomic_float2_support(instance, physical_device);
                }
                _ => {}
            }
        }
        Ok(res)
    }

    fn query_atomic_float_support(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> bool {
        let mut feat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2 {
            s_type: vk::StructureType::PHYSICAL_DEVICE_FEATURES_2,
            next: &mut feat as *mut _ as *mut _,
            features: Default::default(),
        };
        unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
        feat.shader_buffer_float32_atomic_add == vk::TRUE
    }

    fn query_atomic_float2_support(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> bool {
        let mut feat = vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2 {
            s_type: vk::StructureType::PHYSICAL_DEVICE_FEATURES_2,
            next: &mut feat as *mut _ as *mut _,
            features: Default::default(),
        };
        unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
        feat.shader_buffer_float16_atomic_add == vk::TRUE
    }

    fn query_cooperative_matrix_limits(
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Option<Vec<CoopMatrixShape>> {
        unsafe {
            let fp = (*instance)
                .commands()
                .get_physical_device_cooperative_matrix_properties_khr;

            let mut count: u32 = 0;
            let result = fp(physical_device, &mut count, ptr::null_mut());
            if result != vk::Result::SUCCESS || count == 0 {
                return None;
            }

            let mut properties =
                Vec::<vk::CooperativeMatrixPropertiesKHR>::with_capacity(count as usize);
            let result = fp(physical_device, &mut count, properties.as_mut_ptr());
            if result != vk::Result::SUCCESS {
                return None;
            }
            properties.set_len(count as usize);

            let shapes: Vec<CoopMatrixShape> = properties
                .iter()
                .map(|p| CoopMatrixShape {
                    m: p.m_size,
                    n: p.n_size,
                    k: p.k_size,
                    a_type: vk_to_onnx_dtype(p.a_type).unwrap_or(DataType::Undefined),
                    b_type: vk_to_onnx_dtype(p.b_type).unwrap_or(DataType::Undefined),
                    c_type: vk_to_onnx_dtype(p.c_type).unwrap_or(DataType::Undefined),
                    result_type: vk_to_onnx_dtype(p.result_type).unwrap_or(DataType::Undefined),
                })
                .collect();

            Some(shapes)
        }
    }

    fn enabled_extension_names(&self) -> Vec<*const c_char> {
        let mut v = Vec::new();

        if self.cooperative_matrix.is_some() {
            v.push(Self::VK_KHR_COOPERATIVE_MATRIX.as_ptr());
        }
        if self.cooperative_matrix_nv2.is_some() {
            v.push(Self::VK_NV_COOPERATIVE_MATRIX2.as_ptr());
        }
        if self.memory_budget {
            v.push(Self::VK_EXT_MEMORY_BUDGET.as_ptr());
        }
        if self.shader_bfloat16 {
            v.push(Self::VK_KHR_SHADER_BFLOAT16.as_ptr());
        }
        if self.shader_atomic_float {
            v.push(Self::VK_EXT_SHADER_ATOMIC_FLOAT.as_ptr());
        }
        if self.shader_atomic_float2 {
            v.push(Self::VK_EXT_SHADER_ATOMIC_FLOAT2.as_ptr());
        }

        v
    }

    pub fn with_device_features<R>(
        &self,
        f: impl FnOnce(*const c_void, &[*const c_char], &vk::PhysicalDeviceFeatures) -> R,
    ) -> R {
        let mut head: *mut c_void = ptr::null_mut();

        let mut coop_matrix_feat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR {
            s_type: vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            next: ptr::null_mut(),
            cooperative_matrix: vk::TRUE,
            cooperative_matrix_robust_buffer_access: vk::FALSE,
        };
        if self.cooperative_matrix.is_some() {
            coop_matrix_feat.next = head;
            head = ptr::from_mut(&mut coop_matrix_feat).cast();
        }

        let mut coop_matrix_nv2_feat = self.cooperative_matrix_nv2.as_ref().map(|nv2| {
            vk::PhysicalDeviceCooperativeMatrix2FeaturesNV {
                s_type: vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
                next: ptr::null_mut(),
                cooperative_matrix_workgroup_scope: bool_to_vk_bool32(nv2.features.workgroup_scope),
                cooperative_matrix_flexible_dimensions: bool_to_vk_bool32(
                    nv2.features.flexible_dimensions,
                ),
                cooperative_matrix_reductions: bool_to_vk_bool32(nv2.features.reductions),
                cooperative_matrix_conversions: bool_to_vk_bool32(nv2.features.conversions),
                cooperative_matrix_per_element_operations: bool_to_vk_bool32(
                    nv2.features.per_element_operations,
                ),
                cooperative_matrix_tensor_addressing: bool_to_vk_bool32(
                    nv2.features.tensor_addressing,
                ),
                cooperative_matrix_block_loads: bool_to_vk_bool32(nv2.features.block_loads),
            }
        });
        if let Some(feat) = &mut coop_matrix_nv2_feat {
            feat.next = head;
            head = ptr::from_mut(feat).cast();
        }

        let mut float16_int8_feat = vk::PhysicalDeviceShaderFloat16Int8Features {
            s_type: vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            next: ptr::null_mut(),
            shader_float16: vk::TRUE,
            shader_int8: vk::TRUE,
        };
        if self.shader_float_16_int8 {
            float16_int8_feat.next = head;
            head = ptr::from_mut(&mut float16_int8_feat).cast();
        }

        let mut storage_16bit_feat = vk::PhysicalDevice16BitStorageFeatures {
            s_type: vk::StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            next: ptr::null_mut(),
            storage_buffer_16bit_access: vk::TRUE,
            uniform_and_storage_buffer_16bit_access: vk::TRUE,
            storage_push_constant16: vk::FALSE,
            storage_input_output16: vk::FALSE,
        };
        if self.storage_16bit {
            storage_16bit_feat.next = head;
            head = ptr::from_mut(&mut storage_16bit_feat).cast();
        }

        let mut bfloat16_feat = vk::PhysicalDeviceShaderBfloat16FeaturesKHR {
            s_type: vk::StructureType::PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
            next: ptr::null_mut(),
            shader_b_float16_type: vk::TRUE,
            shader_b_float_16dot_product: vk::FALSE,
            shader_b_float16_cooperative_matrix: vk::TRUE,
        };
        if self.shader_bfloat16 {
            bfloat16_feat.next = head;
            head = ptr::from_mut(&mut bfloat16_feat).cast();
        }

        let mut atomic_float_feat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT {
            s_type: vk::StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
            next: ptr::null_mut(),
            shader_buffer_float32_atomic_add: vk::TRUE,
            ..Default::default()
        };
        if self.shader_atomic_float {
            atomic_float_feat.next = head;
            head = ptr::from_mut(&mut atomic_float_feat).cast();
        }

        let mut atomic_float2_feat = vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT {
            s_type: vk::StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT,
            next: ptr::null_mut(),
            shader_buffer_float16_atomic_add: vk::TRUE,
            ..Default::default()
        };
        if self.shader_atomic_float2 {
            atomic_float2_feat.next = head;
            head = ptr::from_mut(&mut atomic_float2_feat).cast();
        }

        let mut bda_feat = vk::PhysicalDeviceBufferDeviceAddressFeatures {
            s_type: vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            next: head,
            buffer_device_address: vk::TRUE,
            buffer_device_address_capture_replay: vk::FALSE,
            buffer_device_address_multi_device: vk::FALSE,
        };
        head = ptr::from_mut(&mut bda_feat).cast();

        let mut sync2_feat = vk::PhysicalDeviceSynchronization2Features {
            s_type: vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            next: head,
            synchronization2: vk::TRUE,
        };
        head = ptr::from_mut(&mut sync2_feat).cast();

        let mut timeline_feat = vk::PhysicalDeviceTimelineSemaphoreFeatures {
            s_type: vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            next: head,
            timeline_semaphore: vk::TRUE,
        };
        head = ptr::from_mut(&mut timeline_feat).cast();

        let features = vk::PhysicalDeviceFeatures {
            shader_int64: vk::TRUE,
            shader_int16: vk::TRUE,
            ..Default::default()
        };

        let extension_names = self.enabled_extension_names();
        f(head as *const c_void, &extension_names, &features)
    }

    pub fn coop_matrix_shapes(&self) -> Option<Vec<CoopMatrixShape>> {
        self.cooperative_matrix.clone()
    }

    pub fn coop_matrix_nv2_capabilities(&self) -> Option<CoopMatrixNV2Capabilities> {
        self.cooperative_matrix_nv2.clone()
    }

    pub fn supports_fp16(&self) -> bool {
        self.shader_float_16_int8 && self.storage_16bit
    }

    pub fn supports_bf16(&self) -> bool {
        self.shader_bfloat16 && self.shader_float_16_int8
    }

    pub fn supports_atomic_float(&self, dtype: DataType) -> bool {
        match dtype {
            DataType::Float => self.shader_atomic_float,
            DataType::Float16 => self.shader_atomic_float2,
            _ => false,
        }
    }

    pub fn has_memory_budget(&self) -> bool {
        self.memory_budget
    }

    /// Query cooperative matrix shapes matching the given data types
    /// Returns None if cooperative matrix extension is not available
    /// Returns Some(Vec) with matching shapes (may be empty if no match)
    pub fn get_coop_matrix_sizes(
        &self,
        a_type: DataType,
        b_type: DataType,
        c_type: DataType,
        result_type: DataType,
    ) -> Option<Vec<CoopMatrixShape>> {
        self.cooperative_matrix.as_ref().map(|shapes| {
            shapes
                .iter()
                .filter(|shape| {
                    shape.a_type == a_type
                        && shape.b_type == b_type
                        && shape.c_type == c_type
                        && shape.result_type == result_type
                })
                .cloned()
                .collect()
        })
    }
}
