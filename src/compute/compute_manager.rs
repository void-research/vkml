use crate::compute::print_tensorgraph_stats;
use crate::gpu::pool::GpuPool;
use crate::instruction::{Instruction, Op, TransferToDevice};
use crate::onnx_parser::parse_onnx_model;
use crate::scheduler::{ExecutionPlan, create_execution_plan, execute_plan};
use crate::tensor::{ComputeTarget, Tensor, TensorDesc, TensorId, TensorStore};
use crate::tensor_graph::{OperationId, TensorGraph};
use crate::utils::{MemoryTracker, Optimisations, error::VKMLError};
use onnx_extractor::{Model, TensorData};
use zero_pool::global_pool;

pub struct ComputeManager {
    pub tensors: TensorStore,
    pub tensor_graph: TensorGraph,

    gpus: GpuPool,
    cpu_memory: MemoryTracker,
    plan: ExecutionPlan,
    optimisations: Optimisations,
}

impl ComputeManager {
    pub fn new_from_onnx_path(onnx_path: &str) -> Result<Self, VKMLError> {
        Self::new_from_onnx_path_with(onnx_path, None, None, 1, Optimisations::default())
    }

    /// Create ComputeManager from ONNX file with custom settings
    pub fn new_from_onnx_path_with(
        onnx_path: &str,
        explicit_gpus: Option<Vec<usize>>,
        cpu_memory_limit_bytes: Option<u64>,
        batch_size: usize,
        optimisations: Optimisations,
    ) -> Result<Self, VKMLError> {
        assert!(batch_size > 0, "batch_size must be greater than 0");

        let onnx_model = Model::load_from_file(onnx_path).map_err(|e| {
            VKMLError::OnnxImporter(format!(
                "Failed to load ONNX model from '{}': {}",
                onnx_path, e
            ))
        })?;

        let (tensor_graph, initialisers) = parse_onnx_model(onnx_model, batch_size as i64)?;
        let gpus = GpuPool::new(explicit_gpus)?;
        let cpu_memory = init_cpu_memory_tracker(cpu_memory_limit_bytes);

        Self::new_from_tensor_graph(tensor_graph, initialisers, gpus, cpu_memory, optimisations)
    }

    fn new_from_tensor_graph(
        mut tensor_graph: TensorGraph,
        initialisers: Vec<Option<TensorData>>,
        gpus: GpuPool,
        cpu_memory: MemoryTracker,
        optimisations: Optimisations,
    ) -> Result<Self, VKMLError> {
        let total_memory = tensor_graph.memory_requirements as u64;
        let total_available: u64 = gpus
            .gpus()
            .iter()
            .map(|gpu| gpu.memory_available())
            .sum::<u64>()
            + cpu_memory.get_available();

        if total_memory > total_available {
            return Err(VKMLError::ComputeManager(format!(
                "Model requires {} bytes but only {} available",
                total_memory, total_available
            )));
        }

        let (tensor_locations, op_devices) =
            place_tensor_graph(&mut tensor_graph, &gpus, &cpu_memory)?;
        let tensors = allocate_tensors(
            &tensor_graph.tensor_descs,
            tensor_locations,
            initialisers,
            &cpu_memory,
        )?;
        let plan = create_execution_plan(&tensor_graph, &op_devices, &tensors, &optimisations)?;

        Ok(Self {
            tensors,
            tensor_graph,
            gpus,
            cpu_memory,
            plan,
            optimisations,
        })
    }

    pub fn forward(&mut self, batches: Vec<Tensor>) -> Result<Box<[TensorId]>, VKMLError> {
        let input_tensor_ids = self.tensor_graph.get_input_tensor_ids();

        if batches.len() != input_tensor_ids.len() {
            return Err(VKMLError::ComputeManager(format!(
                "Expected {} input batches, got {}",
                input_tensor_ids.len(),
                batches.len()
            )));
        }

        // Validate all sizes upfront
        for (batch_idx, batch) in batches.iter().enumerate() {
            let expected_bytes = self
                .tensor_read(input_tensor_ids[batch_idx])
                .desc()
                .size_in_bytes();
            if batch.len_bytes() != expected_bytes {
                return Err(VKMLError::ComputeManager(format!(
                    "Input batch {} size mismatch: got {} bytes, expected {} bytes",
                    batch_idx,
                    batch.len_bytes(),
                    expected_bytes
                )));
            }
        }

        if batches.len() == 1 {
            // single tensor to load, can do on main thread
            let dest = self.tensors.write(input_tensor_ids[0]);

            let bytes = batches[0].read();
            dest.write(bytes.as_ref());
        } else {
            // multiple tensors to load to device x, do on thread pool
            let mut load_params: Vec<BatchLoadParams<'_>> = input_tensor_ids
                .iter()
                .zip(batches)
                .map(|(&tensor_id, batch)| BatchLoadParams {
                    dest: self.tensors.write(tensor_id),
                    batch,
                })
                .collect();

            global_pool().run_mut(batch_load_task, &mut load_params);
        }

        self.execute()?;

        Ok(self.tensor_graph.get_output_tensor_ids().into())
    }

    pub fn execute(&mut self) -> Result<(), VKMLError> {
        execute_plan(&self.tensor_graph.operations, &self.tensors, &self.plan)
    }

    pub(crate) fn execution_plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub fn format_memory_mb(&self, bytes: u64) -> String {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    }

    pub fn get_memory_usage_summary(&self) -> Vec<(String, String, String)> {
        let mut result = Vec::new();

        result.push((
            "CPU".to_string(),
            self.format_memory_mb(self.cpu_memory.get_current()),
            self.format_memory_mb(self.cpu_memory.get_available()),
        ));

        for (i, gpu) in self.gpus.gpus().iter().enumerate() {
            result.push((
                format!("GPU {}", i),
                self.format_memory_mb(gpu.memory_total() - gpu.memory_available()),
                self.format_memory_mb(gpu.memory_available()),
            ));
        }

        result
    }

    pub fn print_tensor_flow(&self) {
        print_tensorgraph_stats::print_tensor_flow(self);
    }

    pub fn print_gpu_pool(&self) {
        println!("{:?}", self.gpus)
    }

    pub fn chosen_optimisations(&self) -> &Optimisations {
        &self.optimisations
    }

    pub fn tensor_read(&self, tensor_id: usize) -> &Tensor {
        self.tensors.read(tensor_id)
    }

    /// helper that mirrors the old forward() behavior, materialise a list of tensor IDs as CPU-backed tensors
    pub fn tensor_read_vec(&self, tensor_ids: &[TensorId]) -> Vec<Tensor> {
        let mut copy_params: Vec<BatchCopyParams<'_>> = tensor_ids
            .iter()
            .map(|&tensor_id| BatchCopyParams {
                src: self.tensor_read(tensor_id),
                output: None,
            })
            .collect();

        global_pool().run_mut(batch_copy_task, &mut copy_params);

        copy_params.into_iter().map(|p| p.output.unwrap()).collect()
    }
}

fn init_cpu_memory_tracker(limit_bytes: Option<u64>) -> MemoryTracker {
    let limit = limit_bytes.unwrap_or_else(|| {
        sys_info::mem_info()
            .map(|info| info.avail * 1024)
            .unwrap_or(0)
    });
    MemoryTracker::new(limit)
}

// TODO: Needs cleanup — this is essentially a graph partitioning problem.
//
// The current greedy approach is quick to compute and good enough in most cases,
// though suboptimal for some graphs (e.g. two isolated subgraphs could be placed
// whole on separate GPUs, whereas this splits them once the first GPU fills up).
//
// There are two separate planning stages for the flattened tensor graph:
//   1. This tensor/op device placement strategy.
//   2. The execution plan, which schedules parallel compute.
// They may become more intertwined later, but currently optimisations can be
// designed independently in each stage.
//
// Invariants / algorithm:
// 1. Place tensors in topological execution order.
// 2. All tensors required for an instruction live on the same device.
// 3. Assign operations to the first supporting device with enough tracked memory.
// 4. When an op lands on a different device than one of its inputs, allocate a
//    device-local copy and insert an explicit TransferToDevice op before it.
// 5. Remap subsequent operations (and graph outputs) to the transferred tensor IDs.
//
// Input tensors are not treated specially — an input can be consumed mid-graph,
// where its best placement may not be the first device.
//
// Future ideas:
// - Graphs with parallel multi-layer branches may benefit from placing branches on separate GPUs.
// - Very large layers may benefit from splitting backpropagation across devices.
fn place_tensor_graph(
    tensor_graph: &mut TensorGraph,
    gpus: &GpuPool,
    cpu_memory: &MemoryTracker,
) -> Result<(Vec<Option<ComputeTarget>>, Vec<ComputeTarget>), VKMLError> {
    let dep_graph = tensor_graph.dependency_graph();
    let flattened_ops = &dep_graph.topological_order;

    let mut tensor_locations: Vec<Option<ComputeTarget>> =
        vec![None; tensor_graph.tensor_descs.len()];
    let mut tensor_remappings: Vec<Vec<(ComputeTarget, usize)>> =
        vec![Vec::new(); tensor_graph.tensor_descs.len()];
    let mut operation_remappings: Vec<Option<(Vec<TensorId>, Vec<TensorId>)>> =
        vec![None; tensor_graph.operations.len()];
    let mut original_op_devices: Vec<ComputeTarget> =
        vec![ComputeTarget::Cpu; tensor_graph.operations.len()];

    let mut new_tensors: Vec<(TensorDesc, ComputeTarget)> = Vec::new();
    let mut transfer_operations: Vec<(OperationId, Instruction)> = Vec::new();

    let mut available_memory: Vec<(ComputeTarget, u64)> = gpus
        .gpus()
        .iter()
        .map(|g| (ComputeTarget::Gpu(g.clone()), g.memory_available()))
        .collect();
    available_memory.push((ComputeTarget::Cpu, cpu_memory.get_available()));

    let tensor_size = |tid: usize| tensor_graph.tensor_descs[tid].size_in_bytes() as u64;

    for &op_id in flattened_ops {
        let instruction = &tensor_graph.operations[op_id];
        let input_tensors = &instruction.inputs;
        let output_tensors = &instruction.outputs;

        let mut dev_idx_opt = None;
        for (idx, (cand_device, available)) in available_memory.iter().enumerate() {
            if !instruction.supports(cand_device, &tensor_graph.tensor_descs)? {
                continue;
            }

            let mut needed = 0u64;
            for &tid in input_tensors.iter().chain(output_tensors.iter()) {
                match &tensor_locations[tid] {
                    None => needed = needed.saturating_add(tensor_size(tid)),
                    Some(loc)
                        if loc != cand_device
                            && !tensor_remappings[tid].iter().any(|(d, _)| d == cand_device) =>
                    {
                        needed = needed.saturating_add(tensor_size(tid));
                    }
                    _ => {}
                }
            }
            if needed <= *available {
                dev_idx_opt = Some(idx);
                break;
            }
        }

        let dev_idx = dev_idx_opt.ok_or_else(|| {
            VKMLError::ComputeManager(format!(
                "Operation {:?} ({:?}) cannot fit on any device or is unsupported",
                op_id, instruction
            ))
        })?;

        let current_device = available_memory[dev_idx].0.clone();
        original_op_devices[op_id] = current_device.clone();

        let mut remapping_needed = false;
        let mut process_tensors = |tensors: &[TensorId], is_input: bool| -> Vec<TensorId> {
            let mut result = Vec::with_capacity(tensors.len());
            for &tid in tensors {
                match &tensor_locations[tid] {
                    None => {
                        tensor_locations[tid] = Some(current_device.clone());
                        available_memory[dev_idx].1 =
                            available_memory[dev_idx].1.saturating_sub(tensor_size(tid));
                        result.push(tid);
                    }
                    Some(loc) if loc != &current_device => {
                        if let Some(&(_, mapped_id)) = tensor_remappings[tid]
                            .iter()
                            .find(|(dev, _)| dev == &current_device)
                        {
                            result.push(mapped_id);
                            remapping_needed = true;
                        } else {
                            let new_tensor_id = tensor_graph.tensor_descs.len() + new_tensors.len();
                            let original_desc = &tensor_graph.tensor_descs[tid];
                            let sz = original_desc.size_in_bytes() as u64;

                            available_memory[dev_idx].1 =
                                available_memory[dev_idx].1.saturating_sub(sz);
                            new_tensors.push((original_desc.clone(), current_device.clone()));

                            if is_input {
                                let src_device = tensor_locations[tid].clone().unwrap();
                                let transfer_instr = Instruction {
                                    inputs: vec![tid],
                                    outputs: vec![new_tensor_id],
                                    op: Op::TransferToDevice(TransferToDevice {
                                        source_device: src_device,
                                        target_device: current_device.clone(),
                                    }),
                                };
                                transfer_operations.push((op_id, transfer_instr));
                            }

                            tensor_remappings[tid].push((current_device.clone(), new_tensor_id));
                            result.push(new_tensor_id);
                            remapping_needed = true;
                        }
                    }
                    _ => result.push(tid),
                }
            }
            result
        };

        let new_inputs = process_tensors(input_tensors, true);
        let new_outputs = process_tensors(output_tensors, false);

        if remapping_needed {
            operation_remappings[op_id] = Some((new_inputs, new_outputs));
        }
    }

    for (tensor_desc, device_location) in new_tensors {
        tensor_graph.tensor_descs.push(tensor_desc);
        tensor_locations.push(Some(device_location));
    }

    for out_id in tensor_graph.output_tensor_ids.iter_mut() {
        if *out_id < tensor_remappings.len()
            && let Some((_, new_id)) = tensor_remappings[*out_id].last()
        {
            *out_id = *new_id;
        }
    }

    let original_ops = std::mem::take(&mut tensor_graph.operations);
    let mut transfers_for_op: Vec<Vec<Instruction>> =
        (0..original_ops.len()).map(|_| Vec::new()).collect();

    transfer_operations.sort_by_key(|(op_idx, _)| *op_idx);
    for (op_idx, transfer_instr) in transfer_operations.drain(..) {
        transfers_for_op[op_idx].push(transfer_instr);
    }

    let mut new_ops = Vec::with_capacity(
        original_ops.len() + transfers_for_op.iter().map(|v| v.len()).sum::<usize>(),
    );
    let mut new_op_devices = Vec::with_capacity(new_ops.capacity());

    for (i, mut orig_op) in original_ops.into_iter().enumerate() {
        for transfer_instr in transfers_for_op[i].drain(..) {
            new_op_devices.push(ComputeTarget::Cpu);
            new_ops.push(transfer_instr);
        }

        if let Some((new_inputs, new_outputs)) = operation_remappings[i].take() {
            orig_op.inputs = new_inputs;
            orig_op.outputs = new_outputs;
        }

        new_op_devices.push(original_op_devices[i].clone());
        new_ops.push(orig_op);
    }

    tensor_graph.operations = new_ops;
    Ok((tensor_locations, new_op_devices))
}

fn allocate_tensors(
    descs: &[TensorDesc],
    tensor_locations: Vec<Option<ComputeTarget>>,
    initialisers: Vec<Option<TensorData>>,
    cpu_memory: &MemoryTracker,
) -> Result<TensorStore, VKMLError> {
    let mut initialisers = initialisers.into_iter();

    let mut tasks: Vec<SingleAllocParams<'_>> = descs
        .iter()
        .zip(tensor_locations)
        .map(|(desc, loc)| SingleAllocParams {
            desc,
            target: loc.unwrap_or(ComputeTarget::Cpu),
            initialiser: initialisers.next().flatten(),
            cpu_memory,
            output: None,
        })
        .collect();

    global_pool().run_mut(single_allocate_task, &mut tasks);

    let tensors = tasks
        .into_iter()
        .map(|t| t.output.unwrap())
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TensorStore::from_vec(tensors))
}

fn allocate_tensor(
    cpu_memory: &MemoryTracker,
    desc: &TensorDesc,
    target_device: &ComputeTarget,
    initialiser: Option<TensorData>,
) -> Result<Tensor, VKMLError> {
    let expected_size = desc.size_in_bytes();

    match target_device {
        ComputeTarget::Cpu => {
            cpu_memory.allocate(expected_size as u64);

            let buffer = match initialiser {
                None => vec![0u8; expected_size].into(),
                Some(data) => tensor_data_into_cpu_buffer(data),
            };

            if buffer.len() != expected_size {
                return Err(VKMLError::ComputeManager(format!(
                    "Initialiser size mismatch: expected {} got {}",
                    expected_size,
                    buffer.len()
                )));
            }

            Ok(Tensor::new_cpu(desc.clone(), buffer))
        }
        ComputeTarget::Gpu(gpu) => match initialiser {
            None => {
                let gpu_mem = gpu.allocate_uninitialised(expected_size)?;
                Ok(Tensor::new_gpu(desc.clone(), gpu_mem))
            }
            Some(data) => {
                let slice = tensor_data_as_slice(&data)?;

                if slice.len() != expected_size {
                    return Err(VKMLError::ComputeManager(format!(
                        "Initialiser size mismatch: expected {} got {}",
                        expected_size,
                        slice.len()
                    )));
                }

                let gpu_mem = gpu.allocate(slice)?;
                Ok(Tensor::new_gpu(desc.clone(), gpu_mem))
            }
        },
    }
}

fn tensor_data_as_slice(data: &TensorData) -> Result<&[u8], VKMLError> {
    match data {
        TensorData::Raw(bytes) => Ok(bytes.as_ref()),
        TensorData::F32(v) => Ok(bytemuck::cast_slice(v)),
        TensorData::F64(v) => Ok(bytemuck::cast_slice(v)),
        TensorData::I32(v) => Ok(bytemuck::cast_slice(v)),
        TensorData::I64(v) => Ok(bytemuck::cast_slice(v)),
        TensorData::U64(v) => Ok(bytemuck::cast_slice(v)),
        TensorData::Strings(_) => Err(VKMLError::ComputeManager(
            "String tensor initialisers are not supported on GPU".into(),
        )),
    }
}

fn tensor_data_into_cpu_buffer(data: TensorData) -> Box<[u8]> {
    match data {
        TensorData::Raw(bytes) => bytes.as_ref().into(),
        TensorData::Strings(parts) => parts.iter().flatten().copied().collect(),
        TensorData::F32(v) => bytemuck::cast_slice(&v).into(),
        TensorData::F64(v) => bytemuck::cast_slice(&v).into(),
        TensorData::I32(v) => bytemuck::cast_slice(&v).into(),
        TensorData::I64(v) => bytemuck::cast_slice(&v).into(),
        TensorData::U64(v) => bytemuck::cast_slice(&v).into(),
    }
}

struct SingleAllocParams<'a> {
    desc: &'a TensorDesc,
    target: ComputeTarget,
    initialiser: Option<TensorData>,
    cpu_memory: &'a MemoryTracker,
    output: Option<Result<Tensor, VKMLError>>,
}

fn single_allocate_task(params: &mut SingleAllocParams<'_>) {
    params.output = Some(allocate_tensor(
        params.cpu_memory,
        params.desc,
        &params.target,
        params.initialiser.take(),
    ));
}

struct BatchLoadParams<'a> {
    dest: &'a mut Tensor,
    batch: Tensor,
}

fn batch_load_task(params: &mut BatchLoadParams<'_>) {
    let bytes = params.batch.read();
    params.dest.write(bytes.as_ref());
}

struct BatchCopyParams<'a> {
    src: &'a Tensor,
    output: Option<Tensor>,
}

fn batch_copy_task(params: &mut BatchCopyParams<'_>) {
    params.output = Some(Tensor::new_cpu(
        params.src.desc().clone(),
        params.src.read().into(),
    ));
}
