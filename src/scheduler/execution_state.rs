use std::mem::DropGuard;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use zero_pool::{Scope, global_pool};

use crate::instruction::Instruction;
use crate::scheduler::execution_plan::{ChunkId, ExecutionChunk, ExecutionPlan, Executor};
use crate::tensor::TensorStore;
use crate::utils::error::VKMLError;

struct ExecutionState<'scope, 'env> {
    plan: &'env ExecutionPlan,
    operations: &'env [Instruction],
    tensors: &'env TensorStore,
    remaining_deps: Box<[AtomicUsize]>,
    error: OnceLock<VKMLError>,
    scope: &'scope Scope<'scope, 'env>,
    tasks_ptr: AtomicPtr<ChunkTask<'scope, 'env>>,
}

impl<'scope, 'env> ExecutionState<'scope, 'env> {
    fn submit_chunk(&'scope self, chunk_id: ChunkId) {
        // SAFETY: `tasks_ptr` points to the `Box<[ChunkTask]>` of length
        // `self.plan.chunks.len()`, initialized before any task runs and kept
        // alive until `scope.wait()` completes in `run_dag`'s `DropGuard`.
        let task = unsafe {
            std::slice::from_raw_parts(self.tasks_ptr.load(Ordering::Relaxed).add(chunk_id), 1)
        };
        self.scope.run(chunk_execute_task, task);
    }
}

struct ChunkTask<'scope, 'env> {
    chunk_id: ChunkId,
    state: &'scope ExecutionState<'scope, 'env>,
}

fn execute_chunk(
    chunk: &ExecutionChunk,
    operations: &[Instruction],
    tensors: &TensorStore,
) -> Result<(), VKMLError> {
    match &chunk.execution {
        Executor::Gpu {
            gpu,
            command_buffer,
            needs_host_wait,
        } => gpu.submit(&[*command_buffer], *needs_host_wait),
        Executor::Cpu => {
            for layer in &chunk.operation_layers {
                for &op_id in layer {
                    operations[op_id].execute_cpu(tensors);
                }
            }
            Ok(())
        }
    }
}

fn chunk_execute_task(task: &ChunkTask<'_, '_>) {
    let state = task.state;
    let chunk = &state.plan.chunks[task.chunk_id];

    if let Err(err) = execute_chunk(chunk, state.operations, state.tensors) {
        let _ = state.error.set(err);
        return;
    }

    for &dependent in &chunk.dependents {
        // AcqRel ensures writes from all predecessor chunks happen-before
        // the dependent chunk reads their output tensors.
        if state.remaining_deps[dependent].fetch_sub(1, Ordering::AcqRel) == 1 {
            state.submit_chunk(dependent);
        }
    }
}

fn run_dag<'scope, 'env>(
    scope: &'scope Scope<'scope, 'env>,
    plan: &'env ExecutionPlan,
    operations: &'env [Instruction],
    tensors: &'env TensorStore,
) -> Result<(), VKMLError> {
    let state = ExecutionState {
        plan,
        operations,
        tensors,
        remaining_deps: plan
            .chunks
            .iter()
            .map(|chunk| AtomicUsize::new(chunk.predecessors.len()))
            .collect(),
        error: OnceLock::new(),
        scope,
        tasks_ptr: AtomicPtr::new(ptr::null_mut()),
    };

    // SAFETY: `_wait` is declared after `tasks` and `state`, so `scope.wait()`
    // finishes before either is dropped (including on unwind). Neither `state`
    // nor `tasks` is moved or mutably accessed while tasks can run.
    let state_ref: &'scope ExecutionState<'scope, 'env> = unsafe { &*ptr::from_ref(&state) };
    let tasks: Box<[ChunkTask<'scope, 'env>]> = (0..plan.chunks.len())
        .map(|chunk_id| ChunkTask {
            chunk_id,
            state: state_ref,
        })
        .collect();
    state_ref
        .tasks_ptr
        .store(tasks.as_ptr().cast_mut(), Ordering::Relaxed);

    if let Some((&first_root, rest_roots)) = plan.root_chunks.split_first() {
        let _wait = DropGuard::new(scope, Scope::wait);
        for &chunk_id in rest_roots {
            state_ref.submit_chunk(chunk_id);
        }
        chunk_execute_task(&tasks[first_root]);
    }

    // All workers joined when `_wait` dropped; drop `tasks` before taking `state.error`.
    drop(tasks);
    match state.error.into_inner() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

pub fn execute_plan(
    operations: &[Instruction],
    tensors: &TensorStore,
    plan: &ExecutionPlan,
) -> Result<(), VKMLError> {
    if plan.chunks.len() == 1 {
        return execute_chunk(&plan.chunks[0], operations, tensors);
    }

    global_pool().scope(|scope| run_dag(scope, plan, operations, tensors))
}
