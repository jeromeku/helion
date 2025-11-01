# Kernel Generation Pipeline

This document provides a detailed walkthrough of how Helion transforms user code into optimized GPU kernels.

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Stage 1: Entry Point & Binding](#stage-1-entry-point--binding)
3. [Stage 2: Host IR Generation](#stage-2-host-ir-generation)
4. [Stage 3: Type Propagation](#stage-3-type-propagation)
5. [Stage 4: Device IR Generation](#stage-4-device-ir-generation)
6. [Stage 5: Inductor Lowering](#stage-5-inductor-lowering)
7. [Stage 6: AST Generation](#stage-6-ast-generation)
8. [Stage 7: Triton Compilation](#stage-7-triton-compilation)
9. [Stage 8: Autotuning](#stage-8-autotuning)
10. [Heuristics & Strategies](#heuristics--strategies)

---

## Pipeline Overview

```
┌──────────────────────────────────────────────────────────────────┐
│ USER CODE: @helion.kernel + hl.tile() DSL                       │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 1: Entry Point & Binding                                  │
│   File: runtime/kernel.py                                       │
│   - Kernel.__call__() → BoundKernel                             │
│   - Argument specialization & caching                           │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 2: Host IR Generation                                     │
│   File: _compiler/host_function.py                              │
│   - Parse Python AST                                            │
│   - Extract function body, args                                 │
│   - Build symbol/tensor origin tracking                         │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 3: Type Propagation                                       │
│   File: _compiler/type_propagation.py                           │
│   - Infer types for all variables                               │
│   - Propagate symbolic shapes                                   │
│   - Track tile dimensions                                       │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 4: Device IR Generation (FX Graph)                        │
│   File: _compiler/device_ir.py                                  │
│   - Extract device code regions                                 │
│   - Build FX graph using torch.fx.proxy_tensor.make_fx()        │
│   - Apply decompositions                                        │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 5: Inductor Lowering                                      │
│   File: _compiler/inductor_lowering.py                          │
│   - Call torch._inductor.GraphLowering.call_function()          │
│   - Receive Pointwise/Reduction IR nodes                        │
│   - Attach lowering handlers to FX nodes                        │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 6: AST Generation (Triton Python)                         │
│   File: _compiler/generate_ast.py                               │
│   - Walk FX graph, evaluate lowerings                           │
│   - Apply tile strategies                                       │
│   - Generate loops, masking, launch params                      │
│   - Produce Python AST for Triton kernel                        │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 7: Triton Compilation                                     │
│   External: Triton compiler                                     │
│   - Triton Python → MLIR → LLVM → PTX → GPU kernel             │
└───────────┬──────────────────────────────────────────────────────┘
            │
            ▼
┌──────────────────────────────────────────────────────────────────┐
│ STAGE 8: Autotuning (Optional)                                  │
│   File: autotuner/base_search.py                                │
│   - Search configuration space                                  │
│   - Benchmark kernel variants                                   │
│   - Select best config                                          │
└──────────────────────────────────────────────────────────────────┘
```

---

## Stage 1: Entry Point & Binding

**File**: [runtime/kernel.py](../../helion/runtime/kernel.py)

### Entry Point

When a user calls a Helion kernel:

```python
@helion.kernel()
def add(x, y):
    ...

result = add(x_tensor, y_tensor)  # <- Entry point
```

**Flow**:

1. `Kernel.__call__()` is invoked ([kernel.py:~250](../../helion/runtime/kernel.py))
2. Arguments are bound via `Kernel.bind(args)` ([kernel.py:146-180](../../helion/runtime/kernel.py#L146-L180))
3. Creates or retrieves cached `BoundKernel` instance
4. Calls `BoundKernel.__call__()` to execute

### Specialization & Caching

**Purpose**: Compile once per unique argument signature.

**Specialization Key** ([kernel.py:182-200](../../helion/runtime/kernel.py#L182-L200)):
```python
def specialization_key(self, args):
    result = []
    for value, annotation in zip(args, self._annotations):
        if isinstance(value, ConstExpr):
            result.append(value.value)  # Compile-time constants
        elif annotation is ConstExpr:
            result.append(value)
        # ... extract dtype, shape, strides for tensors ...
    return tuple(result)
```

**What triggers recompilation?**
- Different tensor dtypes
- Different tensor shapes (when not symbolic)
- Different constexpr values

**Caching**:
- In-memory: `Kernel._bound_kernels` dict ([kernel.py:98](../../helion/runtime/kernel.py#L98))
- Disk cache: Via `torch._inductor.PyCodeCache` ([kernel.py:27](../../helion/runtime/kernel.py#L27))

---

## Stage 2: Host IR Generation

**File**: [_compiler/host_function.py](../../helion/_compiler/host_function.py)

### Parsing Python Source

**Flow** ([host_function.py:73-118](../../helion/_compiler/host_function.py#L73-L118)):

```python
class HostFunction:
    def __init__(self, fn, fake_args, constexpr_args):
        # 1. Get source code
        source = inspect.getsource(fn)

        # 2. Parse into AST
        root = ast.parse(textwrap.dedent(source))

        # 3. Convert to ExtendedAST (adds metadata)
        root = ast_extension.convert(root)

        # 4. Bind fake arguments
        self.params = inspect.signature(fn).bind(*fake_args)

        # 5. Unroll static loops
        unroll_static_loops(self)

        # 6. Propagate types
        propagate_types(self)

        # 7. Lower to device IR
        self.device_ir = lower_to_device_ir(self)
```

### Symbol Tracking

**Purpose**: Map symbolic values back to their Python source.

**Structures**:
- `expr_to_origin`: sympy.Expr → Origin (e.g., "x.shape[0]")
- `tensor_to_origin`: torch.Tensor → Origin (e.g., "y")
- `global_imports`: Track imported modules

**Example**:
```python
# User code:
def kernel(x, y):
    N = x.shape[0]  # <- tracked as NameOrigin("N")
    for tile in hl.tile([N]):  # <- N maps back to "x.shape[0]"
        ...
```

**File References**:
- [host_function.py:86-87](../../helion/_compiler/host_function.py#L86-L87): Origin tracking dicts
- [host_function.py:172-178](../../helion/_compiler/host_function.py#L172-L178): `register_fake()` method

---

## Stage 3: Type Propagation

**File**: [_compiler/type_propagation.py](../../helion/_compiler/type_propagation.py) (~2375 LOC)

### Purpose

Infer types for **every expression** in the user's code:
- Tensor types (shape, dtype, device)
- Tile types (tile dimensions)
- Numeric types (SymInt, int, float)
- Control flow types (iterators, grids)

### Algorithm

**Visitor Pattern**: Walk AST, infer types bottom-up.

**Type Classes**:
- `TensorType`: Regular tensors
- `TileIndexType`: Tile indices (from `hl.tile()`)
- `NumericType`: Scalars
- `SequenceType`: Lists, tuples
- `GridIndexType`: Grid indices (from `hl.grid()`)
- `CallableType`: Functions

### Symbolic Shape Tracking

**Key Feature**: Track which symbolic dimensions are tiles.

**Example**:
```python
x = torch.randn([M, N])
for tile in hl.tile([M, 128]):  # <- Creates tile dimension
    a = x[tile]  # a.shape = [M_tile, 128_tile]
    # M_tile and 128_tile are marked as tile dimensions
```

**Block ID Assignment**:
- Each tile dimension gets a unique `block_id`
- Stored in `CompileEnvironment.block_sizes`
- Used later for PID mapping and indexing

**File Reference**: [type_propagation.py](../../helion/_compiler/type_propagation.py)

---

## Stage 4: Device IR Generation

**File**: [_compiler/device_ir.py](../../helion/_compiler/device_ir.py)

### Extract Device Code

**Purpose**: Separate CPU control flow from GPU computation.

**Device Regions**:
- Inside `hl.grid()` loops → GPU kernel
- Outside → Host code

**Example**:
```python
def kernel(x, y, out):
    # Host code:
    out = torch.empty(x.shape)

    # Device code (inside hl.grid):
    for tile in hl.grid(out.size()):
        out[tile] = x[tile] + y[tile]
```

### FX Graph Construction

**Flow** ([device_ir.py:87-152](../../helion/_compiler/device_ir.py#L87-L152)):

```python
def _make_fx(fn, *args):
    # 1. Patch proxy tensor tracking
    with patch.object(proxy_tensor, "get_proxy_slot", _get_proxy_slot):
        # 2. Trace function with fake tensors
        graph = proxy_tensor.make_fx(
            fn,
            decomposition_table=select_decomp_table()
        )(*args).graph
    return graph
```

**Custom Handling**:
- Tile objects: Handled via custom `_get_proxy_slot` ([device_ir.py:94-130](../../helion/_compiler/device_ir.py#L94-L130))
- Host tensors: Injected via `_tracing_ops._host_tensor`
- SymInts: Tracked via `_tracing_ops._get_symnode`

**Decomposition**:
- Reuses `torch._inductor.decomposition.select_decomp_table()`
- Custom overrides: e.g., disable `aten.stack` decomposition ([device_ir.py:78-84](../../helion/_compiler/device_ir.py#L78-L84))

**Output**:
- `DeviceIR` object containing list of `GraphInfo`
- Each `GraphInfo` wraps a `torch.fx.Graph`

---

## Stage 5: Inductor Lowering

**File**: [_compiler/inductor_lowering.py](../../helion/_compiler/inductor_lowering.py)

### Prepare Lowerings

**Entry Point**: `prepare_graph_lowerings(graph)` ([inductor_lowering.py:89-106](../../helion/_compiler/inductor_lowering.py#L89-L106))

**For each FX node**:
1. Call `prepare_node_lowering(graph_lowering, node)` ([inductor_lowering.py:108-278](../../helion/_compiler/inductor_lowering.py#L108-L278))
2. Wrap arguments in Inductor types (`TensorBox`, `InputBuffer`)
3. Call `graph_lowering.call_function(node.target, *args)`
4. Inductor returns `ComputedBuffer` with `Pointwise` or `Reduction` IR
5. Attach `PointwiseLowering` or `ReductionLowering` to `node.meta["lowering"]`

### Inductor IR Types

**Pointwise** ([inductor_lowering.py:463-555](../../helion/_compiler/inductor_lowering.py#L463-L555)):
- Elementwise operations: add, mul, sin, etc.
- Contains `inner_fn(indices) → expression`

**Reduction** ([inductor_lowering.py:558-733](../../helion/_compiler/inductor_lowering.py#L558-L733)):
- Reduction operations: sum, max, min, etc.
- Contains `inner_fn(indices, reduction_indices) → expression`
- Reduction type: "sum", "max", etc.

### Codegen Handlers

**Registered Lowerings** ([inductor_lowering.py:846-1130](../../helion/_compiler/inductor_lowering.py#L846-L1130)):
- `aten.full` → `codegen_full()` - Generate `tl.full()`
- `aten.mm` → `codegen_mm()` - Matrix multiply
- `aten.unsqueeze` → `codegen_unsqueeze()` - Dimension expansion
- `aten.view`, `aten.reshape` → `codegen_view()` - Reshape
- `aten.permute` → `codegen_permute()` - Transpose
- And many more...

---

## Stage 6: AST Generation

**File**: [_compiler/generate_ast.py](../../helion/_compiler/generate_ast.py)

### Generate Triton Kernel

**Class**: `GenerateAST` - Visitor that walks the host AST and generates device AST.

**Main Entry**: `visit_For()` for `hl.grid()` loops ([generate_ast.py:223-300](../../helion/_compiler/generate_ast.py#L223-L300))

**Steps**:
1. **Initialize device function** ([generate_ast.py:43-59](../../helion/_compiler/generate_ast.py#L43-L59))
   - Create `DeviceFunction` with config
   - Set up statement stack

2. **Process grid loop** ([generate_ast.py:225-288](../../helion/_compiler/generate_ast.py#L225-L288))
   - Enter device mode: `set_on_device()`
   - Call grid's `_codegen()` method
   - Walk FX graph via `codegen_call_with_graph()`

3. **Evaluate FX nodes** (via `GraphInterpreter.run_node()`)
   - For each node, call `lowering.codegen(ctx, node)`
   - Build Triton Python AST expressions

4. **Generate kernel structure**:
   ```python
   @triton.jit
   def _helion_kernel_name(
       # Input pointers
       x_ptr, y_ptr, out_ptr,
       # Symbolic sizes
       N, M,
       # Config parameters
       BLOCK_SIZE: tl.constexpr,
   ):
       # PID initialization
       pid = tl.program_id(0)

       # Offset/index calculations
       offset_0 = pid * BLOCK_SIZE
       indices_0 = offset_0 + tl.arange(0, BLOCK_SIZE)

       # Masking
       mask_0 = indices_0 < N

       # Loads
       x = tl.load(x_ptr + indices_0, mask=mask_0)
       y = tl.load(y_ptr + indices_0, mask=mask_0)

       # Computation (from Inductor lowering)
       result = x + y

       # Store
       tl.store(out_ptr + indices_0, result, mask=mask_0)
   ```

### Tile Strategies

**File**: [_compiler/tile_strategy.py](../../helion/_compiler/tile_strategy.py)

**Purpose**: Determine how to map tiles to GPU threads.

**Strategy Classes**:
- `TileStrategy`: Base class
- Subclasses implement:
  - `codegen_device_loop()` - Generate loop structure
  - `get_reduction_strategy()` - Handle reductions
  - PID mapping logic

**Index Variables** ([tile_strategy.py:103-110](../../helion/_compiler/tile_strategy.py#L103-L110)):
- `offset_vars`: Block starting offset (e.g., `pid * BLOCK_SIZE`)
- `index_vars`: Thread indices (e.g., `offset + tl.arange(0, BLOCK_SIZE)`)
- `mask_var`: Bounds checking mask (e.g., `indices < N`)

**Configuration Parameters** ([tile_strategy.py:131-196](../../helion/_compiler/tile_strategy.py#L131-L196)):
- `loop_unroll_factor`: Unroll loops by this factor
- `warp_specialize`: Enable warp-level optimizations
- `num_stages`: Software pipelining stages
- `data_partition_factor`: Data partitioning

---

## Stage 7: Triton Compilation

**External Process**: Triton compiler

**Input**: Python string with Triton kernel

**Output**: Compiled CUDA kernel (PTX → SASS)

**Flow**:
1. Triton Python AST → `triton.JITFunction`
2. Triton frontend: Python → Triton IR (MLIR)
3. Triton backend: Triton IR → LLVM IR → PTX → CUDA binary

**Helion's Role**:
- Generate syntactically correct Triton Python
- Pass config parameters as `tl.constexpr`
- Calculate grid dimensions

**File**: Generated code is compiled via Triton's `@triton.jit` decorator

---

## Stage 8: Autotuning

**File**: [autotuner/base_search.py](../../helion/autotuner/base_search.py)

### Configuration Space

**ConfigSpec** ([autotuner/config_spec.py](../../helion/autotuner/config_spec.py)):
- Defines tunable parameters:
  - `block_sizes`: Tile sizes per dimension
  - `num_stages`: Pipeline stages
  - `num_warps`: Warps per block
  - `indexing`: pointer / block_ptr / tensor_descriptor
  - `range_unroll_factors`, `range_num_stages`, etc.

**Example Config**:
```python
Config(
    block_sizes=[128, 64],  # BLOCK_SIZE_0=128, BLOCK_SIZE_1=64
    num_stages=3,
    num_warps=4,
    indexing="block_ptr",
)
```

### Search Algorithms

**BaseSearch** ([base_search.py:79-200](../../helion/autotuner/base_search.py#L79-L200)):
- Base class for all search algorithms
- Handles:
  - Baseline computation ([base_search.py:152-196](../../helion/autotuner/base_search.py#L152-L196))
  - Accuracy validation
  - Performance tracking

**Algorithms**:
1. **Differential Evolution** ([autotuner/differential_evolution.py](../../helion/autotuner/differential_evolution.py))
2. **Grid Search** (implicit in config generation)

### Benchmarking Flow

**Steps**:
1. **Generate configs** (via `ConfigGeneration`)
2. **Compile each config** → `CompiledConfig` callable
3. **Run baseline** with default config
4. **Benchmark each config**:
   - Warm-up runs
   - Median of multiple runs via `triton.testing.do_bench()`
5. **Validate correctness**: Compare output to baseline
6. **Track best config**: Update if faster
7. **Return optimal config**

**Parallel Compilation** ([base_search.py](../../helion/autotuner/base_search.py)):
- Compile configs in parallel using multiprocessing
- Reduces autotuning time significantly

**Caching**:
- Results cached to disk per kernel signature
- Cache key includes: kernel code hash, input shapes, dtypes

---

## Heuristics & Strategies

### 1. Block Size Selection

**Heuristics**:
- **Default**: 128 (power of 2)
- **Constraints**:
  - Must be power of 2 (for efficient memory access)
  - Maximum: 1024 (hardware limit)
  - Minimum: 32 (warp size)

**Config Spec** ([autotuner/config_spec.py](../../helion/autotuner/config_spec.py)):
- Can specify min/max per dimension
- Autotuner explores range

### 2. PID Mapping Strategies

**File**: [_compiler/program_id.py](../../helion/_compiler/program_id.py)

**Strategies**:
1. **FlatProgramIDs**: 1D mapping (default)
   - `pid = tl.program_id(0)`
   - Single dimension, simple

2. **XYZProgramIDs**: 3D mapping
   - `pid_x = tl.program_id(0)`
   - `pid_y = tl.program_id(1)`
   - `pid_z = tl.program_id(2)`
   - For multi-dimensional grids

3. **L2GroupingProgramIDs**: L2 cache optimization
   - Group blocks to maximize L2 cache hits
   - For matmul-like patterns

4. **PersistentBlockedProgramIDs**: Persistent kernels
   - Blocks loop over multiple tiles
   - Reduces kernel launch overhead

5. **ForEachProgramID**: Multiple grids in one kernel
   - Dispatch based on PID range
   - Fuses multiple kernels

**Selection**: Determined by tile pattern and config

### 3. Indexing Strategies

**File**: [_compiler/indexing_strategy.py](../../helion/_compiler/indexing_strategy.py) (~1047 LOC)

**Strategies**:
1. **Pointer Arithmetic** (`indexing="pointer"`)
   - `ptr = base_ptr + offset`
   - Most flexible, works everywhere

2. **Block Pointer** (`indexing="block_ptr"`)
   - `block_ptr = tl.make_block_ptr(...)`
   - Stricter requirements, better performance
   - Automatic bounds checking

3. **Tensor Descriptor** (`indexing="tensor_descriptor"`)
   - Hopper GPU feature (sm_90+)
   - Hardware-accelerated memory access
   - Best performance for matmul

**Selection Heuristics**:
- Try block_ptr if shapes/strides are static
- Fall back to pointer if not supported
- Use tensor_descriptor for FP8 matmul on Hopper

### 4. Reduction Strategies

**File**: [_compiler/reduction_strategy.py](../../helion/_compiler/reduction_strategy.py)

**Strategies**:
1. **BlockReductionStrategy**: Reduce within a block
   - Uses `tl.reduce()` intrinsic
   - Fast for small reductions

2. **TiledReductionStrategy**: Reduce across blocks
   - Atomic updates to shared result
   - For large reductions

3. **LoopedReductionStrategy**: Persistent reduction
   - Loop within block over reduction dimension
   - Configurable via `reduction_loops` parameter

**Selection**:
- If reduction dimension is small → Block reduction
- If large → Tiled or looped reduction

### 5. Launch Grid Calculation

**Formula**:
```python
num_blocks = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
grid = (num_blocks,)  # 1D
# Or multi-dimensional:
grid = (num_blocks_x, num_blocks_y, num_blocks_z)
```

**File**: Generated in AST generation phase

**Considerations**:
- Maximize GPU occupancy
- Balance per-block work
- Avoid grid size limits (2^31-1)

### 6. Memory Access Coalescing

**Goal**: Ensure adjacent threads access adjacent memory.

**Techniques**:
1. **Contiguous indexing**: `indices = offset + tl.arange(0, BLOCK_SIZE)`
2. **Power-of-2 block sizes**: Better alignment
3. **Stride analysis**: Detect non-contiguous access patterns

**Where**: Handled in indexing strategy selection

### 7. Register Pressure Management

**Heuristics**:
- **num_warps**: More warps → less registers per warp
- **num_stages**: More stages → more registers for pipelining
- **Trade-off**: Tune to avoid register spilling

**Autotuner**: Explores this trade-off space

---

## Summary: Transformation Stages

| Stage | Input | Output | Key File |
|-------|-------|--------|----------|
| 1. Entry | User call | BoundKernel | kernel.py |
| 2. Host IR | Python source | AST + origins | host_function.py |
| 3. Type Prop | AST | Typed AST | type_propagation.py |
| 4. Device IR | Typed AST | FX Graph | device_ir.py |
| 5. Inductor | FX Graph | IR nodes (Pointwise/Reduction) | inductor_lowering.py |
| 6. AST Gen | IR nodes | Triton Python AST | generate_ast.py |
| 7. Triton | Triton Python | GPU kernel | (external) |
| 8. Autotune | Configs | Best config | base_search.py |

**End Result**: Optimized GPU kernel callable as a Python function.
