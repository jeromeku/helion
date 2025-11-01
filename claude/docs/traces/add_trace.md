# Execution Trace: examples/add.py

This document provides a **line-by-line** walkthrough of how Helion compiles and executes the simple addition example.

## Source Code

**File**: [examples/add.py](../../examples/add.py)

```python
@helion.kernel()
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = torch.broadcast_tensors(x, y)
    out = torch.empty(x.shape, dtype=torch.promote_types(x.dtype, y.dtype), device=x.device)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out
```

**Call site**:
```python
x = torch.randn([10240, 10240], device='cuda', dtype=torch.float16)
y = torch.randn([10240, 10240], device='cuda', dtype=torch.float16)
result = add(x, y)  # <- Entry point
```

---

## Trace Overview

We'll trace through these stages:
1. [Entry Point & Binding](#1-entry-point--binding)
2. [Host IR Generation](#2-host-ir-generation)
3. [Type Propagation](#3-type-propagation)
4. [Device IR Generation](#4-device-ir-generation)
5. [Inductor Lowering](#5-inductor-lowering)
6. [AST Generation](#6-ast-generation)
7. [Execution](#7-execution)

---

## 1. Entry Point & Binding

### Call: `add(x, y)`

**Location**: User code → [runtime/kernel.py:~250](../../helion/runtime/kernel.py)

```python
# User calls: result = add(x, y)
# This invokes Kernel.__call__()
```

**Step 1.1**: `Kernel.__call__(self, *args)`
```python
# args = (x_tensor, y_tensor)
# x_tensor.shape = torch.Size([10240, 10240])
# x_tensor.dtype = torch.float16
```

**Step 1.2**: Generate specialization key ([kernel.py:182-200](../../helion/runtime/kernel.py#L182-L200))
```python
signature = self.specialization_key(args)
# Returns: (
#   'torch.float16',  # x.dtype
#   torch.Size([10240, 10240]),  # x.shape
#   (10240, 1),  # x.stride()
#   'torch.float16',  # y.dtype
#   torch.Size([10240, 10240]),  # y.shape
#   (10240, 1),  # y.stride()
# )
```

**Step 1.3**: Check cache ([kernel.py:164-166](../../helion/runtime/kernel.py#L164-L166))
```python
cache_key = self._get_bound_kernel_cache_key(args, signature)
bound_kernel = self._bound_kernels.get(cache_key, None)
# First call: bound_kernel = None → need to compile
```

**Step 1.4**: Create BoundKernel ([kernel.py:174](../../helion/runtime/kernel.py#L174))
```python
bound_kernel = BoundKernel(self, args)
# This triggers compilation
```

---

## 2. Host IR Generation

**Entry**: `BoundKernel.__init__()` → `HostFunction.__init__()`

**Location**: [_compiler/host_function.py:73-118](../../helion/_compiler/host_function.py#L73-L118)

### Step 2.1: Extract Source Code

```python
source = inspect.getsource(fn)
# Returns:
"""
@helion.kernel()
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x, y = torch.broadcast_tensors(x, y)
    out = torch.empty(x.shape, dtype=torch.promote_types(x.dtype, y.dtype), device=x.device)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out
"""
```

### Step 2.2: Parse AST

```python
root = ast.parse(textwrap.dedent(source))
root = ast_extension.convert(root)  # Add metadata
# AST structure:
# FunctionDef(name='add', args=['x', 'y'], body=[
#   Assign(targets=['x', 'y'], value=Call(func=torch.broadcast_tensors, args=['x', 'y'])),
#   Assign(targets=['out'], value=Call(func=torch.empty, ...)),
#   For(target='tile', iter=Call(func=hl.tile, args=[Call(func=out.size)]), body=[
#     Assign(targets=[Subscript(out, tile)], value=BinOp(
#       left=Subscript(x, tile),
#       op=Add,
#       right=Subscript(y, tile)
#     ))
#   ]),
#   Return(value=Name('out'))
# ])
```

### Step 2.3: Create Fake Arguments

**Purpose**: Use FakeTensors for shape/dtype tracking without allocating memory.

```python
self.params = inspect.signature(fn).bind(*fake_args)
# fake_args created from real args:
# x_fake = FakeTensor(shape=[10240, 10240], dtype=torch.float16, device='cuda')
# y_fake = FakeTensor(shape=[10240, 10240], dtype=torch.float16, device='cuda')
```

### Step 2.4: Track Origins

**Location**: [host_function.py:172-178](../../helion/_compiler/host_function.py#L172-L178)

```python
# Map fake tensors back to their source:
self.tensor_to_origin[x_fake] = ArgumentOrigin(0, "x")  # arg 0, name "x"
self.tensor_to_origin[y_fake] = ArgumentOrigin(1, "y")  # arg 1, name "y"
```

---

## 3. Type Propagation

**Entry**: `propagate_types(self)` in [host_function.py:114](../../helion/_compiler/host_function.py#L114)

**Location**: [_compiler/type_propagation.py](../../helion/_compiler/type_propagation.py)

### Step 3.1: Initialize Local Types

```python
# For function parameters:
local_types = {
    "x": TensorType(shape=[s0, s1], dtype=torch.float16, device='cuda'),
    "y": TensorType(shape=[s2, s3], dtype=torch.float16, device='cuda'),
}
# s0, s1, s2, s3 are symbolic dimensions
```

### Step 3.2: Propagate Through Statements

**Statement 1**: `x, y = torch.broadcast_tensors(x, y)`

```python
# Call visitor for torch.broadcast_tensors
# Result: Both x and y have shape [s0, s1] (assuming s0=s2, s1=s3)
local_types["x"] = TensorType(shape=[s0, s1], dtype=torch.float16)
local_types["y"] = TensorType(shape=[s0, s1], dtype=torch.float16)
```

**Statement 2**: `out = torch.empty(x.shape, ...)`

```python
# out has same shape as x
local_types["out"] = TensorType(shape=[s0, s1], dtype=torch.float16, device='cuda')
```

**Statement 3**: `for tile in hl.tile(out.size())`

```python
# out.size() returns (s0, s1)
# hl.tile([s0, s1]) creates a tile iterator

# Allocate block dimensions:
block_id_0 = env.allocate_tile_dimension(s0)  # → block_id = 0
block_id_1 = env.allocate_tile_dimension(s1)  # → block_id = 1

# tile type:
local_types["tile"] = TileIndexType(
    block_ids=[0, 1],
    sizes=[s0, s1],  # Full dimension sizes
)

# Update block_sizes tracking:
env.block_sizes[0] = BlockSize(size=s0, block_size=None)  # To be determined by config
env.block_sizes[1] = BlockSize(size=s1, block_size=None)
```

**Statement 4 (inside loop)**: `out[tile] = x[tile] + y[tile]`

```python
# x[tile] creates a TileSlice:
# - Block dimension 0: s0 elements from x.shape[0]
# - Block dimension 1: s1 elements from x.shape[1]
# Result: TensorType with tile dimensions

# BinOp (addition):
# Inductor will handle this, type is still TensorType with tile dims
```

### Step 3.3: Finalize Config Spec

**Location**: [host_function.py:115](../../helion/_compiler/host_function.py#L115)

```python
env.finalize_config_spec()
# Creates ConfigSpec with:
# - 2 tile dimensions (block_ids 0 and 1)
# - Default block size ranges: [32, 64, 128, 256, ...]
# - Default num_warps: [2, 4, 8]
# - Default num_stages: [1, 2, 3, 4]
```

---

## 4. Device IR Generation

**Entry**: `lower_to_device_ir(self)` in [host_function.py:117](../../helion/_compiler/host_function.py#L117)

**Location**: [_compiler/device_ir.py](../../helion/_compiler/device_ir.py)

### Step 4.1: Extract Device Code

**Goal**: Identify code inside `hl.tile()` loop → GPU kernel.

```python
# Host code:
x, y = torch.broadcast_tensors(x, y)
out = torch.empty(...)

# Device code (inside loop):
out[tile] = x[tile] + y[tile]
```

### Step 4.2: Build FX Graph

**Entry**: `_make_fx(device_fn, *tile_args)` ([device_ir.py:87-152](../../helion/_compiler/device_ir.py#L87-L152))

**Device function to trace**:
```python
def device_fn(tile):
    # This is the loop body
    out[tile] = x[tile] + y[tile]
```

**Tracing with torch.fx**:

```python
graph = proxy_tensor.make_fx(device_fn, decomposition_table=...)(tile_proxy)
```

**Resulting FX Graph** (simplified):

```python
def device_fn(tile):
    # tile is the input (TileIndex)

    # Step 1: Load x[tile]
    %x_host = _host_tensor("x")  # Reference to host tensor
    %x_tile = call_function[aten.getitem](%x_host, tile)

    # Step 2: Load y[tile]
    %y_host = _host_tensor("y")
    %y_tile = call_function[aten.getitem](%y_host, tile)

    # Step 3: Add
    %result = call_function[aten.add.Tensor](%x_tile, %y_tile)

    # Step 4: Store to out[tile]
    %out_host = _host_tensor("out")
    call_function[aten.setitem](%out_host, tile, %result)

    return None
```

**FX Graph Structure**:
- Nodes: `_host_tensor` (x3), `aten.getitem` (x2), `aten.add`, `aten.setitem`
- Metadata: Each node has `meta["val"]` with fake tensor info
- Location: Each node has `meta["location"]` for error messages

---

## 5. Inductor Lowering

**Entry**: `prepare_graph_lowerings(graph)` ([inductor_lowering.py:89-106](../../helion/_compiler/inductor_lowering.py#L89-L106))

### Step 5.1: Process Each Node

**Node**: `%result = aten.add.Tensor(%x_tile, %y_tile)`

```python
# Wrap inputs in Inductor types:
x_input = TensorBox(InputBuffer(
    name="add_input0",
    layout=FixedLayout(device='cuda', dtype=torch.float16, size=[bs0, bs1], stride=[bs1, 1])
))
y_input = TensorBox(InputBuffer(
    name="add_input1",
    layout=FixedLayout(device='cuda', dtype=torch.float16, size=[bs0, bs1], stride=[bs1, 1])
))
# bs0, bs1 are block-size symbolic variables

# Call Inductor:
with V.set_graph_handler(graph_lowering):
    result = graph_lowering.call_function(
        torch.ops.aten.add.Tensor,
        x_input,
        y_input
    )
```

**Inductor Returns**:
```python
result = TensorBox(StorageBox(ComputedBuffer(
    name="buf0",
    layout=FixedLayout(...),
    data=Pointwise(
        inner_fn=lambda i0, i1: ops.add(ops.load("add_input0", i0*stride0 + i1),
                                         ops.load("add_input1", i0*stride0 + i1)),
        ranges=[bs0, bs1],
    )
)))
```

**Key**: Inductor has created a `Pointwise` IR node with `inner_fn` that expresses the computation.

### Step 5.2: Attach Lowering

```python
node.meta["lowering"] = PointwiseLowering(
    buffer=computed_buffer,
    input_names=["add_input0", "add_input1"]
)
```

---

## 6. AST Generation

**Entry**: `generate_ast(host_function, config)` ([_compiler/generate_ast.py](../../helion/_compiler/generate_ast.py))

**Config** (example):
```python
config = Config(
    block_sizes=[128, 128],  # BLOCK_SIZE_0=128, BLOCK_SIZE_1=128
    num_warps=4,
    num_stages=1,
    indexing="pointer",
)
```

### Step 6.1: Initialize Device Function

```python
device_function = DeviceFunction("_helion_add", config, codegen)
```

### Step 6.2: Generate Grid Code

**Entry**: `visit_For()` for `hl.tile()` loop ([generate_ast.py:223-300](../../helion/_compiler/generate_ast.py#L223-L300))

**Generate**:

```python
# 1. PID calculation
pid_0 = tl.program_id(0)
pid_1 = tl.program_id(1)

# 2. Offset calculation
offset_0 = pid_0 * BLOCK_SIZE_0
offset_1 = pid_1 * BLOCK_SIZE_1

# 3. Index generation
indices_0 = offset_0 + tl.arange(0, BLOCK_SIZE_0)
indices_1 = offset_1 + tl.arange(0, BLOCK_SIZE_1)

# 4. Masking
mask_0 = indices_0 < s0  # s0 is the dimension size
mask_1 = indices_1 < s1
```

### Step 6.3: Walk FX Graph

**For `aten.add` node**:

Call `lowering.codegen(ctx, node)` ([inductor_lowering.py:464-472](../../helion/_compiler/inductor_lowering.py#L464-L472))

```python
# PointwiseLowering.codegen():
indices = [sympy.Symbol("i0"), sympy.Symbol("i1")]

# Evaluate Inductor's inner_fn:
with install_inductor_kernel_handlers():
    output_name = buffer.data.inner_fn(indices)
    # This calls GenerateASTFromInductor.add()
    # which returns an AST expression
```

**Generated AST**:
```python
# Load x:
v0 = tl.load(x_ptr + indices_0[:, None] * stride_x_0 + indices_1[None, :] * stride_x_1,
             mask=mask_0[:, None] & mask_1[None, :])

# Load y:
v1 = tl.load(y_ptr + indices_0[:, None] * stride_y_0 + indices_1[None, :] * stride_y_1,
             mask=mask_0[:, None] & mask_1[None, :])

# Add:
v2 = v0 + v1

# Store:
tl.store(out_ptr + indices_0[:, None] * stride_out_0 + indices_1[None, :] * stride_out_1,
         v2,
         mask=mask_0[:, None] & mask_1[None, :])
```

### Step 6.4: Generate Complete Kernel

**Final Triton Code**:

```python
import triton
import triton.language as tl

@triton.jit
def _helion_add(
    x_ptr,
    y_ptr,
    out_ptr,
    s0,  # Dimension 0 size
    s1,  # Dimension 1 size
    stride_x_0, stride_x_1,
    stride_y_0, stride_y_1,
    stride_out_0, stride_out_1,
    BLOCK_SIZE_0: tl.constexpr,
    BLOCK_SIZE_1: tl.constexpr,
):
    # PID calculation
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # Offset calculation
    offset_0 = pid_0 * BLOCK_SIZE_0
    offset_1 = pid_1 * BLOCK_SIZE_1

    # Index generation
    indices_0 = offset_0 + tl.arange(0, BLOCK_SIZE_0)
    indices_1 = offset_1 + tl.arange(0, BLOCK_SIZE_1)

    # Masking
    mask_0 = indices_0 < s0
    mask_1 = indices_1 < s1

    # 2D indexing via broadcasting
    idx_2d_0 = indices_0[:, None]
    idx_2d_1 = indices_1[None, :]
    mask_2d = mask_0[:, None] & mask_1[None, :]

    # Load x
    x_offset = idx_2d_0 * stride_x_0 + idx_2d_1 * stride_x_1
    x = tl.load(x_ptr + x_offset, mask=mask_2d)

    # Load y
    y_offset = idx_2d_0 * stride_y_0 + idx_2d_1 * stride_y_1
    y = tl.load(y_ptr + y_offset, mask=mask_2d)

    # Compute
    result = x + y

    # Store
    out_offset = idx_2d_0 * stride_out_0 + idx_2d_1 * stride_out_1
    tl.store(out_ptr + out_offset, result, mask=mask_2d)
```

### Step 6.5: Calculate Launch Grid

```python
def grid_fn(meta):
    return (
        (meta["s0"] + meta["BLOCK_SIZE_0"] - 1) // meta["BLOCK_SIZE_0"],  # 10240 / 128 = 80
        (meta["s1"] + meta["BLOCK_SIZE_1"] - 1) // meta["BLOCK_SIZE_1"],  # 10240 / 128 = 80
    )
    # Grid: (80, 80) = 6400 blocks
```

---

## 7. Execution

### Step 7.1: Compile with Triton

```python
# Triton compiles the kernel:
compiled_kernel = triton.JITFunction(_helion_add)
```

**Triton Pipeline**:
1. Parse Python AST
2. Convert to Triton IR (MLIR)
3. Optimize (MLIR passes)
4. Lower to LLVM IR
5. Compile to PTX
6. JIT to CUDA binary (SASS)

### Step 7.2: Prepare Arguments

```python
meta = {
    "s0": 10240,
    "s1": 10240,
    "stride_x_0": 10240,
    "stride_x_1": 1,
    "stride_y_0": 10240,
    "stride_y_1": 1,
    "stride_out_0": 10240,
    "stride_out_1": 1,
    "BLOCK_SIZE_0": 128,
    "BLOCK_SIZE_1": 128,
}

grid = grid_fn(meta)  # (80, 80)
```

### Step 7.3: Launch Kernel

```python
compiled_kernel[grid](
    x.data_ptr(),
    y.data_ptr(),
    out.data_ptr(),
    10240, 10240,  # s0, s1
    10240, 1,  # x strides
    10240, 1,  # y strides
    10240, 1,  # out strides
    BLOCK_SIZE_0=128,
    BLOCK_SIZE_1=128,
)
```

**GPU Execution**:
- Launch 6400 blocks (80 x 80 grid)
- Each block: 128x128 elements = 16384 elements
- Threads per block: Determined by Triton (typically 128 threads)
- Each thread processes multiple elements (vectorized)

### Step 7.4: Return Result

```python
return out  # Tensor with x + y
```

---

## Performance Analysis

**Problem Size**: 10240 x 10240 = ~105M elements

**Block Configuration**:
- BLOCK_SIZE_0 = 128
- BLOCK_SIZE_1 = 128
- Elements per block: 16384

**Grid Size**: 80 x 80 = 6400 blocks

**Memory Traffic**:
- Load x: 105M * 2 bytes (fp16) = 210 MB
- Load y: 105M * 2 bytes = 210 MB
- Store out: 105M * 2 bytes = 210 MB
- **Total: 630 MB**

**Compute**: ~105M adds

**Bottleneck**: Memory bandwidth (simple elementwise op)

**Expected Performance**:
- A100 GPU: ~2 TB/s bandwidth
- Theoretical: 630 MB / (2000 GB/s) = 0.315 ms
- Actual: ~0.4-0.5 ms (includes kernel launch overhead)

---

## Key Takeaways

1. **User Code → FX Graph**: Helion parses Python, builds FX graph
2. **FX Graph → Inductor IR**: Delegates operator semantics to Inductor
3. **Inductor IR → Triton AST**: Applies tile strategies, generates code
4. **Triton AST → GPU Kernel**: Triton compiles to optimized binary
5. **Specialization**: Compiles once per unique input signature
6. **Masking**: Handles non-divisible sizes gracefully
7. **2D Tiling**: Efficient for 2D data, uses 2D grid

This simple example demonstrates the entire compilation pipeline from user code to GPU execution!
