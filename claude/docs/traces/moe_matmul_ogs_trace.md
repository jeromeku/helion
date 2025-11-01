# Execution Trace: examples/moe_matmul_ogs.py

This document traces the **unique aspects** of the Mixture-of-Experts (MoE) matrix multiplication example, focusing on features not present in the simple add.py example.

## Source Code Overview

**File**: [examples/moe_matmul_ogs.py](../../examples/moe_matmul_ogs.py)

**Key Features**:
- **Grid iteration** (`hl.grid(E)`) - Iterate over experts, not tiles
- **Nested tiling** - 2D tiles within grid iteration
- **Dynamic shapes** - `static_shapes=False` decorator
- **Matrix multiplication** - Using `torch.addmm` in reduction loop
- **Conditional execution** - `if num_tokens != 0` on GPU
- **Complex indexing** - Gather/scatter via indirect indexing
- **Masking** - Variable token counts per expert

```python
@helion.kernel(static_shapes=False)
def moe_matmul_ogs(...):
    for e_idx in hl.grid(E):  # Grid over experts
        start = expert_token_offsets[e_idx]
        num_tokens = expert_token_counts[e_idx]
        if num_tokens != 0:  # Conditional execution
            for tile_t, tile_n in hl.tile([max_T_per_expert, N]):
                # Masking for variable tokens
                token_valid = local_token_offsets < num_tokens
                # Gather via indirect indexing
                expert_orig_token_indices = sorted_to_orig_token_idx[...]
                # Matmul reduction
                acc = hl.zeros([tile_t, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(K):
                    A_frag = A[expert_orig_token_indices, tile_k]
                    W_frag = W[e_idx, tile_k, tile_n]
                    acc = torch.addmm(acc, A_frag, W_frag)
                # Masked scatter
                C[expert_orig_token_indices, tile_n] = torch.where(mask, acc, existing)
```

---

## Unique Feature 1: Grid Iteration

### Difference from add.py

**add.py**: Single `hl.tile()` loop → one kernel launch
```python
for tile in hl.tile(out.size()):
    out[tile] = x[tile] + y[tile]
```

**moe_matmul_ogs.py**: `hl.grid(E)` + `hl.tile()` → multiple kernels or dispatching
```python
for e_idx in hl.grid(E):  # Outer grid
    for tile_t, tile_n in hl.tile([max_T_per_expert, N]):  # Inner tiles
        ...
```

### How Grid Works

**Type Propagation** ([type_propagation.py](../../helion/_compiler/type_propagation.py)):

```python
# hl.grid(E) creates a GridIndexType
local_types["e_idx"] = GridIndexType(
    block_ids=[],  # No tile dimensions
    grid_size=E,
)
```

### Device IR Generation

**Two options**:
1. **Fused kernel**: All experts in one kernel, dispatch via PID
2. **Separate kernels**: One kernel launch per expert

**For this example**: Fused kernel with `ForEachProgramID` strategy.

**Generated PID Logic** ([_compiler/program_id.py:ForEachProgramID](../../helion/_compiler/program_id.py)):

```python
# Pseudo-code:
pid_shared = tl.program_id(0)
num_blocks_per_expert = (max_T_per_expert // BLOCK_SIZE_0) * (N // BLOCK_SIZE_1)

expert_idx = pid_shared // num_blocks_per_expert
if expert_idx == 0:
    # Process expert 0
    ...
elif expert_idx == 1:
    # Process expert 1
    ...
# etc.
```

**Key Insight**: Grid creates multiple execution paths within a single kernel.

---

## Unique Feature 2: Dynamic Shapes

### Decorator Difference

**add.py**: Static shapes (default)
```python
@helion.kernel()  # static_shapes=True by default
```

**moe_matmul_ogs.py**: Explicit dynamic shapes
```python
@helion.kernel(static_shapes=False)
```

### What Changes?

**Static Shapes** (`static_shapes=True`):
- All tensor dimensions must be known at compile time
- Shapes are part of specialization key
- Recompile if shapes change

**Dynamic Shapes** (`static_shapes=False`):
- Dimensions can be symbolic (e.g., `s0`, `s1`)
- Only dtype and strides in specialization key
- Same kernel works for different sizes

**Example**:
```python
# With static_shapes=True:
# shape [1000, 500] → compile kernel_1
# shape [2000, 500] → compile kernel_2 (different kernel!)

# With static_shapes=False:
# shape [1000, 500] → compile kernel_1
# shape [2000, 500] → reuse kernel_1 (same kernel, different grid)
```

### Implementation Details

**Shape Environment** ([_compiler/compile_environment.py](../../helion/_compiler/compile_environment.py)):

```python
if static_shapes:
    # Concrete dimensions
    shape = [1000, 500]
else:
    # Symbolic dimensions
    shape_env.create_symintnode(...)
    shape = [s0, s1]  # SymInts
```

**Grid Calculation**: With dynamic shapes, grid size is computed at runtime:
```python
grid = (
    (s0 + BLOCK_SIZE_0 - 1) // BLOCK_SIZE_0,  # Evaluated at runtime
    (s1 + BLOCK_SIZE_1 - 1) // BLOCK_SIZE_1,
)
```

---

## Unique Feature 3: Conditional Execution on GPU

### Device-Side Conditionals

**Code**:
```python
for e_idx in hl.grid(E):
    num_tokens = expert_token_counts[e_idx]
    if num_tokens != 0:  # <- Device conditional
        # Process tokens for this expert
        ...
```

### How It Compiles

**FX Graph**:
```python
%num_tokens = call_function[aten.getitem](expert_token_counts, e_idx)
%cond = call_function[aten.ne](%num_tokens, 0)  # num_tokens != 0
# Create control flow node
```

**Device IR** ([device_ir.py:250-264](../../helion/_compiler/device_ir.py#L250-L264)):

```python
class IfGraphInfo(NodeArgsGraphInfo):
    def codegen(self, state):
        test = state.ast_arg(0)  # The condition
        state.add_statement(ast.If(test=test, body=body, orelse=[]))
        ...
```

**Generated Triton**:
```python
num_tokens = tl.load(expert_token_counts_ptr + e_idx)
if num_tokens != 0:
    # Conditional body
    offset_0 = ...
    indices_0 = ...
    # ... rest of computation
```

**Key**: Entire blocks may be skipped, not just individual threads.

---

## Unique Feature 4: Indirect Indexing (Gather/Scatter)

### The Problem

Tokens are sorted by expert. We need to:
1. **Gather** inputs from original positions
2. **Compute** on gathered data
3. **Scatter** results back to original positions

**Indexing**:
```python
expert_sorted_token_indices = start + local_token_offsets_valid
expert_orig_token_indices = sorted_to_orig_token_idx[expert_sorted_token_indices]

# Gather:
A_frag = A[expert_orig_token_indices, tile_k]

# Scatter:
C[expert_orig_token_indices, tile_n] = result
```

### How It Compiles

**FX Graph** (gather):
```python
# Load index tensor
%indices = call_function[aten.getitem](sorted_to_orig_token_idx, expert_sorted_token_indices)

# Load via indices (gather)
%A_frag = call_function[aten.index](A, [indices, tile_k])
```

**Inductor Lowering**:
```python
# Inductor creates a Pointwise node:
inner_fn = lambda i, j: ops.load("A", indices[i] * stride_A_0 + j * stride_A_1)
```

**Generated Triton** (simplified):
```python
# Load indices
indices_tensor = tl.load(indices_ptr + ...)

# Gather A using indices
offsets_A = indices_tensor[:, None] * stride_A_0 + tile_k_indices[None, :] * stride_A_1
A_frag = tl.load(A_ptr + offsets_A, mask=...)
```

**Performance Note**: Indirect loads break memory coalescing, but necessary for this pattern.

---

## Unique Feature 5: Nested Reduction (Matmul)

### The Pattern

```python
acc = hl.zeros([tile_t, tile_n], dtype=torch.float32)
for tile_k in hl.tile(K):  # Reduction loop
    A_frag = A[expert_orig_token_indices, tile_k]
    W_frag = W[e_idx, tile_k, tile_n]
    acc = torch.addmm(acc, A_frag, W_frag)  # acc = A_frag @ W_frag + acc
```

### Type Propagation

**Loop Analysis** ([type_propagation.py](../../helion/_compiler/type_propagation.py)):

```python
# tile_k creates a reduction dimension
block_id_k = env.allocate_reduction_dimension(K)  # Reduction, not grid dimension
env.block_sizes[block_id_k].reduction = True  # Mark as reduction

# acc is accumulator across iterations
local_types["acc"] = TensorType(
    shape=[block_t, block_n],  # Tile shape
    dtype=torch.float32,
)
```

### Device IR

**Reduction Loop Graph** ([device_ir.py:244-248](../../helion/_compiler/device_ir.py#L244-L248)):

```python
class ReductionLoopGraphInfo(ForLoopGraphInfo):
    # Special handling for reduction loops
    # Can be rolled/unrolled based on config.reduction_loops
```

### Generated Code

**Option 1: Rolled Reduction** (`reduction_loops=[ReductionLoopSpec.roll()]`):
```python
acc = tl.zeros([BLOCK_T, BLOCK_N], dtype=tl.float32)
for k_offset in range(0, K, BLOCK_K):
    k_indices = k_offset + tl.arange(0, BLOCK_K)
    k_mask = k_indices < K
    A_frag = tl.load(...)
    W_frag = tl.load(...)
    acc = tl.dot(A_frag, W_frag, acc)  # FMA into accumulator
```

**Option 2: Unrolled Reduction** (default):
```python
# Each K tile is a separate load + dot, all fused
# No explicit loop, Helion unrolls based on K size
```

---

## Unique Feature 6: Complex Masking

### Multi-Level Masking

**Three mask types**:
1. **Token validity**: `token_valid = local_token_offsets < num_tokens`
2. **Tile bounds**: `mask_0 = indices_0 < max_T_per_expert`
3. **Combined**: `mask_2d = token_valid.view(T, 1).expand(T, N)`

**Code**:
```python
token_valid = local_token_offsets < num_tokens
local_token_offsets_valid = torch.where(token_valid, local_token_offsets, 0)

# Later, for storing:
mask_2d = token_valid.view(block_T, 1).expand(block_T, block_N)
C[indices] = torch.where(mask_2d, acc, existing_values)
```

### FX Graph

```python
%token_valid = call_function[aten.lt](local_token_offsets, num_tokens)
%local_offsets_valid = call_function[aten.where](token_valid, local_offsets, 0)
```

### Generated Triton

```python
token_valid = local_token_offsets < num_tokens
local_token_offsets_valid = tl.where(token_valid, local_token_offsets, 0)

# For scatter:
existing = tl.load(C_ptr + offsets, mask=mask_2d, other=0.0)
result_masked = tl.where(mask_2d, acc.to(tl.float16), existing)
tl.store(C_ptr + offsets, result_masked, mask=mask_2d)
```

**Key**: Masking prevents invalid writes and ensures correctness for variable-length sequences.

---

## Performance Characteristics

### Problem Size
- T = 1000 tokens
- K = 500 input features
- N = 200 output features
- E = 30 experts

### Challenges

1. **Load Imbalance**: Some experts get more tokens than others
   - Solution: `ForEachProgramID` can handle variable work per expert

2. **Indirect Memory Access**: Gather/scatter breaks coalescing
   - Solution: Tile to amortize indexing overhead

3. **Reduction Overhead**: Matmul requires K-dimension reduction
   - Solution: Use `tl.dot` for hardware acceleration

### Optimization Opportunities

**Config Tuning**:
- `block_sizes`: Balance register pressure and occupancy
- `reduction_loops`: Roll for large K, unroll for small K
- `num_stages`: Pipeline K-dimension loads

**Expected Bottleneck**: Memory bandwidth for indirect access.

---

## Summary: Key Differences from add.py

| Feature | add.py | moe_matmul_ogs.py |
|---------|--------|-------------------|
| **Loop Type** | `hl.tile()` | `hl.grid(E)` + `hl.tile()` |
| **Shape Handling** | Static | Dynamic (`static_shapes=False`) |
| **Conditionals** | None | Device-side `if num_tokens != 0` |
| **Indexing** | Direct | Indirect (gather/scatter) |
| **Computation** | Elementwise add | Matmul reduction |
| **Masking** | Simple bounds | Multi-level, variable length |
| **Control Flow** | Single path | Multiple paths (per expert) |

This example showcases Helion's ability to handle complex, real-world ML workloads with dynamic shapes, conditionals, and sophisticated indexing patterns.
