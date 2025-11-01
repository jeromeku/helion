# Execution Trace: examples/blackwell_attention.py

This document traces the **unique aspects** of the Blackwell-optimized Flash Attention example, showcasing advanced features like inline assembly, persistent kernels, and GPU-specific optimizations.

## Source Code Overview

**File**: [examples/blackwell_attention.py](../../examples/blackwell_attention.py)

**Key Features**:
- **Inline PTX assembly** - Direct GPU instructions (`hl.inline_asm_elementwise`)
- **Persistent kernels** - `pid_type="persistent_interleaved"`
- **Tensor descriptors** - Blackwell's TMA (Tensor Memory Accelerator)
- **Advanced config** - Warp specialization, data partitioning, register limits
- **Flash Attention algorithm** - Memory-efficient attention with tiling
- **Online softmax** - Numerically stable softmax with running max/sum
- **`hl.specialize()`** - Compile-time constant folding
- **`hl.register_block_size()`** - Explicit tile size registration
- **Multiple configs** - Pre-defined config list for autotuning

```python
@helion.kernel(
    configs=[
        helion.Config(
            block_sizes=[256, N],
            range_warp_specializes=[OUTER_LOOP or None, None if OUTER_LOOP else True],
            pid_type="persistent_interleaved",
            indexing="tensor_descriptor",
            num_warps=4,
            num_stages=3,
            _triton_range_id_data_partition_factor=0,
            _triton_range_value_data_partition_factor=2,
            _triton_config_maxRegAutoWS=maxreg,
        )
        for N in [64, 128]
        for OUTER_LOOP in [True]
        for maxreg in [152, 192]
    ],
    static_shapes=True,
    autotune_accuracy_check=False,
)
def blackwell_attention_kernel(...):
    # Flash attention implementation
    ...
```

---

## Unique Feature 1: Inline PTX Assembly

### Custom SIMD Instructions

**Code**:
```python
def _mul_f32x2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Vectorized F32 PTX MUL"""
    return hl.inline_asm_elementwise(
        """
            {
                .reg .b64 ra, rb, rc;
                mov.b64 ra, { $2, $3 };
                mov.b64 rb, { $4, $5 };
                mul.f32x2 rc, ra, rb;  # <-- 2-way SIMD multiply
                mov.b64 { $0, $1 }, rc;
            }
            """,
        "=r,=r,r,r,r,r",  # Constraints: 2 outputs, 4 inputs
        [a, b],  # Input tensors
        dtype=torch.float32,
        is_pure=True,
        pack=2,  # Pack 2 FP32 values into 1 B64 register
    )
```

### How It Works

**`hl.inline_asm_elementwise`** ([language/inline_asm_ops.py](../../helion/language/inline_asm_ops.py)):

**Signature**:
```python
def inline_asm_elementwise(
    asm_string: str,  # PTX assembly code
    constraints: str,  # Input/output constraints
    args: list,  # Input tensors
    dtype: torch.dtype,
    is_pure: bool = True,  # No side effects
    pack: int = 1,  # Number of elements per instruction
) -> Tile:
```

**PTX Template**:
```ptx
{
    .reg .b64 ra, rb, rc;           // Declare 64-bit registers
    mov.b64 ra, { $2, $3 };         // Pack 2 FP32 into 1 B64
    mov.b64 rb, { $4, $5 };         // Pack 2 FP32 into 1 B64
    mul.f32x2 rc, ra, rb;           // SIMD multiply (2 ops at once)
    mov.b64 { $0, $1 }, rc;         // Unpack result
}
```

**Constraints**: `"=r,=r,r,r,r,r"`
- `=r`: Output register
- `r`: Input register
- 2 outputs + 4 inputs = 6 constraints

### Code Generation

**FX Graph**:
```python
%result = call_function[hl.inline_asm_elementwise](
    asm_string="...",
    constraints="=r,=r,r,r,r,r",
    args=[a, b],
    dtype=torch.float32,
    pack=2,
)
```

**Generated Triton** ([language/inline_asm_ops.py codegen](../../helion/language/inline_asm_ops.py)):

```python
# For each element (but pack=2, so 2 elements at once):
result = tl.inline_asm_elementwise(
    """
    {
        .reg .b64 ra, rb, rc;
        mov.b64 ra, { $2, $3 };
        mov.b64 rb, { $4, $5 };
        mul.f32x2 rc, ra, rb;
        mov.b64 { $0, $1 }, rc;
    }
    """,
    "=r,=r,r,r,r,r",
    [a, b],
    dtype=tl.float32,
    is_pure=True,
    pack=2,
)
```

**Why Use This?**:
- **2x throughput**: Process 2 FP32 ops per instruction
- **Blackwell optimization**: Blackwell GPUs have enhanced SIMD units
- **Explicit control**: Override Triton's default code generation

---

## Unique Feature 2: Persistent Kernels

### Config Option

```python
pid_type="persistent_interleaved"
```

### What Are Persistent Kernels?

**Normal kernel**: Each block processes one tile, then exits
```python
# Traditional:
pid = tl.program_id(0)
# Process tile at position pid
# Exit
```

**Persistent kernel**: Each block processes multiple tiles in a loop
```python
# Persistent:
pid = tl.program_id(0)
for work_id in range(pid, num_tiles, num_blocks):
    # Process tile at position work_id
    # Continue to next tile
```

### Why Persistent?

**Benefits**:
1. **Fewer kernel launches**: Amortize launch overhead
2. **Better L2 cache**: Reuse data across tiles
3. **Load balancing**: Blocks finish at different times, auto-balance

**Trade-offs**:
- Higher register pressure (loop state)
- May reduce occupancy
- Best for large workloads

### Implementation

**File**: [_compiler/program_id.py:PersistentInterleavedProgramIDs](../../helion/_compiler/program_id.py)

**Generated Code** (simplified):
```python
num_blocks_launched = tl.num_programs(0)
pid_start = tl.program_id(0)

# Interleaved scheduling
for work_idx in range(pid_start, total_work, num_blocks_launched):
    pid_m = work_idx // grid_n
    pid_n = work_idx % grid_n

    # Process tile (pid_m, pid_n)
    offset_m = pid_m * BLOCK_M
    offset_n = pid_n * BLOCK_N
    # ... computation ...
```

**"Interleaved"**: Blocks are distributed round-robin across tiles.

---

## Unique Feature 3: Tensor Descriptors (TMA)

### Config Option

```python
indexing="tensor_descriptor"
```

### What is TMA?

**Tensor Memory Accelerator** (Hopper/Blackwell feature):
- Hardware unit for memory access
- Automatic bounds checking
- Async memory copy (overlaps compute)
- Optimal for 2D/3D tiled access

### Usage in This Kernel

**Generated Code** ([_compiler/indexing_strategy.py](../../helion/_compiler/indexing_strategy.py)):

```python
# Create descriptor for Q tensor
desc_q = tl.make_tensor_descriptor(
    q_ptr,  # Base pointer
    shape=[MM, D],  # Full tensor shape
    strides=[D, 1],  # Row-major
    block_shape=[BLOCK_M, D],  # Tile shape
    dtype=tl.float16,
)

# Load tile using TMA
q_tile = tl.load_block_ptr(desc_q, offsets=[offset_m, 0])
```

**vs. Pointer Arithmetic**:
```python
# Traditional pointer approach:
offsets_m = offset_m + tl.arange(0, BLOCK_M)
offsets_d = tl.arange(0, D)
offsets = offsets_m[:, None] * D + offsets_d[None, :]
mask = offsets_m[:, None] < MM
q_tile = tl.load(q_ptr + offsets, mask=mask)
```

**TMA Advantages**:
- **Faster**: ~20-30% speedup
- **Less register pressure**: No offset calculations
- **Automatic masking**: Hardware handles bounds

---

## Unique Feature 4: Warp Specialization

### Config Option

```python
range_warp_specializes=[OUTER_LOOP or None, None if OUTER_LOOP else True]
```

### What is Warp Specialization?

**Normal execution**: All warps execute the same code
```python
for k in range(0, K, BLOCK_K):  # All warps execute this loop
    # Load, compute, store
```

**Warp specialization**: Different warps do different tasks
```python
if warp_id < 2:
    # Warps 0-1: Memory operations (load/store)
    for k in range(...):
        load_async(...)
elif warp_id < 4:
    # Warps 2-3: Computation
    for k in range(...):
        compute(...)
```

### Why Use It?

**Pipeline parallelism**:
- Some warps load next tile
- Other warps compute current tile
- Overlap memory and compute

**Blackwell advantage**: More SM resources, benefits from specialization.

### Generated Code

**With `range_warp_specialize=True`**:
```python
for k in tl.range(0, K, BLOCK_K, warp_specialize=True):
    # Triton's compiler assigns warp roles
    ...
```

**Triton handles**:
- Warp assignment
- Synchronization
- Data passing between warps

---

## Unique Feature 5: Flash Attention Algorithm

### The Problem

**Naive Attention**:
```python
S = Q @ K.T  # [M, N] - Requires O(M*N) memory
P = softmax(S, dim=-1)
O = P @ V
```

**Issue**: For M=4096, N=4096, S requires 64MB (FP16). Doesn't fit in shared memory!

### Flash Attention Solution

**Tiled computation with online softmax**:
```python
for tile_m in hl.tile(M, block_size=BLOCK_M):
    m_i = -inf  # Running max
    l_i = 1.0   # Running sum
    acc = zeros([BLOCK_M, D])

    for tile_n in hl.tile(N, block_size=BLOCK_N):
        # Compute attention scores for this tile
        qk = q_tile @ k_tile.T  # [BLOCK_M, BLOCK_N]

        # Online softmax update
        m_i_new = max(m_i, max(qk, dim=-1))
        alpha = exp(m_i - m_i_new)
        l_i = l_i * alpha + sum(exp(qk - m_i_new), dim=-1)

        # Update accumulator
        p = exp(qk - m_i_new)
        acc = acc * alpha + p @ v_tile

        m_i = m_i_new

    # Normalize
    out = acc / l_i
```

**Key**: Never materialize full S matrix, process in tiles.

### Online Softmax Implementation

**Code from example**:
```python
m_i = hl.zeros([tile_m]) - float("inf")  # Running max
l_i = hl.zeros([tile_m]) + 1.0           # Running sum (exp space)

for tile_n in hl.tile(N, block_size=block_n):
    qk = hl.dot(q, k.T) * qk_scale  # Attention scores

    # Update running max
    m_i_new = torch.maximum(m_i, torch.max(qk, dim=-1))

    # Compute correction factor
    alpha = torch.exp(m_i - m_i_new)

    # Update running sum
    p = torch.exp(qk - m_i_new)
    l_i = l_i * alpha + torch.sum(p, dim=-1)

    # Update output accumulator
    o_acc = o_acc * alpha[:, None] + hl.dot(p, v)

    m_i = m_i_new
```

**Why it works**:
- `m_i` tracks maximum score seen so far
- `l_i` tracks sum in numerically stable way
- `alpha` corrects previous accumulators when max changes

---

## Unique Feature 6: Advanced Config Options

### Data Partitioning

```python
_triton_range_id_data_partition_factor=0,
_triton_range_value_data_partition_factor=2,
```

**Purpose**: Control how data is distributed across SMs.

**`_triton_range_id_data_partition_factor=0`**:
- Partition loop index (ID) space
- 0 = partition the outer loop (M dimension)

**`_triton_range_value_data_partition_factor=2`**:
- Partition loop values (data)
- 2 = split data processing 2 ways

**Effect**: Better load balancing and SM utilization.

### Register Limit

```python
_triton_config_maxRegAutoWS=maxreg  # 152 or 192
```

**Purpose**: Limit register usage to increase occupancy.

**Trade-off**:
- More registers → Better performance per thread
- Fewer registers → More concurrent threads (higher occupancy)

**Blackwell**: Has more registers (per SM), so can use higher limits.

### Warp Specialization Options

```python
range_warp_specializes=[OUTER_LOOP or None, None if OUTER_LOOP else True]
```

**`OUTER_LOOP=True`**:
- `[True, None]`: Specialize outer loop (M dimension), not inner (N dimension)

**Why?**:
- Outer loop: Large trip count, benefits from specialization
- Inner loop: Small trip count, overhead not worth it

---

## Unique Feature 7: `hl.specialize()` and `hl.register_block_size()`

### `hl.specialize()`

**Code**:
```python
D = hl.specialize(D)   # Make D a compile-time constant
Dv = hl.specialize(Dv)
```

**Purpose**: Tell compiler this value is constant for this specialization.

**Effect**:
- Triton can unroll loops over D
- Better register allocation
- Constant propagation optimizations

**Generated**:
```python
# Instead of: for d in range(D):
# Unrolled to: ... operation for d=0; operation for d=1; ...
```

### `hl.register_block_size()`

**Code**:
```python
block_m = hl.register_block_size(M)
block_n = hl.register_block_size(N)
```

**Purpose**: Declare a tunable block size for this dimension.

**Later use**:
```python
for tile_m in hl.tile(MM, block_size=block_m):
    # block_m is the config's BLOCK_M
```

**Benefit**: Explicit control over which dimensions are tiled and how.

---

## Unique Feature 8: Multiple Predefined Configs

### Config List Comprehension

```python
configs=[
    helion.Config(
        block_sizes=[256, N],
        # ... other options ...
    )
    for N in [64, 128]
    for OUTER_LOOP in [True]
    for maxreg in [152, 192]
]
# Generates: 2 * 1 * 2 = 4 configs
```

**Configs**:
1. `block_sizes=[256, 64], maxreg=152`
2. `block_sizes=[256, 64], maxreg=192`
3. `block_sizes=[256, 128], maxreg=152`
4. `block_sizes=[256, 128], maxreg=192`

### Why Multiple Configs?

**Autotuning starts with these**:
- Skip random exploration
- Focus on known-good patterns
- Reduce tuning time

**For Attention**:
- N=64: Better for smaller head dimensions
- N=128: Better for larger heads
- maxreg=152: Higher occupancy
- maxreg=192: More registers per thread

---

## Performance Characteristics

### Problem Size (Example)

- B = 16 batches
- H = 32 heads
- M = 4096 sequence length (query)
- N = 4096 sequence length (key/value)
- D = 64 head dimension

**Total work**: B × H × M × N × D ≈ 2.2 trillion FLOPs

### Memory Access Pattern

**Flash Attention advantage**:
```
Naive: Read Q (16GB), K (16GB), Write S (64MB), Read S, ...
Flash: Read Q, K, V once, write O once
Memory: ~32GB vs ~128GB (4x reduction!)
```

### Expected Performance (H100)

- Compute: ~2.2 TFLOP
- Triton Flash Attention: ~500-600 TFLOP/s
- Expected time: ~4ms

**Bottleneck**: Memory bandwidth (even with tiling).

---

## Comparison: Key Differences from Other Examples

| Feature | add.py | fp8_gemm.py | blackwell_attention.py |
|---------|--------|-------------|------------------------|
| **Inline ASM** | No | No | Yes (`mul.f32x2`) |
| **PID type** | Flat | Flat | Persistent interleaved |
| **Indexing** | Pointer | Pointer | Tensor descriptor (TMA) |
| **Algorithm** | Elementwise | Matmul | Flash Attention |
| **Warp Specialization** | No | No | Yes |
| **Data Partitioning** | No | No | Yes |
| **Precision** | FP16 | FP8/FP32/FP16 | FP16 |
| **Configs** | Default | Override | Multiple predefined |
| **Target Hardware** | Generic | Hopper+ | Blackwell |

---

## Summary

**Blackwell Attention showcases**:
1. **Inline PTX**: Direct GPU instruction control for SIMD
2. **Persistent kernels**: Amortize launch overhead, improve L2 reuse
3. **Tensor descriptors**: Hardware-accelerated memory access
4. **Warp specialization**: Pipeline parallelism within blocks
5. **Flash Attention**: Memory-efficient online softmax algorithm
6. **Advanced tuning**: Data partitioning, register limits
7. **Hardware-specific**: Optimized for Blackwell architecture

This example represents the **pinnacle** of Helion's capabilities: combining high-level algorithmic patterns with low-level hardware control to achieve state-of-the-art performance for complex operations like attention.
