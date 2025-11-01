# Helion Architecture

This document describes the high-level architecture of Helion, a Python-embedded DSL that compiles tiled operations to optimized Triton kernels.

## Table of Contents

1. [Bird's Eye View](#birds-eye-view)
2. [Directory Structure](#directory-structure)
3. [Torch/Torch.compile Integration](#torchtorchcompile-integration)
4. [Kernel Generation Pipeline](#kernel-generation-pipeline)
5. [Example Traces](#example-traces)

---

## Bird's Eye View

**What is Helion?** Helion is a compiler that takes high-level Python code with tiling annotations and generates optimized GPU kernels using Triton as the backend.

**Key Design Principles:**
- **DSL First**: Users write Python code with explicit tile operations (`hl.tile`, `hl.grid`, etc.)
- **Torch Integration**: Leverages PyTorch's compilation infrastructure (Dynamo, Inductor) for operator lowering
- **Multi-Level IR**: Transforms through Host IR → Device IR → FX Graph → Triton AST
- **Autotuning**: Explores large configuration spaces for optimal performance

**The Big Picture:**

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Code                                │
│                  @helion.kernel decorator                        │
│              Python + hl.tile() DSL constructs                   │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Runtime Layer                               │
│         helion/runtime/kernel.py: BoundKernel                    │
│         - Compilation orchestration                              │
│         - Caching compiled kernels                               │
│         - Autotuning coordination                                │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Compiler Frontend                             │
│         helion/_compiler/host_function.py                        │
│         - Parse Python AST                                       │
│         - Build Host IR (CPU control flow)                       │
│         - Extract device kernels                                 │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Device IR Generation                           │
│         helion/_compiler/device_ir.py                            │
│         - Build FX graph from device code                        │
│         - Type propagation & shape inference                     │
│         - Tile strategy selection                                │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│              Inductor Lowering (Torch Integration)               │
│         helion/_compiler/inductor_lowering.py                    │
│         - Lower FX ops to Triton IR using torch._inductor        │
│         - Reuse Inductor's decomposition tables                  │
│         - Generate optimized memory access patterns              │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Triton Codegen                                  │
│         helion/_compiler/generate_ast.py                         │
│         - Convert Triton IR to Triton Python AST                 │
│         - Apply indexing strategies (pointer/block_ptr/TMA)      │
│         - Generate launch parameters                             │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│              Triton Compiler → PTX → Kernel                      │
│         Uses Triton's MLIR-based backend                         │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Autotuner                                    │
│         helion/autotuner/base_search.py                          │
│         - Search configuration space                             │
│         - Benchmark kernel variants                              │
│         - Select best configuration                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
helion/
├── runtime/              # User-facing APIs and kernel management
│   ├── kernel.py         # @helion.kernel decorator, BoundKernel, compilation entry
│   ├── config.py         # Config dataclass with tuning parameters
│   ├── settings.py       # Global settings and environment variables
│   └── jit.py            # JIT compilation utilities
│
├── language/             # DSL constructs and operations
│   ├── loops.py          # hl.tile(), hl.grid(), hl.static_range()
│   ├── tile.py           # Tile class (core abstraction)
│   ├── creation_ops.py   # hl.zeros(), hl.ones(), hl.empty()
│   ├── matmul_ops.py     # hl.dot(), matrix multiplication
│   ├── reduce_ops.py     # hl.sum(), hl.max(), reduction operations
│   ├── atomic_ops.py     # hl.atomic_add(), etc.
│   └── ...               # Other operation categories
│
├── _compiler/            # IR transformation and code generation
│   ├── host_function.py         # Host IR: CPU-side control flow
│   ├── device_function.py       # Device kernel metadata
│   ├── device_ir.py             # Device IR with FX graph integration
│   ├── generate_ast.py          # Coordinates AST generation
│   ├── inductor_lowering.py     # FX graph → Triton IR lowering
│   ├── type_propagation.py      # Type inference and symbolic reasoning
│   ├── tile_strategy.py         # Tiling strategies and patterns
│   ├── indexing_strategy.py     # Memory indexing (pointer/block_ptr/TMA)
│   ├── program_id.py            # PID mapping strategies
│   ├── compile_environment.py   # Compilation context management
│   └── ...
│
└── autotuner/            # Configuration search and benchmarking
    ├── base_search.py              # Search algorithm base class
    ├── config_spec.py              # Configuration space specification
    ├── differential_evolution.py   # Differential evolution search
    ├── benchmarking.py             # Performance measurement
    └── ...
```

**Key Files by Line Count:**
- [helion/_compiler/type_propagation.py](../../helion/_compiler/type_propagation.py) (~2375 LOC): Type inference engine
- [helion/_compiler/inductor_lowering.py](../../helion/_compiler/inductor_lowering.py) (~1650 LOC): Torch.Inductor integration
- [helion/autotuner/base_search.py](../../helion/autotuner/base_search.py) (~1500 LOC): Autotuning search
- [helion/_compiler/device_ir.py](../../helion/_compiler/device_ir.py) (~1350 LOC): Device IR with FX graphs
- [helion/_compiler/indexing_strategy.py](../../helion/_compiler/indexing_strategy.py) (~1047 LOC): Memory access patterns
- [helion/runtime/kernel.py](../../helion/runtime/kernel.py) (~1000 LOC): Compilation orchestration

---

## Torch/Torch.compile Integration

**See**: [Detailed Torch Integration Guide](./torch_integration.md)

**Summary:**

Helion **reuses** PyTorch's compilation infrastructure extensively:

- **torch.fx**: Graph representation (FX Graph, Node, GraphModule)
- **torch._inductor**: Operator lowering via `GraphLowering.call_function()`
- **torch._dynamo**: Compilation locks, source tracking, caching utilities
- **Triton codegen**: `TritonOverrides` for operator implementations

**Key Insight**: Helion delegates **all operator semantics** to Inductor, receiving IR nodes (`Pointwise`, `Reduction`) which it then converts to Triton AST using custom tiling strategies.

**What Helion Adds**:
- DSL for explicit tiling (`hl.tile()`, `hl.grid()`)
- Custom tiling strategies and PID mappings
- Extensive autotuning infrastructure
- Memory access pattern optimization (pointer/block_ptr/TMA)

**Integration Flow**:
```
Helion DSL → FX Graph → Inductor Lowering → Helion AST Gen → Triton → GPU
              ↑ reuse      ↑ reuse              ↑ custom
```

For detailed analysis including code references, see [torch_integration.md](./torch_integration.md).

---

## Kernel Generation Pipeline

**See**: [Detailed Kernel Generation Pipeline Guide](./kernel_generation_pipeline.md)

**Summary:**

Helion transforms user code through 8 distinct stages:

1. **Entry Point & Binding** - Specialize and cache based on argument types
2. **Host IR Generation** - Parse Python AST, extract structure
3. **Type Propagation** - Infer types, track symbolic shapes
4. **Device IR Generation** - Build FX graphs using torch.fx
5. **Inductor Lowering** - Lower ops to Pointwise/Reduction IR
6. **AST Generation** - Generate Triton Python code with tile strategies
7. **Triton Compilation** - Triton MLIR → PTX → GPU kernel
8. **Autotuning** - Search config space, benchmark, select best

**Key Heuristics**:
- **Block sizes**: Power-of-2, typically 128, autotuned
- **PID mapping**: Flat, XYZ, L2-grouped, or persistent strategies
- **Indexing**: Pointer arithmetic, block_ptr, or tensor descriptors
- **Reductions**: Block-level, tiled, or looped based on dimension size
- **Memory coalescing**: Contiguous access patterns, aligned loads

For detailed analysis with code references, see [kernel_generation_pipeline.md](./kernel_generation_pipeline.md).

---

## Example Traces

Detailed line-by-line execution traces demonstrating the full compilation pipeline:

### 1. [Add Example (add.py)](./traces/add_trace.md)
**Complexity**: ⭐ Basic
**Features**: Elementwise operations, 2D tiling, simple masking
**Full Trace**: Complete walkthrough from user code to GPU execution

**What you'll learn**:
- Complete compilation pipeline (all 8 stages)
- How `hl.tile()` creates tile dimensions
- PID calculation and index generation
- Memory coalescing and masking
- Grid size calculation

**Code Pattern**:
```python
for tile in hl.tile(out.size()):
    out[tile] = x[tile] + y[tile]
```

---

### 2. [MOE MatMul OGS (moe_matmul_ogs.py)](./traces/moe_matmul_ogs_trace.md)
**Complexity**: ⭐⭐⭐ Advanced
**Features**: Grid iteration, nested tiling, dynamic shapes, conditionals, gather/scatter, matmul reduction

**What you'll learn**:
- **Grid iteration** (`hl.grid(E)`) vs tile iteration
- **Dynamic shapes** (`static_shapes=False`)
- **Device-side conditionals** (`if num_tokens != 0`)
- **Indirect indexing** (gather/scatter patterns)
- **Nested reduction loops** (matmul in tiles)
- **Complex masking** (variable-length sequences)

**Code Pattern**:
```python
for e_idx in hl.grid(E):  # Grid over experts
    if num_tokens != 0:  # Conditional execution
        for tile_t, tile_n in hl.tile([max_T, N]):
            # Indirect indexing
            indices = sorted_to_orig[...]
            acc = hl.zeros(...)
            for tile_k in hl.tile(K):  # Reduction loop
                acc = torch.addmm(acc, A[indices, tile_k], W[...])
            # Masked scatter
            C[indices, tile_n] = torch.where(mask, acc, existing)
```

---

### 3. [FP8 GEMM (fp8_gemm.py)](./traces/fp8_gemm_trace.md)
**Complexity**: ⭐⭐ Intermediate
**Features**: FP8 precision, mixed-precision accumulation, `hl.dot()`, Tensor Cores, static shapes

**What you'll learn**:
- **FP8 tensor handling** (`torch.float8_e4m3fn`)
- **Mixed precision** (FP8 input, FP32 accumulation, FP16 output)
- **`hl.dot()` operation** for hardware-accelerated matmul
- **Static shapes** for optimal Tensor Core utilization
- **Tensor descriptor indexing** (Hopper/Blackwell feature)
- **Config requirements** for FP8 (minimum tile sizes)

**Code Pattern**:
```python
for tile_m, tile_n in hl.tile([m, n]):
    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)  # FP32 accum
    for tile_k in hl.tile(k):
        x_tile = x[tile_m, tile_k]  # FP8
        y_tile = y[tile_k, tile_n]  # FP8
        acc = hl.dot(x_tile, y_tile, acc=acc)  # FP8 → FP32
    out[tile_m, tile_n] = acc.to(torch.float16)  # FP32 → FP16
```

---

### 4. [Blackwell Attention (blackwell_attention.py)](./traces/blackwell_attention_trace.md)
**Complexity**: ⭐⭐⭐⭐ Expert
**Features**: Inline PTX assembly, persistent kernels, warp specialization, Flash Attention, online softmax, tensor descriptors

**What you'll learn**:
- **Inline PTX assembly** (`hl.inline_asm_elementwise`)
- **Persistent kernels** (`pid_type="persistent_interleaved"`)
- **Tensor descriptors** (TMA - Tensor Memory Accelerator)
- **Warp specialization** (different warps, different tasks)
- **Flash Attention algorithm** (memory-efficient attention)
- **Online softmax** (numerically stable softmax with running max/sum)
- **Advanced config options** (data partitioning, register limits)
- **`hl.specialize()`** (compile-time constants)
- **Multiple predefined configs** (targeted autotuning)

**Code Pattern**:
```python
def _mul_f32x2(a, b):
    return hl.inline_asm_elementwise("""
        { .reg .b64 ra, rb, rc;
          mov.b64 ra, { $2, $3 }; mov.b64 rb, { $4, $5 };
          mul.f32x2 rc, ra, rb;  # <-- 2x throughput
          mov.b64 { $0, $1 }, rc; }
        """, "=r,=r,r,r,r,r", [a, b], pack=2)

for tile_m in hl.tile(M, block_size=block_m):
    m_i = -inf; l_i = 1.0  # Online softmax state
    for tile_n in hl.tile(N, block_size=block_n):
        qk = hl.dot(q, k.T) * scale
        # Online softmax update
        m_i_new = max(m_i, max(qk))
        alpha = exp(m_i - m_i_new)
        l_i = l_i * alpha + sum(exp(qk - m_i_new))
        # Update accumulator
        o_acc = o_acc * alpha + hl.dot(exp(qk - m_i_new), v)
        m_i = m_i_new
```

---

### Trace Comparison Matrix

| Feature | add.py | moe_matmul_ogs.py | fp8_gemm.py | blackwell_attention.py |
|---------|--------|-------------------|-------------|------------------------|
| **Complexity** | ⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ |
| **Loop Type** | `hl.tile()` | `hl.grid()` + `hl.tile()` | `hl.tile()` | `hl.tile()` |
| **Shapes** | Static | Dynamic | Static | Static |
| **Precision** | FP16 | FP16 | FP8/FP32/FP16 | FP16 |
| **Operation** | Add | Matmul | Matmul | Attention |
| **Conditionals** | None | Device-side `if` | None | None |
| **Indexing** | Direct | Indirect (gather/scatter) | Direct | Direct |
| **Custom Ops** | None | None | `hl.dot()` | `hl.inline_asm()`, `hl.dot()` |
| **Masking** | Bounds | Multi-level, variable | Bounds | Softmax-specific |
| **Hardware Target** | Generic | Generic | Hopper+ | Blackwell |
| **PID Strategy** | Flat | ForEachProgramID | Flat | Persistent Interleaved |
| **Indexing Mode** | Pointer | Pointer | Tensor Descriptor | Tensor Descriptor |
| **Warp Specialization** | No | No | No | Yes |

---

### Recommended Reading Order

1. **Start with add.py**: Understand the complete pipeline
2. **Then moe_matmul_ogs.py**: See complex control flow and indexing
3. **Next fp8_gemm.py**: Learn mixed precision and custom ops
4. **Finally blackwell_attention.py**: Master advanced optimization techniques

Each trace builds on concepts from previous examples!

---

## Navigation Tips

- Use Ctrl+Click (Cmd+Click on Mac) to follow file links in VS Code
- Line numbers in links will take you to the exact location
- Files are referenced relative to the repository root
