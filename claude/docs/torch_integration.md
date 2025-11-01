# Torch/Torch.compile Integration

This document explains how Helion integrates with PyTorch's compilation infrastructure, specifically `torch.compile`, `torch._dynamo`, and `torch._inductor`.

## Overview

Helion is **not** a standalone compiler - it's a DSL that **extends** and **leverages** PyTorch's existing compilation infrastructure. Think of it as a specialized frontend that plugs into PyTorch's backend.

```
┌─────────────────────────────────────────────────────────────┐
│                     Helion User Code                        │
│              @helion.kernel + hl.tile() DSL                 │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Helion Frontend (Device IR)                    │
│    - Parse Python AST                                       │
│    - Build FX Graph using torch.fx.proxy_tensor             │
│    - Apply custom decompositions                            │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│         Torch.Inductor Lowering (REUSED)                    │
│    - GraphLowering.call_function()                          │
│    - Decompose high-level ops → low-level ops               │
│    - Generate IR nodes (Pointwise, Reduction, etc.)         │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│        Helion Backend (AST Generation)                      │
│    - Convert Inductor IR → Triton AST                       │
│    - Apply tiling strategies                                │
│    - Generate launch parameters                             │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│         Triton Compiler (MLIR → PTX → Kernel)               │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Integration Points

### 1. torch.fx - Graph Representation

**File**: [helion/_compiler/device_ir.py:87-152](../../helion/_compiler/device_ir.py#L87-L152)

Helion uses `torch.fx.Graph` as its primary IR:

```python
def _make_fx(fn: Callable[..., object], *args: object) -> torch.fx.Graph:
    """Create FX graph from Python function with custom proxy handling."""
    with (
        patch.object(proxy_tensor, "get_proxy_slot", _get_proxy_slot),
        patch.object(torch, "matmul", torch_matmul_replacement),
    ):
        return proxy_tensor.make_fx(fn, decomposition_table=select_decomp_table())(
            *args
        ).graph
```

**What Helion Reuses:**
- `torch.fx.proxy_tensor.make_fx()` - FX graph construction from tracing
- `torch.fx.Graph` - Graph representation
- `torch.fx.Node` - Operation nodes

**What Helion Extends:**
- Custom `get_proxy_slot` handling for Tile objects
- Custom decomposition tables
- Metadata propagation for source locations

**Key Files:**
- [device_ir.py:87-152](../../helion/_compiler/device_ir.py#L87-L152) - FX graph creation
- [device_ir.py:78-84](../../helion/_compiler/device_ir.py#L78-L84) - Custom decomposition tables

---

### 2. torch._dynamo - Compilation Infrastructure

**File**: [helion/runtime/kernel.py:24-28](../../helion/runtime/kernel.py#L24-L28)

Helion uses Dynamo's compilation utilities:

```python
from torch._dynamo.source import LocalSource
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._inductor.codecache import PyCodeCache
from torch._inductor.codecache import compiled_fx_graph_hash
```

**What Helion Reuses:**
- `compile_lock` - Thread-safe compilation ([device_ir.py:20](../../helion/_compiler/device_ir.py#L20), [inductor_lowering.py:15](../../helion/_compiler/inductor_lowering.py#L15))
- `PyCodeCache` - Code caching infrastructure ([kernel.py:27](../../helion/runtime/kernel.py#L27))
- Source tracking for debugging ([kernel.py:24-26](../../helion/runtime/kernel.py#L24-L26))

**What Helion Extends:**
- Custom specialization keys for arguments
- Custom caching strategy per configuration
- Autotuning on top of compiled kernels

---

### 3. torch._inductor - Operator Lowering

**File**: [helion/_compiler/inductor_lowering.py](../../helion/_compiler/inductor_lowering.py)

This is the **most critical** integration point. Helion reuses Inductor's entire lowering infrastructure.

#### 3.1 GraphLowering - The Core Bridge

**Lines**: [inductor_lowering.py:89-106](../../helion/_compiler/inductor_lowering.py#L89-L106)

```python
def prepare_graph_lowerings(graph: torch.fx.Graph) -> None:
    with compile_lock:
        graph_lowering = GraphLowering(
            _LazyGraphModule({}, graph),
            shape_env=CompileEnvironment.current().shape_env,
        )

        with V.set_graph_handler(graph_lowering):
            for node in graph.nodes:
                if node.op == "call_function":
                    with node.meta["location"]:
                        prepare_node_lowering(graph_lowering, node)
```

**What happens here:**
1. Create `GraphLowering` instance (Inductor's lowering orchestrator)
2. For each FX node, call `prepare_node_lowering()`
3. This invokes Inductor's `graph_lowering.call_function()` which:
   - Decomposes high-level ops (e.g., `torch.softmax` → elementwise ops)
   - Creates Inductor IR nodes (`Pointwise`, `Reduction`, etc.)
   - Handles broadcasting, type promotion, etc.

#### 3.2 Reusing Inductor's Lowering

**Lines**: [inductor_lowering.py:108-278](../../helion/_compiler/inductor_lowering.py#L108-L278)

```python
def prepare_node_lowering(graph_lowering: GraphLowering, node: Node) -> None:
    # ... create InputBuffer wrappers for arguments ...

    with inductor_config.patch(INDUCTOR_PATCH):
        with node.meta["location"], graph_lowering.set_current_node(node):
            result = graph_lowering.call_function(
                node.target,  # e.g., torch.ops.aten.add
                *converted_args,
            )

    # Extract resulting buffers (Pointwise/Reduction IR)
    for buffer in new_buffers:
        if isinstance(buffer.data, Pointwise):
            node.meta["lowering"] = PointwiseLowering(buffer, input_names)
        elif isinstance(buffer.data, Reduction):
            node.meta["lowering"] = ReductionLowering(buffer, input_names)
```

**Critical Insight**: Helion **delegates** all operator semantics to Inductor:
- Inductor handles: `aten.add`, `aten.mul`, `aten.softmax`, `aten.sum`, etc.
- Helion receives: IR nodes (`Pointwise`, `Reduction`) with computation graphs
- Helion's job: Convert these IR nodes → Triton code

**Inductor IR Types Used:**
- `Pointwise` - Elementwise operations ([inductor_lowering.py:463-555](../../helion/_compiler/inductor_lowering.py#L463-L555))
- `Reduction` - Reduce operations ([inductor_lowering.py:558-733](../../helion/_compiler/inductor_lowering.py#L558-L733))
- `ComputedBuffer` - Intermediate buffers
- `InputBuffer` - Input tensor references
- `TensorBox`, `StorageBox` - Tensor wrappers

#### 3.3 Inductor Configuration

**Lines**: [inductor_lowering.py:79-86](../../helion/_compiler/inductor_lowering.py#L79-L86)

```python
INDUCTOR_PATCH: dict[str, object] = {
    # Allow implicit upcasts to FP32 for elementwise math correctness
    "triton.codegen_upcast_to_fp32": True,
    # Ensure Inductor preserves reductions as Reduction IR
    "split_reductions": False,
    "unroll_reductions_threshold": 1,
}
```

Helion patches Inductor's config to:
- Preserve reductions (don't fuse them into pointwise)
- Control type promotion behavior
- Maintain 1:1 mapping between FX nodes and buffers

---

### 4. Code Generation - Where Helion Takes Over

**File**: [helion/_compiler/inductor_lowering.py:1132-1273](../../helion/_compiler/inductor_lowering.py#L1132-L1273)

After Inductor creates IR nodes, Helion generates Triton AST:

```python
class GenerateASTFromInductor(DefaultHandler):
    """Converts Inductor IR to Triton Python AST."""

    def __init__(self, cg: CodegenInterface, input_name_lookup: dict[str, ast.AST]):
        super().__init__()
        self.parent_handler = TritonOverrides()  # Inductor's Triton codegen
        self.cg = cg
        self.input_name_lookup = input_name_lookup

    def _default(self, name: str, args: tuple, kwargs: dict) -> str:
        # Delegate to Inductor's TritonOverrides
        result_str = _unpack_opsvalue(
            getattr(self.parent_handler, name)(*args, **kwargs)
        )
        return self.cg.lift(expr_from_string(result_str)).id
```

**The Flow:**
1. Inductor IR nodes call methods like `ops.add()`, `ops.mul()`
2. These go to `GenerateASTFromInductor._default()`
3. Which calls `TritonOverrides` (Inductor's Triton codegen)
4. Helion lifts the string result into Python AST
5. AST is inserted into the kernel being generated

**Custom Overrides:**
- `load()` - Map Inductor buffer names to Helion variables ([line 1249](../../helion/_compiler/inductor_lowering.py#L1249))
- `to_dtype()` - Explicit casting ([line 1189](../../helion/_compiler/inductor_lowering.py#L1189))
- `sigmoid()`, `mul()` - FP32 promotion handling ([lines 1214, 1226](../../helion/_compiler/inductor_lowering.py#L1214))

---

## What Helion Reuses vs. Extends

### ✅ Reuses from torch.compile

| Component | What Helion Uses | File Reference |
|-----------|------------------|----------------|
| **torch.fx** | Graph representation, Node, GraphModule | [device_ir.py:22](../../helion/_compiler/device_ir.py#L22) |
| **torch._dynamo** | compile_lock, source tracking, caching | [device_ir.py:20](../../helion/_compiler/device_ir.py#L20) |
| **torch._inductor** | GraphLowering, decomposition, IR types | [inductor_lowering.py:16-35](../../helion/_compiler/inductor_lowering.py#L16-L35) |
| **Triton codegen** | TritonOverrides for op lowering | [inductor_lowering.py:1137](../../helion/_compiler/inductor_lowering.py#L1137) |

### 🔧 Extends/Replaces

| Component | What Helion Adds | File Reference |
|-----------|------------------|----------------|
| **DSL** | Tile abstractions, hl.tile(), hl.grid() | [language/](../../helion/language/) |
| **Tiling strategies** | PID mappings, indexing patterns | [_compiler/tile_strategy.py](../../helion/_compiler/tile_strategy.py) |
| **Autotuning** | Config space search, benchmarking | [autotuner/](../../helion/autotuner/) |
| **Launch params** | Grid sizes, block sizes, warps | [_compiler/generate_ast.py](../../helion/_compiler/generate_ast.py) |
| **Memory access** | Pointer/block_ptr/TMA strategies | [_compiler/indexing_strategy.py](../../helion/_compiler/indexing_strategy.py) |

---

## Independent Components

These parts of Helion are **completely independent** of torch.compile:

1. **Host Function IR** ([_compiler/host_function.py](../../helion/_compiler/host_function.py))
   - Parses user Python code
   - Builds CPU control flow representation
   - Extracts device kernels

2. **Type Propagation** ([_compiler/type_propagation.py](../../helion/_compiler/type_propagation.py))
   - Shape inference with symbolic shapes
   - Type inference for tiles
   - Tile dimension tracking

3. **Autotuner** ([autotuner/](../../helion/autotuner/))
   - Configuration space definition
   - Search algorithms (differential evolution)
   - Benchmarking and selection

4. **AST Generation** ([_compiler/generate_ast.py](../../helion/_compiler/generate_ast.py))
   - Final Triton Python code generation
   - Loop generation, masking
   - Launch parameter calculation

---

## Comparison: torch.compile vs. Helion

| Aspect | torch.compile (Inductor) | Helion |
|--------|--------------------------|--------|
| **Input** | Eager PyTorch models | Explicitly tiled code |
| **Graph capture** | Automatic (Dynamo tracing) | Manual (FX graph from DSL) |
| **Lowering** | Inductor decompositions | **Reuses Inductor** |
| **Tiling** | Automatic (heuristics) | **Manual (user-specified)** |
| **Autotuning** | Limited (some ops) | **Extensive (configs)** |
| **Triton codegen** | Template-based | **Strategy-based** |
| **Target** | General models | **High-perf kernels** |

**Key Difference**:
- torch.compile: "Write PyTorch, get fast code"
- Helion: "Write explicit tiling, get **optimal** code"

---

## Code Flow Example: `aten.add`

Let's trace a simple `x + y` operation through the integration:

### 1. User Code
```python
@helion.kernel
def add_kernel(x, y, out):
    a = hl.tile(x, [128])
    b = hl.tile(y, [128])
    c = a + b  # <- This becomes aten.add
    hl.store(out, c)
```

### 2. FX Graph Creation
[device_ir.py:_make_fx()](../../helion/_compiler/device_ir.py#L87-L152)
```python
# FX graph nodes:
# %a = call_function[_tile](x, [128])
# %b = call_function[_tile](y, [128])
# %c = call_function[torch.ops.aten.add](%a, %b)  # <- Tracing captures this
```

### 3. Inductor Lowering
[inductor_lowering.py:prepare_node_lowering()](../../helion/_compiler/inductor_lowering.py#L108-L278)
```python
# For the aten.add node:
result = graph_lowering.call_function(
    torch.ops.aten.add,
    TensorBox(a),  # Wrapped in Inductor types
    TensorBox(b),
)
# Inductor returns: ComputedBuffer(Pointwise(inner_fn=lambda i: a[i] + b[i]))
```

### 4. Helion AST Generation
[inductor_lowering.py:PointwiseLowering.codegen()](../../helion/_compiler/inductor_lowering.py#L464-L472)
```python
# Helion evaluates Inductor's inner_fn:
indices = [sympy.Symbol("i0")]
output_name = buffer.data.inner_fn(indices)  # Returns "add_0"

# This triggers GenerateASTFromInductor.add():
result = TritonOverrides().add(a_name, b_name)  # "a + b"
return expr_from_string(result)  # ast.BinOp(left=a, op=Add, right=b)
```

### 5. Final Triton Code
```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    c = a + b  # <- From Inductor's decomposition
    tl.store(out_ptr + offs, c, mask=mask)
```

---

## Summary

**Helion's Philosophy:**
- **Don't reinvent the wheel**: Reuse PyTorch's battle-tested operator lowering
- **Focus on what matters**: Tiling strategies, autotuning, memory access patterns
- **Best of both worlds**: PyTorch semantics + manual optimization

**Integration Strategy:**
```
User DSL → FX Graph → Inductor Lowering → Helion Codegen → Triton → GPU
            ↑                ↑                    ↑
         Reuse          Reuse              Custom
```

This design allows Helion to:
1. Support all PyTorch operations automatically
2. Maintain numerical correctness with PyTorch
3. Focus on performance-critical kernel generation
