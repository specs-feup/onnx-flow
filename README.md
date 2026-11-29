# @specs-feup/onnx-flow

**A closed-world, ONNX-to-ONNX multi-level compiler for target-aware canonicalization, explicit loop lowering, graph optimization, and partitioning.**

`@specs-feup/onnx-flow` transforms high-level ONNX neural network models (up to **IR 14 / Opset 28**) into progressively lower-level, executable ONNX representations—all the way down to `0D` scalar primitives inside explicit ONNX `Loop` nests with AGU pointer indexing. Because every intermediate state remains valid ONNX, models can be verified numerically with ONNX Runtime and inspected in Netron or Graphviz DOT at any stage of the pipeline.

---

## Key Features

* **Target-Parameterized Multi-Level Lowering (`TargetProfile`)**: Declare native scalar primitives (`nativePrimitives`), native tensor ops (`nativeTensorOps`), dtype-specific nativity (`nativeOpDataTypes`, e.g., native `INT8 MatMul` with lowered `FP32 MatMul`), and target defaults—including built-in `"scalar-cgra"` and `"vector-dsp"` profiles.
* **164 Canonicalization & Loop-Lowering Recipes**: Covers modern vision, sequence, and transformer operators (including Opset 21–28 `Attention`, `RMSNormalization`, `RotaryEmbedding`, `Swish`, `TensorScatter`, plus `Conv`, `Softmax`, `LayerNormalization`, `GRU`, `LSTM`, `TopK`, `Resize`, etc.) with `RecipeFilterOptions` (`exactOnly`, `allowedRecipes`, `disabledRecipes`, custom `predicate`).
* **Explicit Loop Lowering, Fusion & AGU Indexing**: Lowers tensor chains into fused single- or multi-output ONNX `Loop` nests (`fuse`, `fuseMultiOutput`, `coalesce`, `recurse`), supporting **Pointer (AGU)** stepped addressing (zero `Div`/`Mod`), **Radix** index decoding, optional `useScanOutputs`, and loop strip-mining/tiling (`tileSize`).
* **Composable Schedules (`Schedule`)**: Fine-grained per-op control via `Schedule.preset("flat-loops" | "sfu-loops" | "cgra-tiled")`, `useRecipe()`, `stopAt()`, `split()`, `reorder()`, `unroll()`, `computeAt()`, and `cacheRead()`.
* **High-Level Optimization Suite**: Granular `OptimizationOptions` controlling `ConvBnFoldingPass`, `DeadCodeEliminationPass`, `ConstantFoldingPass`, `AlgebraicSimplificationPass`, `CommonSubexpressionEliminationPass`, and `ShapeOptimizationPass`, plus inspectable/editable `PassManager` pipelines (`buildPassManager()`, `FixedPointPassGroup`) and per-pass telemetry (`applyWithReport()`).
* **Per-Node History & Selective Undo (`HistoryManager`)**: Tracks global and per-node transformation history (`getNodeLineage()`, `getSourceNodes()`) with dependency-checked out-of-order rollback (`canUndoNode()`, `undoNode()`), plus opt-in `trackHistory` on cleanup passes.
* **N-Way Graph Partitioning (`GraphPartitioner`)**: Splits graphs into self-contained, exportable subgraphs (e.g., `AncestorSplitStrategy` or custom `PartitionAssignment`), automatically cloning shared constants and promoting boundary tensors.
* **ONNX IR Visualization (`OnnxDotFormatter` & `CgraDotFormatter`)**: Port-to-port Graphviz DOT export for nested `Loop`/`If` subgraphs and cross-scope `RegionArgumentNode` captures (with optional `showCarryBackEdges`), plus STRELA CGRA DOT export and an interactive REST Explorer server.

---

## Installation

```bash
npm install @specs-feup/onnx-flow
```

Requires **Node.js >= 20**.

---

## Programmatic API Quickstart

### 1. Target-Aware Compilation with Telemetry & Metrics

```ts
import {
    loadOnnxFile,
    exportGraphToOnnx,
    OnnxGraphTransformer,
    OnnxDotFormatter,
    Schedule,
    collectGraphMetrics,
} from "@specs-feup/onnx-flow";

const graph = await loadOnnxFile("model.onnx");

const report = new OnnxGraphTransformer({
    targetProfile: "vector-dsp", // or "scalar-cgra", or a custom TargetProfile
    schedule: Schedule.preset("sfu-loops"),
    optimize: true,
    recipeFilter: { exactOnly: false },
}).applyWithReport(graph);

console.log("Compile time (ms):", report.totalDurationMs.toFixed(1));
console.log("Metrics:", collectGraphMetrics(graph));

await exportGraphToOnnx(graph, "model_lowered.onnx");
const dot = graph.toString(new OnnxDotFormatter({ showCarryBackEdges: false }));
```

### 2. Custom `TargetProfile`, Granular Optimizations & Pipeline Editing

```ts
import {
    DataType,
    OnnxGraphTransformer,
    FixedPointPassGroup,
    DeadCodeEliminationPass,
    ConstantFoldingPass,
    type TargetProfile,
} from "@specs-feup/onnx-flow";

const int8Npu: TargetProfile = {
    name: "int8-npu",
    description: "Native INT8 MatMul with scalar fallback for FP32",
    nativePrimitives: new Set(["MatMul", "Add", "Mul", "Cast", "Loop", "Gather", "ScatterElements", "Reshape", "Constant"]),
    nativeTensorOps: new Set(["MatMul"]),
    nativeOpDataTypes: { MatMul: new Set([DataType.INT8, DataType.UINT8]) },
};

const transformer = new OnnxGraphTransformer({
    targetProfile: int8Npu,
    optimize: { convBnFolding: true, dce: true, cse: true, trackHistory: false },
});

// Inspect or customize the PassManager before running
const pm = transformer.buildPassManager();
pm.insertPassBefore(
    "InferShapes",
    new FixedPointPassGroup("ExtraCleanup", [new DeadCodeEliminationPass(), new ConstantFoldingPass()], 4),
);
const runReport = pm.runWithReport(graph);
```

### 3. Per-Node History, Selective Undo & Graph Partitioning

```ts
import {
    GraphPartitioner,
    AncestorSplitStrategy,
    OnnxGraphTransformer,
} from "@specs-feup/onnx-flow";

// Query per-node history and attempt safe selective rollback
const report = new OnnxGraphTransformer({ targetProfile: "scalar-cgra" }).applyWithReport(graph);
const check = report.history.canUndoNode("my_relu_id");
if (check.canUndo) {
    report.history.undoNode("my_relu_id");
}

// Partition a graph into self-contained head/tail ONNX subgraphs
const partitioned = new GraphPartitioner().partition(graph, new AncestorSplitStrategy("split_op_id"));
partitioned.inferAllShapes();
// partitioned.head, partitioned.tail, partitioned.getBoundaryTensors()
```

---

## CLI Usage

```bash
onnx-flow <input_file> [options]
```

Supports both binary `.onnx` models and `.json` ONNX exports.

### Partitioning Options
*Overrides transformation options to preserve split-point node IDs.*
* `--partition, --pt <nodeId | OpType Instance>`: Split the graph into `head` and `tail` partitions at a specific node (e.g., `--pt 12` or `--pt MatMul 2`).

### Target & Transformation Options
* `--targetProfile, --tp <scalar-cgra|vector-dsp>`: Apply a built-in hardware primitive profile.
* `--exactOnly`: Forbid approximation recipes (only exact decompositions may run).
* `--disableRecipe <name...>`: Disable one or more specific recipes by name.
* `--can, --canonicalize`: Enable algebraic canonicalization (default: `true`; use `--no-canonicalize` to disable).
* `--ll, --loopLowering`: Enable explicit `Loop` lowering (default: `true`; use `--no-loop-lowering` to disable).
* `-f, --fuse`: Fuse compatible ops into shared `Loop` nests (default: `true`).
* `-c, --coalesce`: Use coalesced scalar MAC for `MatMul` inside `Loop` bodies (default: `true`).
* `-r, --recurse`: Recursively lower tensor and `0D` scalar ops inside generated `Loop` bodies (default: `false`; enabled automatically by `scalar-cgra` / `vector-dsp`).
* `-im, --indexingMode <pointer|radix>`: Loop addressing mode—`pointer` (AGU stepped counters, zero `Div`/`Mod`, default) or `radix` (`Div`/`Mod` coordinate decoding).
* `--useScanOutputs`: Emit ONNX `Loop` `scan_outputs` instead of carry-tensor `ScatterElements` where valid.
* `-ts, --tileSize <number>`: Strip-mining tile factor for `Loop`s (disabled when `<= 1`).
* `--opt, --optimize` / `--no-optimize` / `--noOptimize`: Toggle all optimization passes (default: `true`).
* Granular pass toggles: `--optConvBnFolding`, `--optDce`, `--optConstantFolding`, `--optAlgebraicSimplification`, `--optCse`, `--optShapeOptimization`, `--optTrackHistory` (all support `--no-...` negation).
* `--targetOpset <number>`: Target ONNX opset version for schema resolution & export (up to `28`).
* `--irVersion <number>`: Explicit ONNX IR version for export (up to `14`).
* `--dgc, --decomposeForCgra`: Apply legacy CGRA-specific decomposition mode.
* `--nl, --noLowLevel`: Skip all low-level transformations.

### Output, Visualization & Verification Options
* `-o, --output <path>`: Write the resulting graph (`.json` or `.dot`) to a file.
* `--fm, --format <json|dot>`: Output format alongside reconverted `.onnx` (default: `json`).
* `--fmtr, --formatter <default|cgra>`: DOT formatter (`OnnxDotFormatter` or `CgraDotFormatter`).
* `--vz, --visualization <0|1|2>`: `0` = none, `1` = Graphviz Online link, `2` = local Graphviz server.
* `-i, --interactive`: Launch the interactive Explorer REST server.
* `--nr, --noReconversion`: Skip exporting reconverted `.onnx`/`.json` files.
* `--val, --validate`: Run structural graph validation (default: `true`; use `--no-validate` to skip).
* `--qe, --checkEquivalence`: Run ONNX Runtime numerical equivalence verification when test inputs are available.
* `-v, --verbosity <0|1|2>`: Logging verbosity (`0` = silent, `1` = normal, `2` = verbose).
* `--version`, `-h, --help`: Print package version or CLI help.

---

## Companion Showcase & Coverage Observatory

See **[onnx-flow-atlas](https://github.com/specs-feup/onnx-flow-atlas)** for auto-generated operator lowering trees (139 decomposable operators), before/after ONNX IR SVGs, Netron `.onnx` downloads, ONNX Runtime equivalence benchmarks, emergent abstraction hierarchy maps, and the interactive zero-server Atlas Web Observatory.

---

## Development & Testing

```bash
npm run typecheck         # TypeScript strict type checking
npm run lint:check        # ESLint + Prettier checks
npm run build             # Compile to out/ and copy onnx.proto
npm run test:unit         # Fast unit test suite (Vitest)
npm run test:integration  # End-to-end ONNX Runtime equivalence tests
npm run test:all          # Full unit + integration test suite
```

---

## License

Licensed under the **Apache 2.0 License**.
