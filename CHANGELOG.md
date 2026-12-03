# Changelog

All notable changes to `@specs-feup/onnx-flow` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-03

### Added
- **Hardware-Oriented Multi-Level Lowering Foundations**:
  - Added `LoopSemanticMeta` structured metadata on lowered `Loop` nodes (granularity, AGU pointer descriptors, carried state descriptors, parallel/reduction axes).
  - Added `SpecializeShapesPass` for symbolic/dynamic dimension specialization.
  - Added `LayoutLegalizationPass` (`NHWC` / `NCHW` layout legalization with automatic `Transpose` insertion and elimination).
  - Added `VectorLoopLoweringPass` (SIMD vector loop lowering with diamond elementwise fusion) and `MatrixTileLoweringPass` (2D/3D matrix-tile micro-kernel lowering with `targetProfile` and `schedule` integration).
- **ISA-Guided Recipe Selection**:
  - Added `computeTargetLoweringDepths()`, `selectBestRecipeForTarget()`, `isOpTypeNativeForTarget()`, and `RecipeSelectionStrategy` (`"isa-guided" | "priority"`, defaulting to `"isa-guided"` when a `TargetProfile` is active) wired across `TargetProfile`, `DecompositionOptions`, `CanonicalizationPass`, `LoopChainFinder`, `LoopLoweringPass`, `PostLoopLoweringPass`, `OnnxGraphTransformer`, and CLI options.
  - Registered `LowerTanhDivRecipe` and `LowerSqrtRecipe` in `createDefaultCanonicalizationRecipes()` so ISA-guided selection can choose shallower native decompositions (e.g., `Sinh`/`Cosh`/`Div` vs `Sigmoid`).
- **Localized Opportunity Discovery & Reversible Selective/Cascade Undo**:
  - Added `DiscoverableGraphPass` (`isDiscoverableGraphPass()`) and enriched `TransformationOpportunity` with optional provenance metadata (`passName`, `sourceNodeIds`, `sourceOpTypes`, `scopeTag`, `targetGraph`).
  - Implemented non-mutating `findOpportunities(graph)` on `CanonicalizationPass` (with `{ allMatchingRecipes?: boolean }`, ordered by active `recipeSelection`), `ConvBnFoldingPass`, `LoopLoweringPass`, `LoopTilingPass`, `VectorLoopLoweringPass`, and `MatrixTileLoweringPass`.
  - Added precise conflict detection on `MutationPatch` (distinguishing read-only fan-out inputs and ephemeral net-zero scratch nodes), nested-region undo/redo/selective-undo targeting, and transitive cascade rollback (`getDependentSteps()`, `undoStepCascade()`, `undoNodeCascade()`) on `HistoryManager`.
- **External Tooling APIs**:
  - Exported `OpRegistry.getAllLatestSchemas()` for downstream visualizers and editors.

### Deprecated
- Deprecated the embedded `src/explorer/` server/session modules and the `--interactive` CLI flag in favor of the standalone `@specs-feup/onnx-flow-explorer` package.

### Fixed
- Fixed 55 canonicalization recipes calling `node.remove()` directly instead of `builder.removeNode(...)`, restoring full reversibility under `HistoryManager`.
- Fixed `restoreSnapshot()` and `UpdateNodeInputsAction` in `GraphActions.ts` to re-wrap restored `OperationNode` inputs as typed `TensorNode` / `ConstantNode` / `RegionArgumentNode` instances rather than raw `BaseNode.Class` wrappers.
- Fixed `PostLoopLoweringPass` to respect `targetProfile` for `Expand` and `Pad`, and fixed CSE graph-output reuse and early-exit `Loop` shape inference.

## [1.1.3] - 2026-11-30

### Fixed
- Updated streaming JSON writer `safeWriteJson()` in `src/onnx/utils/Debug.ts` to serialize `Buffer` / `Uint8Array` payloads as standard `{"type":"Buffer","data":[...]}` objects, fixing JSON-file round-trip `json2onnx` export in the CLI and integration tests.

## [1.1.2] - 2026-11-30

### Added
- **Quantized & Dynamic Lowering Coverage (165 Recipes)**:
  - Added `LowerQLinearAddRecipe` (`com.microsoft::QLinearAdd`) and `QLinearAdd` schema registration.
  - Added dynamic `SAME_UPPER` / `SAME_LOWER` padding support to `LowerConvRecipe` and full dynamic batch/channel/spatial support to `LowerConvNDRecipe`.
  - Added exact signed scalar `INT64`/`INT32` `Div` and `Mod` (`fmod=0` and `fmod=1`) binary long-division lowering (`ScalarIntDivMod`) in `PostLoopLoweringPass`, plus 1D integer `ReduceProd` unrolling (`len 1..8`) and dynamic-`k` support in `LowerScatterNDRecipe`.
  - Added `ZooRegressions` unit test suite (14 tests) covering real-world ONNX Model Zoo architectures across 7 ML families.

### Changed
- **Large-Model Memory & Compile-Time Optimizations**:
  - Switched large static accumulator carry buffers (`> 256` elements) in `LoopBuilder.createAccumulatorCarry()` from literal zero-filled `ConstantNode` arrays to native `ConstantOfShape`, eliminating hundreds of MB of dead zero tensors on large CNNs.
  - Preserved `rawData` as zero-copy Node `Buffer`s in `OnnxGraphExporter.sanitizeTensor()` and skipped `ArrayBuffer.isView` / primitive arrays in `JsonToOnnx` (`fixBuffers` & `coerceNumericFields`), eliminating multi-GB export OOMs.
  - Added `OnnxGraph.topologyAddVersion`, cached `SubgraphMeta`, `WeakMap` patch lookup in `HistoryManager`, `GraphQueries` producer maps, BFS pruning in `LoopChainFinder`, and batched node removal in `DCE`, `ConstantFolding`, `ShapeOptimization`, `AlgebraicSimplification`, `CSE`, and `LoopChainLowerer`.
  - Lowered zero-fill `Expand` carry allocations before post-loop canonicalization, optimized dynamic-batch 1×1 `Conv → MatMul` reshapes, removed redundant `Expand` ops in `LowerQuantizeLinear`/`LowerDequantizeLinear`, and elided inference-mode `Dropout`.

### Fixed
- Fixed numeric tensor ID collisions, `AttributeType.STRING` UTF-8 decoding, `AttributeType.TENSOR` export, protobuf string `TensorProto.dims`/`dataType` normalization, and custom node `domain` + non-default `opsetImport` preservation in `OnnxGraphLoader` / `OnnxGraphExporter`.
- Upgraded `LowerErfRecipe` to range-clamped Abramowitz & Stegun 7.1.26 (eliminating extreme-input polynomial divergence).
- Fixed `LowerSliceRecipe` negative `axes` / dynamic bounds handling and `Slice.inferShape` dynamic bounds + negative step clamping.
- Fixed `PostLoopLoweringPass` recursion into `If` branches and added unique monotonic scope prefixes to prevent nested-region tensor name collisions in `TopoSort`.

## [1.1.1] - 2026-11-29

### Fixed
- Included compiled `out/examples/` in the published npm package `files` list so `OnnxGraphTransformer`'s `TransformForCgra` import resolves cleanly when installed from npm.

## [1.1.0] - 2026-11-28

### Added
- **Target Profiles & Recipe Policies**:
  - Added `TargetProfile`, `BUILTIN_TARGET_PROFILES` (`scalar-cgra`, `vector-dsp`), `resolveTargetProfile()`, `isOpNativeForCanonicalization()`, and `isOpNativeForLoopLowering()`, including dtype-aware nativity via `nativeOpDataTypes` and custom `isNativeOp` predicates.
  - Added `RecipeFilterOptions` (`exactOnly`, `allowedRecipes`, `disabledRecipes`, `predicate`).
  - Added CLI flags `--targetProfile` (`--tp`), `--exactOnly`, `--disableRecipe`, and granular `--opt*` pass toggles.
- **Opset 28 / IR 14 Support & Full Recipe Coverage**:
  - Upgraded schema registry, protobuf definitions, shape inference, and table-driven `OnnxOpsetAdapter` to ONNX IR 14 / Opset 28 (decentralized per-graph opset & IR versions).
  - Expanded canonicalization and loop-lowering library to 164 recipes (including Opset 21–28 `Attention`, `RMSNormalization`, `RotaryEmbedding`, `Swish`, `TensorScatter`, standalone loop recipes for `Softmax`, `LogSoftmax`, `LayerNormalization`, `RMSNormalization`, `Det`, `TopK`, dynamic-shape reductions/pooling/conv/resize/concat, and multi-output `Loop` lowering).
- **Composable Schedules & Loop Codegen**:
  - Added `Schedule` API with presets (`flat-loops`, `sfu-loops`, `cgra-tiled`) and per-op transforms (`useRecipe`, `stopAt`, `split`, `reorder`, `unroll`, `computeAt`, `cacheRead`).
  - Added `IndexingMode.Pointer` (AGU stepped pointer arithmetic eliminating integer `Div`/`Mod`) alongside `IndexingMode.Radix`, loop tiling (`LoopTilingPass`), `fuseMultiOutput`, recursive loop lowering (`recurse`), and optional `useScanOutputs`.
- **High-Level Optimization Passes & PassManager Control**:
  - Added `ConvBnFoldingPass`, `ConstantFoldingPass` (including constant `Range`), `AlgebraicSimplificationPass`, `CommonSubexpressionEliminationPass`, `ShapeOptimizationPass`, and post-region `DeadCodeEliminationPass`.
  - Added granular `OptimizationOptions` (with opt-in `trackHistory` defaulting to `false` on cleanup passes), `FixedPointPassGroup`, `PassManager` editing helpers (`insertPassBefore`, `insertPassAfter`, `removePass`, `replacePass`), `OnnxGraphTransformer.buildPassManager()`, and `applyWithReport()` (`TransformationReport`).
- **Per-Node History & Dependency-Checked Selective Undo**:
  - Extended `HistoryManager` with per-node transformation provenance (`getNodeLineage()`, `getSourceNodes()`), node metadata history helpers, dependency-checked out-of-order rollback (`canUndoNode()`, `undoNode()`), and reversible `ConvBnFoldingPass`.
- **N-Way Graph Partitioning**:
  - Added `GraphPartitioner`, `PartitionedGraph`, and `PartitionStrategy` (`AncestorSplitStrategy`) supporting N-way partitioning, constant replication, nested region cloning, and boundary tensor promotion.
- **Public I/O, Metrics & Upgraded DOT Formatting**:
  - Exported `loadOnnxFile`, `exportGraphToOnnx`, `exportGraphToOnnxBuffer`, `encodeRawOnnxToBuffer`, `collectGraphMetrics`, `BaseOnnxDotFormatter`, `OnnxDotFormatter` (`OnnxDotFormatterOptions`), and `CgraDotFormatter` in the public API.
  - Upgraded `OnnxDotFormatter` with pastel default styling, recursive styling propagation into nested `Loop`/`If` regions, direct port-to-port `Loop`/`If` wiring (zero stub nodes, explicit `carry[k]`/`scan[j]` labels), cross-scope `RegionArgumentNode` capture edges, and optional `showCarryBackEdges` (default `false`).

### Changed
- Reorganized `src/` into clean modular directories (`src/io/`, `src/cli/`, `src/explorer/`, `src/onnx/{ir,schema,frontend,dot,partitioning,validation,transformation,utils}`).
- Silenced noisy default library console logs and standardized Vitest unit + ONNX Runtime integration test suites with GitHub Actions CI.
- Enabled `optimize: true` by default in `DecompositionOptions`.

### Fixed
- Fixed `GraphPartitioner.wireTensorInputEdge()` to wire `ConstantNode` and `RegionArgumentNode` edges in partitioned and cloned graphs.
- Fixed `OnnxGraph.getEdge()` comparing node wrapper object identity instead of `edge.target.id === targetId`, updated `GraphBuilder.createOp()` to modify output edges in place (preserving positional output order), and synced outgoing tensor edge shapes in `inferNodeShape()`.
- Fixed convex fusion cluster checks under `fuseMultiOutput`, `0D` `Reshape` shape inference, `LowerConvRecipe.producedOps`, `LowerMin`/`LowerMax` `BOOL` comparison dtype, nested-region capture replacement, and `Range` leaks inside nested regions.

## [1.0.7] - 2026-09-09

- Previous npm release prior to the multi-level lowering, Opset 28, Schedule, TargetProfile, Optimization, History, and Partitioning upgrades.
