import type Graph from "@specs-feup/flow/graph/Graph";
import type OnnxGraph from "../ir/OnnxGraph.js";
import { initializeSchemaRegistry } from "../schema/index.js";
import { PassManager, type PassManagerRunReport } from "./PassManager.js";
import type { GraphPass } from "./GraphPass.js";
import { CanonicalizationPass } from "./canonicalization/CanonicalizationPass.js";
import { InferShapesPass } from "./InferShapesPass.js";
import { LoopLoweringPass } from "./loop-lowering/LoopLoweringPass.js";
import { LoopTilingPass } from "./loop-lowering/LoopTilingPass.js";
import { MatrixTileLoweringPass } from "./loop-lowering/MatrixTileLoweringPass.js";
import { PostLoopLoweringPass } from "./loop-lowering/PostLoopLoweringPass.js";
import { VectorLoopLoweringPass } from "./loop-lowering/VectorLoopLoweringPass.js";
import transformForCgra from "../../../examples/cgra-decomposition-example/TransformForCgra.js";
import { HistoryManager } from "./tracking/HistoryManager.js";
import type {
    DecompositionOptions,
    IndexingMode,
    RecipeFilterOptions,
    ResolvedOptimizationOptions,
} from "../../DecompositionOptions.js";
import {
    defaultDecompositionOptions,
    resolveOptimizationOptions,
} from "../../DecompositionOptions.js";
import { ShapeOptimizationPass } from "./optimization/ShapeOptimizationPass.js";
import { DeadCodeEliminationPass } from "./optimization/DeadCodeEliminationPass.js";
import { ConstantFoldingPass } from "./optimization/ConstantFoldingPass.js";
import { AlgebraicSimplificationPass } from "./optimization/AlgebraicSimplificationPass.js";
import { CommonSubexpressionEliminationPass } from "./optimization/CommonSubexpressionEliminationPass.js";
import { ConvBnFoldingPass } from "./optimization/ConvBnFoldingPass.js";
import { LayoutLegalizationPass } from "./optimization/LayoutLegalizationPass.js";
import {
    SpecializeShapesPass,
    type ShapeSpecializationOptions,
} from "./optimization/SpecializeShapesPass.js";
import { resolveScheduleConfig, type ScheduleConfig } from "./schedule/Schedule.js";
import { CacheReadPass } from "./schedule/CacheReadPass.js";
import { ScheduleLoopTransformsPass } from "./schedule/ScheduleLoopTransformsPass.js";
import {
    resolveTargetProfile,
    type PreferredLayout,
    type RecipeSelectionStrategy,
    type TargetProfile,
} from "./TargetProfile.js";

/** Thin pass wrapper around the standalone CGRA decomposition example. */
class CgraDecompositionPass implements GraphPass {
    public readonly name = "TransformForCgraExample";

    public run(graph: OnnxGraph.Class): boolean {
        transformForCgra(graph);
        return false;
    }
}

/**
 * Structured result returned by `OnnxGraphTransformer.applyWithReport`, exposing the
 * transformed graph, full transformation history, per-pass execution telemetry, and
 * resolved target/optimization configuration.
 */
export interface TransformationReport {
    readonly graph: OnnxGraph.Class;
    readonly history: HistoryManager;
    readonly passReport: PassManagerRunReport;
    readonly targetProfile?: TargetProfile;
    readonly optimizationOptions: ResolvedOptimizationOptions;
}

/**
 * Top-level compilation pipeline driving an `OnnxGraph` through:
 * 1. Optional schedule `cacheRead` staging, pre-canonicalization `ConvBnFoldingPass`,
 *    and **Canonicalization** (macro-op decomposition, respecting `targetProfile.nativePrimitives`)
 * 2. **Loop Lowering & Fusion** (respecting `targetProfile.nativeTensorOps`), optional
 *    recursive post-loop lowering, and **Loop Tiling / Schedule transforms**
 * 3. **Optimization & Cleanup** (granular `OptimizationOptions` + final `InferShapesPass`)
 */
export default class OnnxGraphTransformer implements Graph.Transformation<
    OnnxGraph.Class,
    OnnxGraph.Class
> {
    private canonicalize: boolean;
    private fuse: boolean;
    private recurse: boolean;
    private coalesce: boolean;
    private loopLowering: boolean;
    private optimizationOptions: ResolvedOptimizationOptions;
    private decomposeForCgra: boolean;
    private indexingMode: IndexingMode;
    private tileSize?: number | undefined;
    private targetOpset?: number | undefined;
    private irVersion?: number | undefined;
    private useScanOutputs: boolean;
    private fuseMultiOutput: boolean;
    private scheduleConfig?: ScheduleConfig | undefined;
    private targetProfile?: TargetProfile | undefined;
    private recipeFilter?: RecipeFilterOptions | undefined;
    private recipeSelection?: RecipeSelectionStrategy | undefined;
    private specializeShapes?: ShapeSpecializationOptions | undefined;
    private vectorWidth?: number | undefined;
    private matrixTile?: readonly [number, number, number] | undefined;
    private preferredLayout?: PreferredLayout | undefined;

    constructor(options: Partial<DecompositionOptions> = {}) {
        this.targetProfile = resolveTargetProfile(options.targetProfile);
        const merged: Partial<DecompositionOptions> = {
            ...(this.targetProfile?.defaultOptions ?? {}),
            ...options,
        };

        this.canonicalize = merged.canonicalize ?? defaultDecompositionOptions.canonicalize;
        this.fuse = merged.fuse ?? defaultDecompositionOptions.fuse;
        this.recurse = merged.recurse ?? defaultDecompositionOptions.recurse;
        this.coalesce = merged.coalesce ?? defaultDecompositionOptions.coalesce;
        this.loopLowering = merged.loopLowering ?? defaultDecompositionOptions.loopLowering;
        this.optimizationOptions = resolveOptimizationOptions(
            merged.optimize ?? defaultDecompositionOptions.optimize,
        );
        this.decomposeForCgra =
            merged.decomposeForCgra ?? defaultDecompositionOptions.decomposeForCgra;
        this.indexingMode = merged.indexingMode ?? defaultDecompositionOptions.indexingMode;
        this.tileSize = merged.tileSize ?? defaultDecompositionOptions.tileSize;
        this.targetOpset = merged.targetOpset;
        this.irVersion = merged.irVersion;
        this.useScanOutputs =
            merged.useScanOutputs ?? defaultDecompositionOptions.useScanOutputs ?? false;
        this.fuseMultiOutput =
            merged.fuseMultiOutput ?? defaultDecompositionOptions.fuseMultiOutput ?? false;
        this.scheduleConfig = resolveScheduleConfig(merged.schedule);
        this.recipeFilter = merged.recipeFilter;
        this.recipeSelection = merged.recipeSelection ?? this.targetProfile?.recipeSelection;
        this.specializeShapes = merged.specializeShapes;
        this.vectorWidth = merged.vectorWidth ?? this.targetProfile?.vectorWidth;
        this.matrixTile = merged.matrixTile ?? this.targetProfile?.matrixTile;
        this.preferredLayout = merged.preferredLayout ?? this.targetProfile?.preferredLayout;
    }

    /** Returns the resolved `TargetProfile`, if one was configured. */
    public getTargetProfile(): TargetProfile | undefined {
        return this.targetProfile;
    }

    /** Returns the resolved granular optimization settings. */
    public getOptimizationOptions(): ResolvedOptimizationOptions {
        return this.optimizationOptions;
    }

    private addCleanupOptimizationPasses(pm: PassManager, includeShapeOpt: boolean): void {
        const opt = this.optimizationOptions;
        if (opt.dce) {
            pm.addPass(new DeadCodeEliminationPass(opt.trackHistory));
        }
        if (includeShapeOpt && opt.shapeOptimization) {
            pm.addPass(new ShapeOptimizationPass(opt.trackHistory));
        }
        if (opt.constantFolding) {
            pm.addPass(new ConstantFoldingPass(opt.maxConstantFoldElements, opt.trackHistory));
        }
        if (opt.algebraicSimplification) {
            pm.addPass(new AlgebraicSimplificationPass(opt.maxZeroFillElements, opt.trackHistory));
        }
        if (opt.cse) {
            pm.addPass(new CommonSubexpressionEliminationPass(opt.trackHistory));
        }
        const ranSimplifiers =
            (includeShapeOpt && opt.shapeOptimization) ||
            opt.constantFolding ||
            opt.algebraicSimplification ||
            opt.cse;
        if (opt.dce && ranSimplifiers) {
            pm.addPass(new DeadCodeEliminationPass(opt.trackHistory));
        }
    }

    /**
     * Constructs and returns the ordered `PassManager` corresponding to this transformer's
     * configuration. Callers can inspect, insert, remove, or replace passes before calling
     * `pm.run(graph)` or `pm.runWithReport(graph)`.
     */
    public buildPassManager(): PassManager {
        const pm = new PassManager();

        // Phase 0: Standalone CGRA decomposition example (mutually exclusive with standard pipeline)
        if (this.decomposeForCgra) {
            pm.addPass(new CgraDecompositionPass());
            return pm;
        }

        const scheduleCfg = this.scheduleConfig;
        const targetProfile = this.targetProfile;
        const recipeFilter = this.recipeFilter;
        const recipeSelection = this.recipeSelection;

        // Pre-Phase 0: Optional static shape specialization & immediate shape-constant folding
        if (this.specializeShapes !== undefined) {
            pm.addPass(new SpecializeShapesPass(this.specializeShapes));
            if (this.optimizationOptions.constantFolding) {
                pm.addPass(
                    new ConstantFoldingPass(
                        this.optimizationOptions.maxConstantFoldElements,
                        this.optimizationOptions.trackHistory,
                    ),
                );
            }
            if (this.optimizationOptions.dce) {
                pm.addPass(new DeadCodeEliminationPass(this.optimizationOptions.trackHistory));
            }
            pm.addPass(new InferShapesPass());
        }

        if (scheduleCfg?.cacheReads !== undefined && scheduleCfg.cacheReads.length > 0) {
            pm.addPass(new CacheReadPass(scheduleCfg));
        }

        // Pre-Phase 1: High-level weight folding (must run before BatchNormalization canonicalizes)
        if (this.optimizationOptions.convBnFolding) {
            pm.addPass(new ConvBnFoldingPass());
        }

        // Pre-Phase 1b: Optional 4D spatial layout legalization (e.g. NCHW -> NHWC)
        if (this.preferredLayout === "NHWC") {
            pm.addPass(new LayoutLegalizationPass({ targetLayout: "NHWC" }));
            if (this.optimizationOptions.constantFolding) {
                pm.addPass(
                    new ConstantFoldingPass(
                        this.optimizationOptions.maxConstantFoldElements,
                        this.optimizationOptions.trackHistory,
                    ),
                );
            }
            if (this.optimizationOptions.dce) {
                pm.addPass(new DeadCodeEliminationPass(this.optimizationOptions.trackHistory));
            }
            pm.addPass(new InferShapesPass());
        }

        // Phase 1: Normalization (Canonicalization)
        if (this.canonicalize) {
            pm.addPass(
                new CanonicalizationPass(undefined, {
                    loopLowering: this.loopLowering,
                    recurse: this.recurse,
                    ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                    ...(targetProfile !== undefined ? { targetProfile } : {}),
                    ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                    ...(recipeSelection !== undefined ? { recipeSelection } : {}),
                }),
            );
            this.addCleanupOptimizationPasses(pm, false);
            pm.addPass(new InferShapesPass());
            // When recurse=true, also canonicalize inside any control-flow regions newly
            // synthesized during Phase 1 (e.g., RNN/GRU/LSTM time-step Loop bodies), then
            // prune any dead trailing ops (e.g., unused LowerExp remainder nodes) before
            // LoopLoweringPass so dead consumers never inhibit loop fusion.
            if (this.recurse) {
                pm.addPass(
                    new CanonicalizationPass(undefined, {
                        loopLowering: this.loopLowering,
                        recurse: true,
                        regionOnly: true,
                        ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                        ...(targetProfile !== undefined ? { targetProfile } : {}),
                        ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                        ...(recipeSelection !== undefined ? { recipeSelection } : {}),
                    }),
                );
                this.addCleanupOptimizationPasses(pm, false);
                pm.addPass(new InferShapesPass());
            }
        }

        // Phase 2: Loop Lowering, Post-Loop Lowering & Tiling
        if (this.loopLowering) {
            if (this.matrixTile !== undefined) {
                pm.addPass(
                    new MatrixTileLoweringPass({
                        matrixTile: this.matrixTile,
                        indexingMode: this.indexingMode,
                        ...(targetProfile !== undefined ? { targetProfile } : {}),
                        ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                    }),
                );
                if (this.optimizationOptions.constantFolding) {
                    pm.addPass(
                        new ConstantFoldingPass(
                            this.optimizationOptions.maxConstantFoldElements,
                            this.optimizationOptions.trackHistory,
                        ),
                    );
                }
                pm.addPass(new InferShapesPass());
            }

            if (this.vectorWidth !== undefined && this.vectorWidth > 1) {
                pm.addPass(
                    new VectorLoopLoweringPass({
                        vectorWidth: this.vectorWidth,
                        fuse: this.fuse,
                        indexingMode: this.indexingMode,
                        ...(targetProfile !== undefined ? { targetProfile } : {}),
                    }),
                );
                pm.addPass(new InferShapesPass());
            }

            pm.addPass(
                new LoopLoweringPass({
                    coalesce: this.coalesce,
                    fuse: this.fuse,
                    indexingMode: this.indexingMode,
                    useScanOutputs: this.useScanOutputs,
                    fuseMultiOutput: this.fuseMultiOutput,
                    recurse: this.recurse,
                    ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                    ...(targetProfile !== undefined ? { targetProfile } : {}),
                    ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                    ...(recipeSelection !== undefined ? { recipeSelection } : {}),
                }),
            );

            if (this.canonicalize && this.recurse) {
                pm.addPass(
                    new PostLoopLoweringPass({
                        loopLowering: this.loopLowering,
                        coalesce: this.coalesce,
                        fuse: this.fuse,
                        indexingMode: this.indexingMode,
                        useScanOutputs: this.useScanOutputs,
                        fuseMultiOutput: this.fuseMultiOutput,
                        ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                        ...(targetProfile !== undefined ? { targetProfile } : {}),
                        ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                        ...(recipeSelection !== undefined ? { recipeSelection } : {}),
                    }),
                );
                // Infer 0D shapes inside newly emitted Loop bodies, then recursively canonicalize
                // any remaining non-native scalar compute ops (Exp, Div, Sqrt, Log, etc.).
                pm.addPass(new InferShapesPass());
                pm.addPass(
                    new CanonicalizationPass(undefined, {
                        loopLowering: false,
                        recurse: true,
                        regionOnly: true,
                        scalar0DOnly: true,
                        ...(scheduleCfg !== undefined ? { schedule: scheduleCfg } : {}),
                        ...(targetProfile !== undefined ? { targetProfile } : {}),
                        ...(recipeFilter !== undefined ? { recipeFilter } : {}),
                        ...(recipeSelection !== undefined ? { recipeSelection } : {}),
                    }),
                );
            }

            if (this.tileSize !== undefined && this.tileSize > 1) {
                pm.addPass(new LoopTilingPass({ tileSize: this.tileSize }));
            }
        }

        if (scheduleCfg !== undefined) {
            pm.addPass(new ScheduleLoopTransformsPass(scheduleCfg));
        }

        // Phase 3: Final Optimization & Shape Propagation
        this.addCleanupOptimizationPasses(pm, true);
        pm.addPass(new InferShapesPass());

        return pm;
    }

    /**
     * Executes the configured transformation pass pipeline on `graph` in place and returns
     * a structured `TransformationReport` containing the graph, `HistoryManager`, per-pass
     * execution telemetry, and resolved profile/optimization configuration.
     */
    public applyWithReport(
        graph: OnnxGraph.Class,
        printSummary: boolean = false,
    ): TransformationReport {
        initializeSchemaRegistry();
        if (this.targetOpset !== undefined) {
            graph.setTargetOpset(this.targetOpset, true);
        }
        if (this.irVersion !== undefined) {
            graph.setIrVersion(this.irVersion, true);
        }

        const pm = this.buildPassManager();
        const historyManager = new HistoryManager(graph);
        const passReport = pm.runWithReport(graph, historyManager);

        if (printSummary) {
            historyManager.printSummary();
        }

        return {
            graph,
            history: historyManager,
            passReport,
            ...(this.targetProfile !== undefined ? { targetProfile: this.targetProfile } : {}),
            optimizationOptions: this.optimizationOptions,
        };
    }

    /** Executes the configured transformation pass pipeline on `graph` in place. */
    public apply(graph: OnnxGraph.Class, printSummary: boolean = false): OnnxGraph.Class {
        return this.applyWithReport(graph, printSummary).graph;
    }
}
