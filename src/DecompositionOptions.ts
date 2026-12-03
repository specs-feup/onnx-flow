import type { Schedule, ScheduleConfig } from "./onnx/transformation/schedule/Schedule.js";
import type {
    BuiltinTargetProfileName,
    PreferredLayout,
    RecipeSelectionStrategy,
    TargetProfile,
} from "./onnx/transformation/TargetProfile.js";
import type { BaseRecipe } from "./onnx/transformation/Recipe.js";
import type OperationNode from "./onnx/ir/OperationNode.js";
import type { ShapeSpecializationOptions } from "./onnx/transformation/optimization/SpecializeShapesPass.js";

export enum IndexingMode {
    Pointer = "pointer",
    Radix = "radix",
}

/**
 * High-level recipe selection policy controlling which canonicalization and
 * loop-lowering recipes are eligible to run during compilation.
 */
export interface RecipeFilterOptions {
    /** When `true`, forbids recipes marked `precision: "approximation"` (only exact recipes run). */
    exactOnly?: boolean;
    /** Optional allowlist of recipe names (when non-empty, only listed recipes may run). */
    allowedRecipes?: readonly string[];
    /** Optional denylist of recipe names that will never run. */
    disabledRecipes?: readonly string[];
    /** Optional custom predicate receiving a candidate recipe and target op (`true` = allowed). */
    predicate?: (recipe: BaseRecipe, op: OperationNode.Class) => boolean;
}

/** Evaluates whether `recipe` is permitted to run on `op` under `filter`. */
export function isRecipeAllowed(
    recipe: BaseRecipe,
    op: OperationNode.Class,
    filter?: RecipeFilterOptions,
): boolean {
    if (filter === undefined) return true;
    if (filter.exactOnly === true && recipe.precision === "approximation") {
        return false;
    }
    if (
        filter.allowedRecipes !== undefined &&
        filter.allowedRecipes.length > 0 &&
        !filter.allowedRecipes.includes(recipe.name)
    ) {
        return false;
    }
    if (filter.disabledRecipes !== undefined && filter.disabledRecipes.includes(recipe.name)) {
        return false;
    }
    if (filter.predicate !== undefined && !filter.predicate(recipe, op)) {
        return false;
    }
    return true;
}

/**
 * Fine-grained toggle controls for the optimization passes in `OnnxGraphTransformer`.
 * When passed as an object to `DecompositionOptions.optimize`, omitted boolean pass flags
 * default to `true` (except `trackHistory`, which defaults to `false`).
 */
export interface OptimizationOptions {
    /** Fold BatchNormalization into preceding Conv weights/bias before canonicalization. */
    convBnFolding?: boolean;
    /** Eliminate unused operations and orphan constants. */
    dce?: boolean;
    /** Fold constant subgraphs (including constant Range generators). */
    constantFolding?: boolean;
    /** Simplify algebraic identities (`x + 0`, `x * 1`, `x * 0`, `x - 0`, `x / 1`, etc.). */
    algebraicSimplification?: boolean;
    /** Deduplicate pure operations with identical opType, inputs, and attributes. */
    cse?: boolean;
    /** Simplify redundant Identity, no-op Reshape, Transpose, and Cast ops. */
    shapeOptimization?: boolean;
    /** Maximum element count materialized by `ConstantFoldingPass` (default: 4096). */
    maxConstantFoldElements?: number;
    /** Maximum element count materialized by `AlgebraicSimplificationPass` zero-fills (default: 4096). */
    maxZeroFillElements?: number;
    /**
     * Record reversible patches in `HistoryManager` for the 5 cleanup optimization passes
     * (DCE, ShapeOptimization, ConstantFolding, AlgebraicSimplification, CSE).
     * Defaults to `false` for speed and backwards compatibility.
     */
    trackHistory?: boolean;
}

/** Fully resolved optimization settings with all defaults filled in. */
export interface ResolvedOptimizationOptions {
    readonly convBnFolding: boolean;
    readonly dce: boolean;
    readonly constantFolding: boolean;
    readonly algebraicSimplification: boolean;
    readonly cse: boolean;
    readonly shapeOptimization: boolean;
    readonly maxConstantFoldElements: number;
    readonly maxZeroFillElements: number;
    readonly trackHistory: boolean;
}

/** Resolves a boolean or partial `OptimizationOptions` into concrete settings. */
export function resolveOptimizationOptions(
    optimize: boolean | OptimizationOptions,
): ResolvedOptimizationOptions {
    if (typeof optimize === "boolean") {
        return {
            convBnFolding: optimize,
            dce: optimize,
            constantFolding: optimize,
            algebraicSimplification: optimize,
            cse: optimize,
            shapeOptimization: optimize,
            maxConstantFoldElements: 4096,
            maxZeroFillElements: 4096,
            trackHistory: false,
        };
    }

    return {
        convBnFolding: optimize.convBnFolding ?? true,
        dce: optimize.dce ?? true,
        constantFolding: optimize.constantFolding ?? true,
        algebraicSimplification: optimize.algebraicSimplification ?? true,
        cse: optimize.cse ?? true,
        shapeOptimization: optimize.shapeOptimization ?? true,
        maxConstantFoldElements: optimize.maxConstantFoldElements ?? 4096,
        maxZeroFillElements: optimize.maxZeroFillElements ?? 4096,
        trackHistory: optimize.trackHistory ?? false,
    };
}

export interface DecompositionOptions {
    /** Break down complex operations into simpler primitives before lowering */
    canonicalize: boolean;

    /** Fuse supported ops into a single Loop when possible */
    fuse: boolean;

    /** Recursively decompose inside generated Loop bodies */
    recurse: boolean;

    /** Use coalesced scalar MAC for MatMul inside Loop bodies */
    coalesce: boolean;

    /** Apply loop lowering at all (create Loop nodes) */
    loopLowering: boolean;

    /**
     * Run optimization passes (Conv+BN folding, DCE, Constant Folding, Algebraic Simplification,
     * CSE, Shape Optimization). Accepts `true`, `false`, or a granular `OptimizationOptions` object.
     */
    optimize: boolean | OptimizationOptions;

    /** Apply example CGRA decomposition of MatMuls/Relus */
    decomposeForCgra: boolean;

    /** Addressing mode inside lowered Loop bodies: 'pointer' (AGU math) or 'radix' (div/mod) */
    indexingMode: IndexingMode;

    /** Optional loop tiling (strip-mining) factor; disabled when <= 1 or undefined */
    tileSize?: number;

    /** Target ONNX opset version for schema resolution & export (up to 28) */
    targetOpset?: number;

    /** Explicit ONNX IR version override for export (up to 14) */
    irVersion?: number;

    /**
     * Optional codegen mode: when true, non-self-carry loops emit native ONNX Loop
     * `scan_outputs` instead of `ScatterElements` into a pre-allocated output carry tensor.
     * Defaults to false to preserve existing carry-tensor lowering behavior.
     */
    useScanOutputs?: boolean;

    /**
     * Optional multi-output loop fusion: when true, chains with multiple live outputs
     * or shared forks may fuse into a single multi-output Loop. Defaults to false.
     */
    fuseMultiOutput?: boolean;

    /**
     * Optional composable transformation schedule overriding per-op recipe selection,
     * loop splitting/tiling, unrolling, axis reordering, vectorization, or cache reads.
     */
    schedule?: Schedule | ScheduleConfig;

    /**
     * Optional target hardware profile (built-in name like `"scalar-cgra"` / `"vector-dsp"` or
     * a custom `TargetProfile`). Supplies default options and native primitive sets so
     * canonicalization/loop-lowering stops at operations natively supported by the target.
     */
    targetProfile?: TargetProfile | BuiltinTargetProfileName;

    /**
     * Optional recipe selection policy (e.g., `exactOnly: true`, `disabledRecipes`,
     * `allowedRecipes`, or a custom predicate) applied across canonicalization and loop lowering.
     */
    recipeFilter?: RecipeFilterOptions;

    /**
     * Optional recipe selection strategy when multiple recipes match a non-native op under
     * an active `targetProfile` (overrides `targetProfile.recipeSelection` when specified).
     * Defaults to `"isa-guided"` whenever `targetProfile` is provided, and `"priority"` otherwise.
     */
    recipeSelection?: RecipeSelectionStrategy;

    /**
     * Optional static shape monomorphization bindings (symbolic dim overrides, per-input
     * concrete shapes, or fallback dim) applied before canonicalization and loop lowering.
     */
    specializeShapes?: ShapeSpecializationOptions;

    /**
     * Optional 1D vector lane width `V` (`> 1`) for vector-level loop lowering
     * (overrides `targetProfile.vectorWidth` when specified).
     */
    vectorWidth?: number;

    /**
     * Optional blocked matrix micro-kernel tile `[Tm, Tn, Tk]` for tiled `MatMul` lowering
     * (overrides `targetProfile.matrixTile` when specified).
     */
    matrixTile?: readonly [number, number, number];

    /**
     * Optional preferred 4D tensor layout (`"NCHW"` or `"NHWC"`) applied by
     * `LayoutLegalizationPass` (overrides `targetProfile.preferredLayout` when specified).
     */
    preferredLayout?: PreferredLayout;
}

/**
 * Defaults chosen to match the current (best?) behavior:
 *  - canonicalize: true
 *  - fuse: true
 *  - recurse: false
 *  - coalesce: true
 *  - loopLowering: true
 *  - optimize: true
 *  - decomposeForCgra: false
 *  - indexingMode: "pointer"
 *  - useScanOutputs: false
 */
export const defaultDecompositionOptions: DecompositionOptions = {
    canonicalize: true,
    fuse: true,
    recurse: false,
    coalesce: true,
    loopLowering: true,
    optimize: true,
    decomposeForCgra: false,
    indexingMode: IndexingMode.Pointer,
    tileSize: 0,
    useScanOutputs: false,
};
