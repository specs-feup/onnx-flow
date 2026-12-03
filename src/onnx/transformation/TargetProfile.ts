import { IndexingMode, type DecompositionOptions } from "../../DecompositionOptions.js";
import type OperationNode from "../ir/OperationNode.js";
import { DataType } from "../ir/OnnxTypes.js";
import type { BaseRecipe } from "./Recipe.js";

/** Built-in target hardware profile identifiers supported out of the box. */
export type BuiltinTargetProfileName = "scalar-cgra" | "vector-dsp";

/** Preferred 4D spatial tensor memory layout for hardware lowering. */
export type PreferredLayout = "NCHW" | "NHWC";

/**
 * Strategy used to pick among multiple eligible recipes for a non-native op when a
 * `TargetProfile` is active:
 * - `"isa-guided"` (default when a `TargetProfile` is specified): ranks candidates by
 *   ISA reachability, direct native closure, and lowering depth, breaking ties by priority.
 * - `"priority"`: preserves pure static recipe `priority` order while still using the
 *   `TargetProfile` ISA as a stopping boundary.
 */
export type RecipeSelectionStrategy = "isa-guided" | "priority";

/**
 * Describes a target hardware architecture's native primitive set, optional
 * dtype/predicate constraints, granularity hints, and default compilation pipeline configuration.
 */
export interface TargetProfile {
    /** Stable identifier for this target profile (e.g., `"scalar-cgra"`, `"vector-dsp"`). */
    readonly name: string;

    /** Human-readable description of the target hardware's native capabilities. */
    readonly description: string;

    /**
     * Operations natively supported by the target backend.
     * When active in `OnnxGraphTransformer`, `CanonicalizationPass` skips decomposing
     * operations in this set (unless explicitly overridden via `Schedule.useRecipe` or
     * narrowed by `nativeOpDataTypes` / `isNativeOp`).
     */
    readonly nativePrimitives: ReadonlySet<string>;

    /**
     * Optional subset of `nativePrimitives` that the target executes natively on
     * multi-dimensional tensors and therefore should also skip `LoopLoweringPass`
     * (unless explicitly overridden via `Schedule.useRecipe` or narrowed by
     * `nativeOpDataTypes` / `isNativeOp`).
     *
     * When omitted, `LoopLoweringPass` lowers non-0D tensor operations into explicit
     * `Loop`s as usual (e.g., for scalar architectures like `"scalar-cgra"`).
     */
    readonly nativeTensorOps?: ReadonlySet<string>;

    /**
     * Optional per-operator element dtype constraints narrowing when an op in
     * `nativePrimitives` or `nativeTensorOps` is treated as natively supported.
     *
     * Example: `{ MatMul: new Set([DataType.INT8, DataType.UINT8]) }` keeps INT8/UINT8
     * `MatMul` native while still lowering FP32 `MatMul`.
     * Operators not present in this map accept all data types.
     */
    readonly nativeOpDataTypes?: Readonly<Record<string, ReadonlySet<DataType>>>;

    /**
     * Optional custom predicate for arbitrary target-specific native checks
     * (e.g., mixed precision, static shape bounds, or attribute constraints).
     * When provided, takes precedence over `nativePrimitives` / `nativeTensorOps` / `nativeOpDataTypes`.
     */
    readonly isNativeOp?: (
        op: OperationNode.Class,
        phase: "canonicalization" | "loop-lowering",
    ) => boolean;

    /**
     * Optional default compilation options applied when this profile is selected.
     * Explicit options passed to `OnnxGraphTransformer` always take precedence.
     */
    readonly defaultOptions?: Partial<Omit<DecompositionOptions, "targetProfile">>;

    /**
     * Optional native 1D SIMD / vector lane width `V` (`> 1`).
     * When set, eligible elementwise chains lower into `[V]` vector loops instead of 0D scalar loops.
     */
    readonly vectorWidth?: number;

    /**
     * Optional native matrix-multiply micro-kernel tile `[Tm, Tn, Tk]` (each `> 0`).
     * When set, static `MatMul` ops lower into blocked tile loops whose inner kernel executes
     * native `[Tm, Tk] × [Tk, Tn] → [Tm, Tn]` `MatMul` + `Add` accumulation.
     */
    readonly matrixTile?: readonly [number, number, number];

    /**
     * Optional preferred 4D spatial tensor layout (`"NCHW"` or `"NHWC"`).
     * When `"NHWC"`, `LayoutLegalizationPass` converts layout-agnostic 4D ops and 1×1 Convs
     * into channel-last layout so channel vectors and tiles are contiguous in memory.
     */
    readonly preferredLayout?: PreferredLayout;

    /**
     * Optional strategy for selecting among competing recipes when lowering non-native ops
     * (`"isa-guided"` by default when a `TargetProfile` is active; `"priority"` to reproduce
     * pure static-priority selection while still stopping at native ops).
     */
    readonly recipeSelection?: RecipeSelectionStrategy;
}

/**
 * Built-in hardware profiles shared by `OnnxGraphTransformer` and downstream
 * analysis tools such as `onnx-flow-atlas`.
 */
export const BUILTIN_TARGET_PROFILES: Record<BuiltinTargetProfileName, TargetProfile> = {
    "scalar-cgra": {
        name: "scalar-cgra",
        description:
            "Strict Scalar/AGU CGRA (Basic ALU, Logic, Loop control, Gather/Scatter memory)",
        nativePrimitives: new Set([
            // Arithmetic & Logic
            "Add",
            "Sub",
            "Mul",
            "And",
            "Or",
            "Xor",
            "Not",
            "Equal",
            "Greater",
            "Less",
            "Where",
            "Cast",
            // Bitwise Ops
            "BitShift",
            "BitwiseAnd",
            "BitwiseOr",
            "BitwiseXor",
            // Control Flow & Memory Access
            "Loop",
            "If",
            "Gather",
            "ScatterElements",
            // Zero-cost / Metadata View Ops
            "Reshape",
            "Squeeze",
            "Unsqueeze",
            "Identity",
            "Constant",
            "ConstantOfShape",
            "Shape",
            "Size",
        ]),
        defaultOptions: {
            recurse: true,
            fuse: true,
            coalesce: true,
            indexingMode: IndexingMode.Pointer,
        },
    },
    "vector-dsp": {
        name: "vector-dsp",
        description:
            "Vector DSP supporting native reductions, slicing, bitwise ALU, and basic math",
        nativePrimitives: new Set([
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Max",
            "Min",
            "Abs",
            "Neg",
            "Exp",
            "Sqrt",
            "And",
            "Or",
            "Xor",
            "Not",
            "Equal",
            "Greater",
            "Less",
            "Where",
            "Cast",
            "BitShift",
            "BitwiseAnd",
            "BitwiseOr",
            "BitwiseXor",
            "ReduceSum",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
            "Loop",
            "If",
            "Gather",
            "ScatterElements",
            "Slice",
            "Concat",
            "Pad",
            "Reshape",
            "Squeeze",
            "Unsqueeze",
            "Identity",
            "Constant",
            "ConstantOfShape",
            "Shape",
            "Size",
        ]),
        nativeTensorOps: new Set([
            "ReduceSum",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
            "Slice",
            "Concat",
            "Pad",
        ]),
        defaultOptions: {
            recurse: true,
            fuse: true,
            coalesce: true,
            indexingMode: IndexingMode.Pointer,
        },
    },
};

function matchesProfileDtype(profile: TargetProfile, op: OperationNode.Class): boolean {
    const allowed = profile.nativeOpDataTypes?.[op.type];
    if (allowed === undefined) return true;
    const primaryDt =
        (op.getInputs()?.[0]?.literalType as DataType | undefined) ??
        (op.getOutputs()[0]?.literalType as DataType | undefined);
    if (primaryDt === undefined || primaryDt === DataType.UNDEFINED) return false;
    return allowed.has(primaryDt);
}

/**
 * Evaluates whether `op` is natively supported by `profile` at the canonicalization phase
 * (respecting custom `isNativeOp`, `nativePrimitives`, and `nativeOpDataTypes`).
 */
export function isOpNativeForCanonicalization(
    profile: TargetProfile,
    op: OperationNode.Class,
): boolean {
    if (profile.isNativeOp !== undefined) {
        return profile.isNativeOp(op, "canonicalization");
    }
    if (!profile.nativePrimitives.has(op.type)) return false;
    return matchesProfileDtype(profile, op);
}

/**
 * Evaluates whether `op` is natively supported on multi-dimensional tensors by `profile`
 * and should skip loop lowering (respecting custom `isNativeOp`, `nativeTensorOps`,
 * and `nativeOpDataTypes`).
 */
export function isOpNativeForLoopLowering(
    profile: TargetProfile,
    op: OperationNode.Class,
): boolean {
    if (profile.isNativeOp !== undefined) {
        return profile.isNativeOp(op, "loop-lowering");
    }
    if (profile.nativeTensorOps === undefined || !profile.nativeTensorOps.has(op.type)) {
        return false;
    }
    return matchesProfileDtype(profile, op);
}

/**
 * Evaluates whether a prospective emitted `opType` (from a recipe's `producedOps`) is
 * natively supported by `profile` for a given lowering phase and optional element dtype.
 */
export function isOpTypeNativeForTarget(
    profile: TargetProfile,
    opType: string,
    phase: "canonicalization" | "loop-lowering",
    primaryDtype?: DataType,
): boolean {
    const inSet =
        phase === "canonicalization"
            ? profile.nativePrimitives.has(opType)
            : profile.nativePrimitives.has(opType) || profile.nativeTensorOps?.has(opType) === true;
    if (!inSet) return false;

    const allowed = profile.nativeOpDataTypes?.[opType];
    if (allowed === undefined) return true;
    if (primaryDtype === undefined || primaryDtype === DataType.UNDEFINED) return false;
    return allowed.has(primaryDtype);
}

/**
 * Optional reachability metadata passed to `selectBestRecipeForTarget` so recipe selection
 * can deprioritize decompositions that emit unlowerable non-native ops and prefer shallower
 * lowering paths toward the target ISA.
 */
export interface RecipeSelectionContext {
    /**
     * Map from ONNX opType to minimum canonicalization steps needed to reach `profile`'s
     * native primitive set (`0` = directly native, finite `k` = reachable in `k` steps,
     * absent = unlowerable outside the target ISA).
     */
    readonly loweringDepthByOp?: ReadonlyMap<string, number>;
    /**
     * Optional override for `profile.recipeSelection` (`"isa-guided"` by default when
     * `profile` is specified; `"priority"` returns `eligible[0]`).
     */
    readonly strategy?: RecipeSelectionStrategy;
}

/**
 * Computes minimum canonicalization lowering depths for every op type in `registry`
 * relative to `profile.nativePrimitives` (0 = directly native, finite k = reaches native
 * ops in k steps, absent = unlowerable).
 *
 * When `phase2LowerableOps` is provided and `Loop` is native in `profile`, those ops are
 * seeded as reachable (depth 1) so canonicalization does not penalize Phase 2 hand-off ops
 * like `MatMul` or `Conv` as unlowerable.
 */
export function computeTargetLoweringDepths(
    profile: TargetProfile,
    registry: ReadonlyMap<string, readonly BaseRecipe[]>,
    options?: {
        readonly phase2LowerableOps?: ReadonlySet<string>;
        readonly primaryDtype?: DataType;
        readonly recipeFilter?: (recipe: BaseRecipe) => boolean;
    },
): Map<string, number> {
    const primaryDtype = options?.primaryDtype;
    const depths = new Map<string, number>();

    for (const opType of profile.nativePrimitives) {
        if (isOpTypeNativeForTarget(profile, opType, "canonicalization", primaryDtype)) {
            depths.set(opType, 0);
        }
    }

    if (
        options?.phase2LowerableOps !== undefined &&
        isOpTypeNativeForTarget(profile, "Loop", "canonicalization")
    ) {
        for (const opType of options.phase2LowerableOps) {
            if (!depths.has(opType)) {
                depths.set(opType, 1);
            }
        }
    }

    const maxIters = registry.size + 1;
    for (let iter = 0; iter < maxIters; iter++) {
        let changed = false;
        for (const [opType, recipes] of registry) {
            if (depths.get(opType) === 0) continue;
            let best = depths.get(opType) ?? Number.POSITIVE_INFINITY;
            for (const recipe of recipes) {
                if (options?.recipeFilter !== undefined && !options.recipeFilter(recipe)) {
                    continue;
                }
                if (recipe.producedOps.length === 0) continue;
                let maxChild = 0;
                for (const childOp of recipe.producedOps) {
                    const childDepth = depths.get(childOp);
                    if (childDepth === undefined) {
                        maxChild = Number.POSITIVE_INFINITY;
                        break;
                    }
                    if (childDepth > maxChild) {
                        maxChild = childDepth;
                    }
                }
                const candidateDepth = maxChild + 1;
                if (candidateDepth < best) {
                    best = candidateDepth;
                }
            }
            if (best < (depths.get(opType) ?? Number.POSITIVE_INFINITY)) {
                depths.set(opType, best);
                changed = true;
            }
        }
        if (!changed) break;
    }

    return depths;
}

/**
 * Selects the best eligible recipe for `op` guided by `profile`'s custom ISA sets
 * (`nativePrimitives`, `nativeTensorOps`, `nativeOpDataTypes`) and each recipe's
 * `producedOps` (or node-specific `getProducedOps(op)`).
 *
 * `eligible` must already be filtered by `recipeFilter` + `match(op)` and sorted by
 * descending `priority`. When `profile` is absent or declares no native op sets, returns
 * `eligible[0]` (pure priority order).
 *
 * Ranking order (lexicographic, preserving priority on ties):
 * 1. Fewer unlowerable non-native ops (when `context.loweringDepthByOp` is provided)
 * 2. Directly ISA-closed recipes (`nonNativeCount === 0`) over partially native ones
 * 3. (Canonicalization only) Shallower max lowering depth, then fewer non-native ops
 * 4. Higher static recipe `priority` (earlier index in `eligible`)
 */
export function selectBestRecipeForTarget<R extends BaseRecipe>(
    eligible: readonly R[],
    op: OperationNode.Class,
    profile: TargetProfile | undefined,
    phase: "canonicalization" | "loop-lowering",
    context?: RecipeSelectionContext,
): R | undefined {
    if (eligible.length === 0) return undefined;
    if (eligible.length === 1 || profile === undefined) return eligible[0];

    const strategy = context?.strategy ?? profile.recipeSelection ?? "isa-guided";
    if (strategy === "priority") return eligible[0];

    const hasDeclarativeIsa =
        profile.nativePrimitives.size > 0 ||
        (phase === "loop-lowering" && (profile.nativeTensorOps?.size ?? 0) > 0);
    if (!hasDeclarativeIsa) return eligible[0];

    const primaryDtype =
        (op.getInputs()?.[0]?.literalType as DataType | undefined) ??
        (op.getOutputs()[0]?.literalType as DataType | undefined);
    const depthMap = context?.loweringDepthByOp;

    interface RecipeScore {
        readonly recipe: R;
        readonly unlowerableCount: number;
        readonly isFullyNative: boolean;
        readonly maxDepth: number;
        readonly nonNativeCount: number;
    }

    const scoreRecipe = (recipe: R): RecipeScore => {
        const rawOps =
            recipe.getProducedOps !== undefined ? recipe.getProducedOps(op) : recipe.producedOps;
        const uniqueOps = new Set(rawOps);
        let unlowerableCount = 0;
        let nonNativeCount = 0;
        let maxDepth = 0;

        for (const producedOp of uniqueOps) {
            if (isOpTypeNativeForTarget(profile, producedOp, phase, primaryDtype)) {
                continue;
            }
            nonNativeCount++;
            if (depthMap !== undefined) {
                const depth = depthMap.get(producedOp);
                if (depth === undefined) {
                    unlowerableCount++;
                    maxDepth = Number.POSITIVE_INFINITY;
                } else if (depth > maxDepth) {
                    maxDepth = depth;
                }
            }
        }

        return {
            recipe,
            unlowerableCount,
            isFullyNative: nonNativeCount === 0,
            maxDepth,
            nonNativeCount,
        };
    };

    let best = scoreRecipe(eligible[0]);
    for (let i = 1; i < eligible.length; i++) {
        const cand = scoreRecipe(eligible[i]);
        if (cand.unlowerableCount !== best.unlowerableCount) {
            if (cand.unlowerableCount < best.unlowerableCount) best = cand;
            continue;
        }
        if (cand.isFullyNative !== best.isFullyNative) {
            if (cand.isFullyNative) best = cand;
            continue;
        }
        if (phase === "canonicalization") {
            if (cand.maxDepth !== best.maxDepth) {
                if (cand.maxDepth < best.maxDepth) best = cand;
                continue;
            }
            if (cand.nonNativeCount !== best.nonNativeCount) {
                if (cand.nonNativeCount < best.nonNativeCount) best = cand;
                continue;
            }
        }
        // Tie: preserve earlier (higher-priority) candidate
    }

    return best.recipe;
}

/**
 * Resolves a built-in profile name or custom `TargetProfile` object.
 * Throws a descriptive error if an unknown built-in profile name is provided.
 */
export function resolveTargetProfile(
    profile?: TargetProfile | BuiltinTargetProfileName,
): TargetProfile | undefined {
    if (profile === undefined) return undefined;
    if (typeof profile === "string") {
        if (profile in BUILTIN_TARGET_PROFILES) {
            return BUILTIN_TARGET_PROFILES[profile];
        }
        const available = Object.keys(BUILTIN_TARGET_PROFILES).join(", ");
        throw new Error(`Unknown target profile "${profile}". Available profiles: ${available}`);
    }
    return profile;
}
