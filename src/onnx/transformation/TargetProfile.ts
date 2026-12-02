import { IndexingMode, type DecompositionOptions } from "../../DecompositionOptions.js";
import type OperationNode from "../ir/OperationNode.js";
import { DataType } from "../ir/OnnxTypes.js";

/** Built-in target hardware profile identifiers supported out of the box. */
export type BuiltinTargetProfileName = "scalar-cgra" | "vector-dsp";

/** Preferred 4D spatial tensor memory layout for hardware lowering. */
export type PreferredLayout = "NCHW" | "NHWC";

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
