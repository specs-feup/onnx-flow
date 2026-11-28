import { IndexingMode, type DecompositionOptions } from "../../DecompositionOptions.js";

/** Built-in target hardware profile identifiers supported out of the box. */
export type BuiltinTargetProfileName = "scalar-cgra" | "vector-dsp";

/**
 * Describes a target hardware architecture's native primitive set and default
 * compilation pipeline configuration.
 */
export interface TargetProfile {
    /** Stable identifier for this target profile (e.g., `"scalar-cgra"`, `"vector-dsp"`). */
    readonly name: string;

    /** Human-readable description of the target hardware's native capabilities. */
    readonly description: string;

    /**
     * Operations natively supported by the target backend.
     * When active in `OnnxGraphTransformer`, `CanonicalizationPass` skips decomposing
     * operations in this set (unless explicitly overridden via `Schedule.useRecipe`).
     */
    readonly nativePrimitives: ReadonlySet<string>;

    /**
     * Optional subset of `nativePrimitives` that the target executes natively on
     * multi-dimensional tensors and therefore should also skip `LoopLoweringPass`
     * (unless explicitly overridden via `Schedule.useRecipe`).
     *
     * When omitted, `LoopLoweringPass` lowers non-0D tensor operations into explicit
     * `Loop`s as usual (e.g., for scalar architectures like `"scalar-cgra"`).
     */
    readonly nativeTensorOps?: ReadonlySet<string>;

    /**
     * Optional default compilation options applied when this profile is selected.
     * Explicit options passed to `OnnxGraphTransformer` always take precedence.
     */
    readonly defaultOptions?: Partial<Omit<DecompositionOptions, "targetProfile">>;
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
