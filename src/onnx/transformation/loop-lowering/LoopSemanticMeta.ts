import type OperationNode from "../../ir/OperationNode.js";
import type { DataType } from "../../ir/OnnxTypes.js";
import type { IndexingMode } from "../../../DecompositionOptions.js";

/** Metadata key under which `LoopSemanticMeta` is attached to ONNX `Loop` OperationNodes. */
export const LOOP_SEMANTIC_META_KEY = "loopSemantics";

/** Whether iterations along a logical loop axis are independent or carry a reduction. */
export type LoopAxisKind = "parallel" | "reduction";

/** Logical axis descriptor for a lowered loop's iteration space. */
export interface LoopAxisDescriptor {
    /** Optional human-readable label (e.g., `"N"`, `"M"`, `"K"`, `"d0"`). */
    readonly name?: string;
    /** Static extent (`> 0`) or runtime INT64 scalar node ID for dynamic extents. */
    readonly extent: number | string;
    /** Parallelism semantics along this axis. */
    readonly kind: LoopAxisKind;
}

/** Semantic role of a carried state variable in a lowered ONNX `Loop`. */
export type LoopCarryRole =
    | "output_accumulator"
    | "scalar_reduction"
    | "agu_pointer"
    | "agu_counter"
    | "recurrence"
    | "auxiliary";

/** Update semantics for accumulator or reduction carries. */
export type ReductionKind = "overwrite" | "add" | "mul" | "max" | "min" | "other";

/** Structured Address Generation Unit (AGU) descriptor for a stepped pointer carry. */
export interface AguPointerDescriptor {
    /** 0-based carry index (corresponds to ONNX `Loop` input `2 + carryIndex`). */
    readonly carryIndex: number;
    /** Inner formal input `TensorNode` ID for this pointer carry. */
    readonly innerInputId: string;
    /** Optional outer tensor ID accessed via this pointer when known. */
    readonly baseTensorId?: string;
    /** Logical iteration dimensions traversed (static integers or runtime node IDs). */
    readonly dims: readonly (number | string)[];
    /** Stride per dimension (static integers or runtime node IDs). */
    readonly strides: readonly (number | string)[];
    /** Initial pointer offset (static integer or runtime node ID). */
    readonly initialOffset: number | string;
    /** True when all wrap deltas collapse to a single uniform increment per iteration. */
    readonly isUniformStep: boolean;
    /** Constant increment per iteration when `isUniformStep === true`. */
    readonly uniformStep?: number;
}

/** Per-carry semantic descriptor for an ONNX `Loop` carried state variable. */
export interface LoopCarryDescriptor {
    /** 0-based carry index (corresponds to ONNX `Loop` input `2 + carryIndex`). */
    readonly carryIndex: number;
    /** Registration tag (e.g. `"acc"`, `"ptr_in_X"`, `"cnt_..."`). */
    readonly tag: string;
    /** Inner formal input `TensorNode` ID. */
    readonly innerInputId: string;
    /** Outer initial-value node ID passed into the `Loop`. */
    readonly initialValId: string;
    /** Outer final-value `TensorNode` ID produced by the `Loop`. */
    readonly outerOutputId: string;
    /** Element data type of this carried state. */
    readonly elemType: DataType;
    /** Known shape of this carried state (`[]` for scalars, `[N]`/`[-1]` for buffers). */
    readonly shape: readonly (number | string)[];
    /** Semantic role of this carry. */
    readonly role: LoopCarryRole;
    /** Optional update semantics for accumulators/reductions. */
    readonly reductionKind?: ReductionKind;
}

/** Optional metadata passed to `LoopCarryContext.addCarry()`. */
export interface LoopCarryMetaInput {
    readonly role?: LoopCarryRole;
    readonly reductionKind?: ReductionKind;
    readonly agu?: Omit<AguPointerDescriptor, "carryIndex" | "innerInputId">;
}

/**
 * Rich hardware-oriented semantic metadata attached to emitted ONNX `Loop` nodes so
 * downstream middle-ends (`MemGraph` bufferization, `StructGraph` AGU/FIFO/banking)
 * can consume exact iteration, carry, and addressing structure without pattern-matching.
 */
export interface LoopSemanticMeta {
    /** Execution granularity of the loop body (`"scalar"`, `"vector"`, or `"tile"`). */
    readonly granularity: "scalar" | "vector" | "tile";
    /** Addressing mode used inside the loop body (`"pointer"` or `"radix"`). */
    readonly indexingMode: IndexingMode;
    /** Total loop trip count (static integer or runtime INT64 scalar node ID). */
    readonly tripCount: number | string;
    /** Logical multi-dimensional iteration space axes (outermost → innermost). */
    readonly axes: readonly LoopAxisDescriptor[];
    /** Per-carry semantic descriptors in exact ONNX `Loop` carry order. */
    readonly carries: readonly LoopCarryDescriptor[];
    /** Structured AGU pointer descriptors for carries with `role === "agu_pointer"`. */
    readonly aguPointers: readonly AguPointerDescriptor[];
    /** Number of ONNX `Loop` scan outputs appended after carried outputs. */
    readonly scanOutputCount: number;
    /** Optional vector lane width (when vectorized or annotated by `Schedule`). */
    readonly vectorWidth?: number;
    /** Optional tile strip-mine factor (when tiled by `LoopTilingPass`). */
    readonly tileSize?: number;
    /** Optional source operator IDs lowered into this loop. */
    readonly sourceOps?: readonly string[];
    /** Optional source operator types lowered into this loop. */
    readonly sourceOpTypes?: readonly string[];
}

/** Reads typed `LoopSemanticMeta` from an ONNX `Loop` operation node, if present. */
export function getLoopSemanticMeta(op: OperationNode.Class): LoopSemanticMeta | undefined {
    const raw = op.getMetadata(LOOP_SEMANTIC_META_KEY);
    if (raw !== undefined && typeof raw === "object") {
        return raw as LoopSemanticMeta;
    }
    return undefined;
}

/** Attaches `LoopSemanticMeta` to an ONNX `Loop` operation node. */
export function setLoopSemanticMeta(op: OperationNode.Class, meta: LoopSemanticMeta): void {
    op.setMetadata(LOOP_SEMANTIC_META_KEY, meta);
}

/** Infers a sensible default `LoopCarryRole` from a carry registration tag when omitted. */
export function inferCarryRoleFromTag(
    tag: string,
    shape: readonly (number | string)[],
): LoopCarryRole {
    if (tag.startsWith("ptr_")) return "agu_pointer";
    if (tag.startsWith("cnt_")) return "agu_counter";
    if (tag.startsWith("out_")) return "output_accumulator";
    if (tag.includes("acc") || tag.includes("sum") || tag.includes("max") || tag.includes("min")) {
        return shape.length === 0 ? "scalar_reduction" : "output_accumulator";
    }
    return shape.length > 0 ? "output_accumulator" : "auxiliary";
}
