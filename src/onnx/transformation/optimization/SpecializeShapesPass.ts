import type OnnxGraph from "../../ir/OnnxGraph.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";
import type { Dim, Shape } from "../../ir/OnnxTypes.js";
import type { GraphPass } from "../GraphPass.js";
import inferShapes from "../../schema/InferShapes.js";

/**
 * Configuration for static shape monomorphization (`SpecializeShapesPass`).
 * Concrete input bindings are propagated through the entire graph (including nested
 * `Loop`/`If` subgraphs), enabling `ConstantFoldingPass` to collapse dynamic `Shape`
 * arithmetic and producing static loop bounds & buffer sizes for hardware lowering.
 */
export interface ShapeSpecializationOptions {
    /** Named symbolic dimension bindings (e.g., `{ batch_size: 1, seq_len: 16, N: 1 }`). */
    readonly dimOverrides?: Readonly<Record<string, number>>;
    /** Per-input concrete shapes keyed by top-level input tensor ID (e.g., `{ input_1: [1, 3, 416, 416] }`). */
    readonly inputShapes?: Readonly<Record<string, readonly number[]>>;
    /** Optional positive integer fallback for any remaining unresolved dynamic input dimension (`string` or `< 0`). */
    readonly defaultDim?: number;
}

function validatePositiveInt(value: number, label: string): void {
    if (!Number.isInteger(value) || value <= 0) {
        throw new Error(`SpecializeShapesPass: ${label} must be a positive integer, got ${value}`);
    }
}

function shapesEqual(a: readonly Dim[], b: readonly Dim[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

/**
 * Specializes symbolic and dynamic input dimensions into concrete static integers,
 * updates outgoing edge shapes across the root graph and nested regions, and runs
 * full `inferShapes()` propagation.
 */
export class SpecializeShapesPass implements GraphPass {
    public readonly name = "SpecializeShapes";

    constructor(private readonly options: ShapeSpecializationOptions) {
        if (options.defaultDim !== undefined) {
            validatePositiveInt(options.defaultDim, "defaultDim");
        }
        if (options.dimOverrides !== undefined) {
            for (const [k, v] of Object.entries(options.dimOverrides)) {
                validatePositiveInt(v, `dimOverrides['${k}']`);
            }
        }
        if (options.inputShapes !== undefined) {
            for (const [k, dims] of Object.entries(options.inputShapes)) {
                for (let i = 0; i < dims.length; i++) {
                    validatePositiveInt(dims[i], `inputShapes['${k}'][${i}]`);
                }
            }
        }
    }

    public run(graph: OnnxGraph.Class): boolean {
        let changed = false;
        const dimOverrides = this.options.dimOverrides;
        const inputShapes = this.options.inputShapes;
        const defaultDim = this.options.defaultDim;

        // 1. Specialize top-level input TensorNodes
        for (const tn of graph.getInputTensorNodes().toArray()) {
            const cur = tn.shape;
            let next: Shape;

            if (inputShapes !== undefined && tn.id in inputShapes) {
                const override = inputShapes[tn.id];
                if (cur.length > 0 && cur.length !== override.length) {
                    throw new Error(
                        `SpecializeShapesPass: rank mismatch for input '${tn.id}': expected rank ${cur.length}, got [${override.join(", ")}]`,
                    );
                }
                next = [...override];
            } else {
                next = cur.map((d) => {
                    if (typeof d === "string") {
                        if (dimOverrides !== undefined && d in dimOverrides) {
                            return dimOverrides[d];
                        }
                        if (defaultDim !== undefined) return defaultDim;
                        return d;
                    }
                    if ((d === undefined || d < 0) && defaultDim !== undefined) {
                        return defaultDim;
                    }
                    return d;
                });
            }

            if (!shapesEqual(cur, next)) {
                tn.setShape(next);
                for (const edge of tn.getOutgoers.toArray()) {
                    edge.setShape(next);
                }
                changed = true;
            }
        }

        // 2. Replace matching named symbolic dimensions across intermediate/output tensors & regions
        if (dimOverrides !== undefined && Object.keys(dimOverrides).length > 0) {
            if (this.specializeNamedDimsRecursive(graph, dimOverrides)) {
                changed = true;
            }
        }

        // 3. Propagate concrete shapes through all ops and nested regions
        inferShapes(graph);
        return changed;
    }

    private specializeNamedDimsRecursive(
        graph: OnnxGraph.Class,
        dimOverrides: Readonly<Record<string, number>>,
    ): boolean {
        let changed = false;

        for (const tn of graph.getTensorNodes().toArray()) {
            if (tn.type === "input") continue;
            const cur = tn.shape;
            const next = cur.map((d) =>
                typeof d === "string" && d in dimOverrides ? dimOverrides[d] : d,
            );
            if (!shapesEqual(cur, next)) {
                tn.setShape(next);
                for (const edge of tn.getOutgoers.toArray()) {
                    edge.setShape(next);
                }
                changed = true;
            }
        }

        for (const ra of graph.nodes.filterIs(RegionArgumentNode).toArray()) {
            const cur = ra.shape;
            const next = cur.map((d) =>
                typeof d === "string" && d in dimOverrides ? dimOverrides[d] : d,
            );
            if (!shapesEqual(cur, next)) {
                ra.setShape(next);
                for (const edge of ra.getOutgoers.toArray()) {
                    edge.setShape(next);
                }
                changed = true;
            }
        }

        for (const op of graph.getOperationNodes().toArray()) {
            for (const region of op.regions) {
                if (this.specializeNamedDimsRecursive(region, dimOverrides)) {
                    changed = true;
                }
            }
        }

        return changed;
    }
}
