import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import type OperationNode from "../../ir/OperationNode.js";
import TensorNode from "../../ir/TensorNode.js";
import { topologicalSortOperationNodes } from "../../utils/index.js";
import { BaseGraphPass } from "../GraphPass.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    asRewritableIntermediate,
    collectCapturedIds,
    commitOptimizationPatch,
    createOptimizationBuilder,
} from "./OptimizationUtils.js";

const NON_PURE_OR_CONTROL_OPS = new Set([
    "Loop",
    "If",
    "Scan",
    "Dropout",
    "RandomUniform",
    "RandomUniformLike",
    "RandomNormal",
    "RandomNormalLike",
    "Bernoulli",
    "Multinomial",
]);

const COMMUTATIVE_BINARY_OPS = new Set(["Add", "Mul", "Max", "Min", "Equal", "And", "Or", "Xor"]);

function canonicalizeValue(val: unknown): unknown {
    if (val === null || typeof val !== "object") return val;
    if (Array.isArray(val)) return val.map(canonicalizeValue);
    const rec = val as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(rec).sort()) {
        sorted[key] = canonicalizeValue(rec[key]);
    }
    return sorted;
}

/**
 * Eliminates duplicate pure single-output operations that share the exact same opType,
 * inputs (order-insensitive for commutative binary ops), and attributes within a graph
 * or nested control-flow region.
 */
export class CommonSubexpressionEliminationPass extends BaseGraphPass {
    public override readonly name = "CommonSubexpressionElimination";

    constructor(private readonly trackHistory: boolean = false) {
        super();
    }

    public override run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        let changed = this.runOnRegions(graph, historyManager);
        const capturedIds = collectCapturedIds(graph);

        // Single topological pass deduplicates whole expression DAGs bottom-up:
        // once a producer duplicate is merged, downstream consumers automatically share input IDs.
        const seenExprs = new Map<string, TensorNode.Class>();
        const ops = topologicalSortOperationNodes(graph);
        const batchMode = !this.trackHistory || historyManager === undefined;
        const deferredRemovals: BaseNode.Class[] = [];
        const deferredIds = new Set<string>();

        // Pre-seed seenExprs with pure non-Identity ops whose outputs are preserved
        // (e.g. graph outputs or region captures). Two ops with identical keys are
        // guaranteed independent siblings, so duplicate intermediates can safely reuse
        // the graph-output tensor directly without extra Identity nodes or cycles.
        for (const op of ops) {
            if (!graph.hasNode(op.id)) continue;
            if (NON_PURE_OR_CONTROL_OPS.has(op.type) || op.regions.length > 0) continue;
            if (op.type === "Identity") continue;
            const outputs = op.getOutputs();
            if (outputs.length !== 1) continue;
            if (asRewritableIntermediate(outputs[0], capturedIds) !== undefined) continue;
            const preservedOut = outputs[0].tryAs(TensorNode);
            if (preservedOut !== undefined) {
                seenExprs.set(this.buildExpressionKey(op), preservedOut);
            }
        }

        for (const op of ops) {
            if (!graph.hasNode(op.id) || deferredIds.has(op.id)) continue;
            if (NON_PURE_OR_CONTROL_OPS.has(op.type)) continue;
            if (op.regions.length > 0) continue;
            if (op.type === "Identity" && op.getMetadata("cacheRead") === true) continue;

            const outputs = op.getOutputs();
            if (outputs.length !== 1) continue;
            const outTensor = asRewritableIntermediate(outputs[0], capturedIds);
            if (outTensor === undefined || outTensor.outgoers.length === 0) continue;

            const key = this.buildExpressionKey(op);
            const existingOut = seenExprs.get(key);

            if (
                existingOut !== undefined &&
                graph.hasNode(existingOut.id) &&
                !deferredIds.has(existingOut.id) &&
                existingOut.literalType === outTensor.literalType
            ) {
                const opId = op.id;
                const opType = op.type;
                const builder = createOptimizationBuilder(
                    graph,
                    `CSE_${opId}`,
                    `Deduplicate ${opType} '${opId}' with '${existingOut.id}'`,
                    `cse_${opId}`,
                    this.trackHistory,
                    historyManager,
                );
                if (batchMode) {
                    builder.replaceAllUsesWith(outTensor, existingOut, deferredRemovals);
                    deferredRemovals.push(op);
                    deferredIds.add(opId);
                    deferredIds.add(outTensor.id);
                } else {
                    builder.replaceAllUsesWith(outTensor, existingOut);
                    builder.removeNode(op);
                    if (graph.hasNode(outTensor.id) && outTensor.outgoers.length === 0) {
                        builder.removeNode(outTensor);
                    }
                    commitOptimizationPatch(builder, historyManager, {
                        passName: this.name,
                        sourceNodeIds: [opId],
                        sourceOpTypes: [opType],
                    });
                }
                changed = true;
            } else {
                seenExprs.set(key, outTensor);
            }
        }

        if (batchMode && deferredRemovals.length > 0) {
            const batchBuilder = createOptimizationBuilder(
                graph,
                "CSE_batch",
                "Remove deduplicated ops",
                "cse",
                false,
            );
            batchBuilder.removeNodes(deferredRemovals);
        }

        return changed;
    }

    private buildExpressionKey(op: OperationNode.Class): string {
        const rawInputIds = (op.getInputs() ?? []).map((inp) => inp.id);
        const inputIds =
            COMMUTATIVE_BINARY_OPS.has(op.type) && rawInputIds.length === 2
                ? [...rawInputIds].sort()
                : rawInputIds;
        const attrJson = JSON.stringify(canonicalizeValue(op.attributes));
        return `${op.type}|${inputIds.join(",")}|${attrJson}`;
    }
}
