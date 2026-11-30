import type OnnxGraph from "../../ir/OnnxGraph.js";
import ConstantNode from "../../ir/ConstantNode.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";
import TensorNode from "../../ir/TensorNode.js";
import { GraphBuilder, getSubgraphMeta } from "../../ir/GraphBuilder.js";
import type { ValueNode } from "../../ir/OnnxTypes.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import type { PatchMetadata } from "../tracking/GraphActions.js";

/**
 * Collects all node IDs referenced via implicit capture inside nested control-flow
 * regions (`Loop`, `If`, `Scan`) so optimization passes never remove or bypass them.
 */
export function collectCapturedIds(
    graph: OnnxGraph.Class,
    out: Set<string> = new Set<string>(),
): Set<string> {
    const meta = getSubgraphMeta(graph);
    if (!meta.hasNestedRegions) return out;
    for (const op of meta.regionOps) {
        if (!graph.hasNode(op.id)) continue;
        for (const region of op.regions) {
            for (const node of region.nodes) {
                if (node.is(RegionArgumentNode)) {
                    const arg = node.as(RegionArgumentNode);
                    out.add(arg.id);
                    out.add(arg.originalName);
                }
            }
            for (const innerOp of region.getOperationNodes()) {
                for (const inp of innerOp.getInputs() ?? []) {
                    if (!region.hasNode(inp.id)) {
                        out.add(inp.id);
                    }
                }
            }
            collectCapturedIds(region, out);
        }
    }
    return out;
}

/**
 * Returns `out` as a `TensorNode` if it is a safe-to-rewrite local intermediate tensor
 * (not a graph input/output and not captured by a nested region), otherwise `undefined`.
 */
export function asRewritableIntermediate(
    out: ValueNode | undefined,
    capturedIds: Set<string>,
): TensorNode.Class | undefined {
    if (out === undefined || !out.is(TensorNode)) return undefined;
    const tn = out.as(TensorNode);
    if (tn.type !== "intermediate") return undefined;
    if (capturedIds.has(tn.id)) return undefined;
    return tn;
}

/**
 * Removes an orphaned `ConstantNode` if it has no remaining consumers and is not captured.
 * Routes removal through `builder` when provided so tracked passes stay 100% reversible.
 */
export function cleanupOrphanConstant(
    node: ValueNode | undefined,
    graph: OnnxGraph.Class,
    capturedIds: Set<string>,
    builder?: GraphBuilder,
): void {
    if (
        node !== undefined &&
        node.is(ConstantNode) &&
        graph.hasNode(node.id) &&
        node.outgoers.length === 0 &&
        !capturedIds.has(node.id)
    ) {
        if (builder !== undefined) {
            builder.removeNode(node);
        } else {
            node.remove();
        }
    }
}

/**
 * Returns a `TrackedGraphBuilder` when `trackHistory` is enabled and `historyManager` is
 * present, otherwise returns a lightweight untracked `GraphBuilder`.
 */
export function createOptimizationBuilder(
    graph: OnnxGraph.Class,
    opportunityId: string,
    description: string,
    scopeTag: string,
    trackHistory: boolean,
    historyManager?: HistoryManager,
): GraphBuilder {
    if (trackHistory && historyManager !== undefined) {
        return new TrackedGraphBuilder(graph, opportunityId, description, scopeTag);
    }
    return new GraphBuilder(graph, scopeTag);
}

/**
 * Commits and pushes a `MutationPatch` if `builder` is a `TrackedGraphBuilder` and
 * `historyManager` is defined (no-op for untracked builders).
 */
export function commitOptimizationPatch(
    builder: GraphBuilder,
    historyManager?: HistoryManager,
    meta?: PatchMetadata,
): void {
    if (builder instanceof TrackedGraphBuilder && historyManager !== undefined) {
        historyManager.pushPatch(builder.commitPatch(meta));
    }
}
