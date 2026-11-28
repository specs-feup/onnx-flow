import type OnnxGraph from "../ir/OnnxGraph.js";

/**
 * Structural summary metrics for an `OnnxGraph` including all nested control-flow regions.
 */
export interface GraphMetrics {
    /** Total operation nodes across the top-level graph and all nested regions. */
    readonly totalOps: number;
    /** Operation nodes at depth 0 (top-level graph only). */
    readonly topLevelOps: number;
    /** Total `Loop` operations across all nesting depths. */
    readonly loopCount: number;
    /** Maximum control-flow `Loop` nesting depth (`0` if no loops exist). */
    readonly maxLoopDepth: number;
    /** Total nested control-flow regions (`Loop`/`If`/`Scan` subgraphs). */
    readonly regionCount: number;
    /** Total graph nodes (operations, tensors, constants, region args) across all regions. */
    readonly nodeCount: number;
    /** Total edges across all regions. */
    readonly edgeCount: number;
    /** Operation counts keyed by ONNX `opType` across all regions. */
    readonly opCountsByType: Readonly<Record<string, number>>;
}

/**
 * Collects structural operation, loop-nesting, node, and edge metrics recursively
 * across `graph` and all nested control-flow regions.
 */
export function collectGraphMetrics(graph: OnnxGraph.Class): GraphMetrics {
    let totalOps = 0;
    let loopCount = 0;
    let maxLoopDepth = 0;
    let regionCount = 0;
    let nodeCount = 0;
    let edgeCount = 0;
    const opCountsByType: Record<string, number> = {};

    const visit = (g: OnnxGraph.Class, depth: number): void => {
        nodeCount += g.nodes.length;
        edgeCount += g.edges.length;
        if (depth > maxLoopDepth) {
            maxLoopDepth = depth;
        }
        for (const op of g.getOperationNodes()) {
            totalOps++;
            opCountsByType[op.type] = (opCountsByType[op.type] ?? 0) + 1;
            if (op.type === "Loop") {
                loopCount++;
            }
            for (const region of op.regions) {
                regionCount++;
                visit(region, op.type === "Loop" ? depth + 1 : depth);
            }
        }
    };

    const topLevelOps = graph.getOperationNodes().toArray().length;
    visit(graph, 0);

    return {
        totalOps,
        topLevelOps,
        loopCount,
        maxLoopDepth,
        regionCount,
        nodeCount,
        edgeCount,
        opCountsByType,
    };
}
