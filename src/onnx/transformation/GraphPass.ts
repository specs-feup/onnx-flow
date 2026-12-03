import type OnnxGraph from "../ir/OnnxGraph.js";
import { getSubgraphMeta } from "../ir/GraphBuilder.js";
import type { HistoryManager } from "./tracking/HistoryManager.js";
import type { TransformationOpportunity } from "./TransformationOpportunity.js";

/**
 * Contract for a single compiler pass over an `OnnxGraph`.
 * Passes return `true` when they mutate the graph so `PassManager` can
 * detect convergence during fixed-point iteration.
 */
export interface GraphPass {
    readonly name: string;

    /**
     * Executes the pass on `graph`, optionally recording reversible patches into `historyManager`.
     * @returns `true` if the graph was mutated, `false` otherwise.
     */
    run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean;
}

/**
 * Optional extension of `GraphPass` for decision-point passes that can expose atomic,
 * non-mutating `TransformationOpportunity` candidates for interactive exploration or
 * design-space search (DSE) in addition to batch `run()`.
 */
export interface DiscoverableGraphPass extends GraphPass {
    /**
     * Inspects `graph` without mutating it and returns all currently applicable
     * atomic transformation opportunities.
     */
    findOpportunities(graph: OnnxGraph.Class): TransformationOpportunity[];
}

/** Type guard checking whether `pass` implements `DiscoverableGraphPass`. */
export function isDiscoverableGraphPass(pass: GraphPass): pass is DiscoverableGraphPass {
    return typeof (pass as Partial<DiscoverableGraphPass>).findOpportunities === "function";
}

/**
 * Optional abstract base class for `GraphPass` implementations that need
 * recursive traversal into nested control-flow regions (`Loop`, `If`, `Scan`).
 */
export abstract class BaseGraphPass implements GraphPass {
    public abstract readonly name: string;

    public abstract run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean;

    /** Runs this pass recursively over every child region of operations in `graph`. */
    protected runOnRegions(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        let changed = false;
        const meta = getSubgraphMeta(graph);
        if (!meta.hasNestedRegions) return false;
        for (const op of [...meta.regionOps]) {
            if (!graph.hasNode(op.id)) continue;
            for (const region of op.regions) {
                if (this.run(region, historyManager)) {
                    changed = true;
                }
            }
        }
        return changed;
    }
}
