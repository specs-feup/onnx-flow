import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import { BaseGraphPass } from "../GraphPass.js";
import TensorNode from "../../ir/TensorNode.js";
import ConstantNode from "../../ir/ConstantNode.js";
import OperationNode from "../../ir/OperationNode.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    collectCapturedIds,
    commitOptimizationPatch,
    createOptimizationBuilder,
} from "./OptimizationUtils.js";

/** Removes unreachable intermediate tensors, orphan constants, and dead operations recursively. */
export class DeadCodeEliminationPass extends BaseGraphPass {
    public override readonly name = "DeadCodeElimination";

    constructor(private readonly trackHistory: boolean = false) {
        super();
    }

    public override run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        // First run DCE inside nested regions so dead captures inside regions are pruned before outer DCE
        let changed = this.runOnRegions(graph, historyManager);

        const capturedIds = collectCapturedIds(graph);

        // Fast-path when history tracking is disabled: compute the full dead set in JS in O(N + E)
        // and execute ONE batch Cytoscape removal instead of thousands of individual pool splices.
        if (!this.trackHistory || historyManager === undefined) {
            const deadNodes = this.collectDeadNodesBatch(graph, capturedIds);
            if (deadNodes.length > 0) {
                createOptimizationBuilder(
                    graph,
                    "DCE_batch",
                    "Remove dead nodes",
                    "dce",
                    false,
                ).removeNodes(deadNodes);
                changed = true;
            }
            return changed;
        }

        // O(N + E) tracked worklist queue when reversible history is enabled.
        const worklist: BaseNode.Class[] = graph.nodes.toArray();
        const inQueue = new Set<string>(worklist.map((n) => n.id));
        const enqueue = (node: BaseNode.Class): void => {
            if (!inQueue.has(node.id) && graph.hasNode(node.id)) {
                inQueue.add(node.id);
                worklist.push(node);
            }
        };

        while (worklist.length > 0) {
            const node = worklist.pop()!;
            inQueue.delete(node.id);
            if (!graph.hasNode(node.id)) continue;

            // Never remove nodes implicitly captured by nested Loop / If / Scan regions
            if (capturedIds.has(node.id)) continue;

            // Never remove the main graph's explicit inputs or outputs
            if (node.is(TensorNode)) {
                const tn = node.as(TensorNode);
                if (tn.type === "input" || tn.type === "output") continue;
                // Only remove an unconsumed intermediate tensor if it has no live producer op
                // (e.g. orphaned tensor; op outputs are removed together with their producer op
                // so multi-output ops like Loop/Split never lose positional output tensors)
                if (tn.outgoers.length === 0 && tn.incomers.length === 0) {
                    const builder = createOptimizationBuilder(
                        graph,
                        `DCE_${tn.id}`,
                        `Remove dead tensor '${tn.id}'`,
                        "dce",
                        this.trackHistory,
                        historyManager,
                    );
                    builder.removeNode(tn);
                    commitOptimizationPatch(builder, historyManager, {
                        passName: this.name,
                        sourceNodeIds: [tn.id],
                    });
                    changed = true;
                }
                continue;
            }

            if (node.is(ConstantNode)) {
                if (node.outgoers.length === 0) {
                    const builder = createOptimizationBuilder(
                        graph,
                        `DCE_${node.id}`,
                        `Remove orphan constant '${node.id}'`,
                        "dce",
                        this.trackHistory,
                        historyManager,
                    );
                    builder.removeNode(node);
                    commitOptimizationPatch(builder, historyManager, {
                        passName: this.name,
                        sourceNodeIds: [node.id],
                    });
                    changed = true;
                }
                continue;
            }

            if (node.is(OperationNode)) {
                const op = node.as(OperationNode);
                const outputs = op.getOutputs();
                const allOutputsDead = outputs.every(
                    (out) =>
                        !capturedIds.has(out.id) &&
                        out.outgoers.length === 0 &&
                        (!out.is(TensorNode) ||
                            (out.as(TensorNode).type !== "input" &&
                                out.as(TensorNode).type !== "output")),
                );
                if (allOutputsDead) {
                    const opId = op.id;
                    const opType = op.type;
                    // Collect predecessor candidates (inputs + their producer ops) before deleting `op`
                    const predCandidates: BaseNode.Class[] = [];
                    for (const inp of op.getInputs() ?? []) {
                        if (graph.hasNode(inp.id)) {
                            predCandidates.push(inp);
                            if (inp.is(TensorNode)) {
                                for (const edge of inp.incomers) {
                                    predCandidates.push(edge.source);
                                }
                            }
                        }
                    }

                    const builder = createOptimizationBuilder(
                        graph,
                        `DCE_${opId}`,
                        `Remove dead ${opType} '${opId}'`,
                        "dce",
                        this.trackHistory,
                        historyManager,
                    );
                    builder.removeNode(op);
                    for (const out of outputs) {
                        if (graph.hasNode(out.id)) builder.removeNode(out);
                    }
                    commitOptimizationPatch(builder, historyManager, {
                        passName: this.name,
                        sourceNodeIds: [opId],
                        sourceOpTypes: [opType],
                    });
                    changed = true;

                    for (const pred of predCandidates) {
                        enqueue(pred);
                    }
                }
            }
        }

        return changed;
    }

    /**
     * Computes all dead operations, orphaned intermediate tensors, and unused constants
     * using an O(N + E) reverse-liveness worklist without mutating Cytoscape per node.
     */
    private collectDeadNodesBatch(
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
    ): BaseNode.Class[] {
        const allNodes = graph.nodes.toArray();
        const nodeById = new Map<string, BaseNode.Class>();
        const liveOutCount = new Map<string, number>();
        const inNeighbors = new Map<string, string[]>();

        for (const n of allNodes) {
            nodeById.set(n.id, n);
            let outDeg = 0;
            for (const e of n.outgoers) {
                if (nodeById.has(e.target.id) || graph.hasNode(e.target.id)) {
                    outDeg++;
                }
            }
            liveOutCount.set(n.id, outDeg);
            const ins: string[] = [];
            for (const e of n.incomers) {
                ins.push(e.source.id);
            }
            inNeighbors.set(n.id, ins);
        }

        const deadSet = new Set<string>();
        const worklist: string[] = allNodes.map((n) => n.id);
        const inQueue = new Set<string>(worklist);

        const markDead = (id: string): void => {
            if (deadSet.has(id)) return;
            deadSet.add(id);
            for (const predId of inNeighbors.get(id) ?? []) {
                const prev = liveOutCount.get(predId);
                if (prev !== undefined && prev > 0) {
                    liveOutCount.set(predId, prev - 1);
                }
                if (!deadSet.has(predId) && !inQueue.has(predId)) {
                    inQueue.add(predId);
                    worklist.push(predId);
                }
            }
        };

        while (worklist.length > 0) {
            const id = worklist.pop()!;
            inQueue.delete(id);
            if (deadSet.has(id) || capturedIds.has(id)) continue;

            const node = nodeById.get(id);
            if (node === undefined) continue;

            if (node.is(TensorNode)) {
                const tn = node.as(TensorNode);
                if (tn.type === "input" || tn.type === "output") continue;
                const outDeg = liveOutCount.get(id) ?? 0;
                const hasLiveProducer = (inNeighbors.get(id) ?? []).some((p) => !deadSet.has(p));
                if (outDeg === 0 && !hasLiveProducer) {
                    markDead(id);
                }
                continue;
            }

            if (node.is(ConstantNode)) {
                if ((liveOutCount.get(id) ?? 0) === 0) {
                    markDead(id);
                }
                continue;
            }

            if (node.is(OperationNode)) {
                const op = node.as(OperationNode);
                const outputs = op.getOutputs();
                const allOutputsDead = outputs.every(
                    (out) =>
                        !capturedIds.has(out.id) &&
                        (liveOutCount.get(out.id) ?? 0) === 0 &&
                        (!out.is(TensorNode) ||
                            (out.as(TensorNode).type !== "input" &&
                                out.as(TensorNode).type !== "output")),
                );
                if (allOutputsDead) {
                    // Mark outputs dead first so their producer edge count drops cleanly
                    for (const out of outputs) {
                        if (nodeById.has(out.id)) markDead(out.id);
                    }
                    markDead(id);
                }
            }
        }

        const result: BaseNode.Class[] = [];
        for (const id of deadSet) {
            const n = nodeById.get(id);
            if (n !== undefined) result.push(n);
        }
        return result;
    }
}
