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

        let removing = true;

        // Iterate until we reach a fixed point (removing a node might orphan its parents)
        while (removing) {
            removing = false;
            const nodes = graph.nodes.toArray();

            for (const node of nodes) {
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
                        removing = true;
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
                        removing = true;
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
                        removing = true;
                        changed = true;
                    }
                }
            }
        }

        return changed;
    }
}
