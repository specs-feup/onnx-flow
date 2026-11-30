import { GraphBuilder, getDirectReplaceSources, getSubgraphMeta } from "../../ir/GraphBuilder.js";
import type Node from "@specs-feup/flow/graph/Node";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import OnnxEdge from "../../ir/OnnxEdge.js";
import type { DataType, KnownShape, ValueNode } from "../../ir/OnnxTypes.js";
import type { GraphAction, NodeSnapshot, PatchMetadata } from "./GraphActions.js";
import {
    AddNodeAction,
    RemoveNodeAction,
    AddEdgeAction,
    RemoveEdgeAction,
    MutationPatch,
    setPatchTargetGraph,
    UpdateNodeInputsAction,
} from "./GraphActions.js";
import { isOnnxNode, asOnnxNode } from "../../utils/index.js";
import OperationNode from "../../ir/OperationNode.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";

export class TrackedGraphBuilder extends GraphBuilder {
    private actions: GraphAction[] = [];

    constructor(
        graph: OnnxGraph.Class,
        public readonly opportunityId: string,
        public readonly description: string,
        scopeTag: string = "",
    ) {
        super(graph, scopeTag);
    }

    // --- NODE INTERCEPTORS ---
    override addNode<
        T extends BaseNode.Class,
        D extends BaseNode.Data,
        S extends BaseNode.ScratchData,
    >(nodeId: string, builder: Node.Builder<D, S>): T {
        const node = super.addNode<T, D, S>(nodeId, builder);
        // Snapshot it immediately after creation so we know how to recreate it
        const snapshot = this.cloneNodeState(node);
        this.actions.push(new AddNodeAction(snapshot));
        return node;
    }

    override removeNode(node: BaseNode.Class): void {
        this.removeNodes([node]);
    }

    override removeNodes(nodes: readonly BaseNode.Class[]): void {
        const liveNodes: BaseNode.Class[] = [];
        const seenNodeIds = new Set<string>();
        const seenEdgeIds = new Set<string>();

        for (const node of nodes) {
            if (seenNodeIds.has(node.id) || !this.graph.hasNode(node.id)) continue;
            seenNodeIds.add(node.id);
            liveNodes.push(node);
        }
        if (liveNodes.length === 0) return;

        // Record edge removals first so reverse undo restores all nodes before edges
        for (const node of liveNodes) {
            for (const edge of node.incomers) {
                if (!seenEdgeIds.has(edge.id) && edge.is(OnnxEdge)) {
                    seenEdgeIds.add(edge.id);
                    const oe = edge.as(OnnxEdge);
                    this.actions.push(
                        new RemoveEdgeAction(oe.source.id, oe.target.id, oe.literalType, oe.shape),
                    );
                }
            }
            for (const edge of node.outgoers) {
                if (!seenEdgeIds.has(edge.id) && edge.is(OnnxEdge)) {
                    seenEdgeIds.add(edge.id);
                    const oe = edge.as(OnnxEdge);
                    this.actions.push(
                        new RemoveEdgeAction(oe.source.id, oe.target.id, oe.literalType, oe.shape),
                    );
                }
            }
        }

        const snapshots = liveNodes.map((n) => this.cloneNodeState(n));
        super.removeNodes(liveNodes);
        for (const snapshot of snapshots) {
            this.actions.push(new RemoveNodeAction(snapshot));
        }
    }

    override replaceAllUsesWith(
        oldNode: ValueNode,
        newNode: ValueNode,
        deferredRemovals?: BaseNode.Class[],
    ): void {
        const affectedOps: { op: OperationNode.Class; oldInputs: string[] }[] = [];

        const matchesOld = (input: ValueNode): boolean =>
            input.id === oldNode.id ||
            (input.is(RegionArgumentNode) &&
                input.as(RegionArgumentNode).originalName === oldNode.id);

        const findAffected = (g: OnnxGraph.Class) => {
            const directSources = getDirectReplaceSources(g, this.graph, oldNode);

            const candidateOps = new Set<OperationNode.Class>();
            for (const src of directSources) {
                for (const op of src.outgoers.targets.filterIs(OperationNode)) {
                    candidateOps.add(op);
                }
            }
            for (const op of candidateOps) {
                const currentInputs = op.getInputs() ?? [];
                if (currentInputs.some(matchesOld)) {
                    affectedOps.push({
                        op,
                        oldInputs: currentInputs.map((n) => n.id),
                    });
                }
            }
            const gMeta = getSubgraphMeta(g);
            if (gMeta.hasNestedRegions) {
                for (const op of gMeta.regionOps) {
                    if (!g.hasNode(op.id)) continue;
                    for (const sub of op.regions) {
                        const subGraph = sub as OnnxGraph.Class;
                        const subMeta = getSubgraphMeta(subGraph);
                        if (
                            !subMeta.hasNestedRegions &&
                            !subGraph.hasNode(oldNode.id) &&
                            !subMeta.renamedArgsByOriginalName.has(oldNode.id)
                        ) {
                            continue;
                        }
                        findAffected(subGraph);
                    }
                }
            }
        };
        findAffected(this.graph);

        for (const { op, oldInputs } of affectedOps) {
            const newInputs = oldInputs.map((id) => (id === oldNode.id ? newNode.id : id));
            this.actions.push(new UpdateNodeInputsAction(op.id, oldInputs, newInputs));
        }

        super.replaceAllUsesWith(oldNode, newNode, deferredRemovals);
    }

    // --- EDGE INTERCEPTORS ---

    override addEdge(
        source: BaseNode.Class,
        target: BaseNode.Class,
        literalType: DataType,
        shape: KnownShape,
    ): OnnxEdge.Class {
        const edge = super.addEdge(source, target, literalType, shape);
        this.actions.push(new AddEdgeAction(source.id, target.id, literalType, shape));
        return edge;
    }

    override removeEdge(edge: OnnxEdge.Class): void {
        this.actions.push(
            new RemoveEdgeAction(edge.source.id, edge.target.id, edge.literalType, edge.shape),
        );
        super.removeEdge(edge);
    }

    override updateOpInputs(op: OperationNode.Class, newInputs: ValueNode[]): void {
        const oldInputIds = (op.getInputs() ?? []).map((n) => n.id);
        const newInputIds = newInputs.map((n) => n.id);
        this.actions.push(new UpdateNodeInputsAction(op.id, oldInputIds, newInputIds));
        super.updateOpInputs(op, newInputs);
    }

    // --- PATCH COMMIT ---

    public commitPatch(meta?: PatchMetadata): MutationPatch {
        const patch = new MutationPatch(
            this.opportunityId,
            this.description,
            [...this.actions],
            meta,
        );
        setPatchTargetGraph(patch, this.graph);
        this.actions = []; // Clear the buffer
        return patch;
    }

    // --- SNAPSHOT SERIALIZATION ---

    /**
     * Extracts all raw data necessary to completely rebuild a node from scratch.
     */
    private cloneNodeState(node: BaseNode.Class): NodeSnapshot {
        if (isOnnxNode(node)) {
            return asOnnxNode(node).toSnapshot();
        }
        throw new Error(`Unsupported node type for snapshotting: ${node.id}`);
    }
}
