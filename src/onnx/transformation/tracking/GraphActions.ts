import type OnnxGraph from "../../ir/OnnxGraph.js";
import { getSubgraphMeta } from "../../ir/GraphBuilder.js";
import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import OnnxEdge from "../../ir/OnnxEdge.js";
import OperationNode from "../../ir/OperationNode.js";
import TensorNode from "../../ir/TensorNode.js";
import ConstantNode from "../../ir/ConstantNode.js";
import type {
    AttributeMap,
    AttributeProto,
    DataType,
    KnownShape,
    Shape,
    TensorProto,
    ValueNode,
} from "../../ir/OnnxTypes.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";

/** * Represents an atomic change to the graph.
 * Can be serialized to JSON for history exports.
 */
export interface GraphAction {
    readonly type: "ADD_NODE" | "REMOVE_NODE" | "ADD_EDGE" | "REMOVE_EDGE" | "UPDATE_NODE_INPUTS";
    apply(graph: OnnxGraph.Class): void;
    revert(graph: OnnxGraph.Class): void;
}

// ------------------------------------------------------------------
// 1. ADD / REMOVE EDGE ACTIONS
// ------------------------------------------------------------------

export class AddEdgeAction implements GraphAction {
    public readonly type = "ADD_EDGE";
    constructor(
        public readonly sourceId: string,
        public readonly targetId: string,
        public readonly literalType: DataType,
        public readonly shape: KnownShape,
    ) {}

    apply(graph: OnnxGraph.Class): void {
        const source = graph.getNodeById(this.sourceId);
        const target = graph.getNodeById(this.targetId);
        if (source && target) {
            graph.addEdge(source, target).init(new OnnxEdge.Builder(this.literalType, this.shape));
        }
    }

    revert(graph: OnnxGraph.Class): void {
        const edge = graph.getEdge(this.sourceId, this.targetId);
        if (edge) edge.remove();
    }
}

export class RemoveEdgeAction implements GraphAction {
    public readonly type = "REMOVE_EDGE";
    constructor(
        public readonly sourceId: string,
        public readonly targetId: string,
        public readonly literalType: DataType,
        public readonly shape: KnownShape | Shape,
    ) {}

    apply(graph: OnnxGraph.Class): void {
        const edge = graph.getEdge(this.sourceId, this.targetId);
        if (edge) edge.remove();
    }

    revert(graph: OnnxGraph.Class): void {
        const source = graph.getNodeById(this.sourceId);
        const target = graph.getNodeById(this.targetId);
        if (source && target) {
            graph.addEdge(source, target).init(new OnnxEdge.Builder(this.literalType, this.shape));
        }
    }
}

// ------------------------------------------------------------------
// 2. ADD / REMOVE NODE ACTIONS (Requires Node State Snapshots)
// ------------------------------------------------------------------

export type NodeSnapshot =
    | {
          kind: "TensorNode";
          id: string;
          literalType: DataType;
          shape: KnownShape | Shape;
          tensorType: TensorNode.TensorKind;
          extraAttrs?: AttributeProto[] | undefined;
          metadata?: AttributeMap;
      }
    | {
          kind: "RegionArgumentNode";
          id: string;
          index: number;
          originalName: string;
          literalType: DataType;
          shape: KnownShape | Shape;
      }
    | {
          kind: "ConstantNode";
          id: string;
          proto: TensorProto;
          isInput: boolean;
          metadata?: AttributeMap;
      }
    | {
          kind: "OperationNode";
          id: string;
          opType: string;
          attributes: AttributeMap;
          inputs: string[];
          regions: OnnxGraph.Class[];
          metadata?: AttributeMap;
      };

export type EdgeSnapshot = {
    literalType: DataType;
    shape: KnownShape | Shape;
};

function resolveValueNode(node: BaseNode.Class | undefined): ValueNode | undefined {
    if (node === undefined) return undefined;
    if (node.is(TensorNode)) return node.as(TensorNode);
    if (node.is(ConstantNode)) return node.as(ConstantNode);
    if (node.is(RegionArgumentNode)) return node.as(RegionArgumentNode);
    return undefined;
}

export function restoreSnapshot(graph: OnnxGraph.Class, snap: NodeSnapshot): BaseNode.Class {
    if (snap.kind === "TensorNode") {
        return graph
            .addNode(snap.id)
            .init(
                new TensorNode.Builder(
                    snap.literalType,
                    snap.shape,
                    snap.tensorType,
                    snap.extraAttrs,
                    snap.metadata,
                ),
            );
    } else if (snap.kind === "ConstantNode") {
        return graph
            .addNode(snap.id)
            .init(new ConstantNode.Builder(snap.proto, snap.isInput, snap.metadata));
    } else if (snap.kind === "OperationNode") {
        // Re-resolve typed ValueNode inputs from the graph using their string IDs
        const resolvedInputs = snap.inputs
            .map((id) => resolveValueNode(findNodeRecursively(graph, id)))
            .filter((n): n is ValueNode => n !== undefined);
        return graph
            .addNode(snap.id)
            .init(
                new OperationNode.Builder(
                    snap.opType,
                    resolvedInputs,
                    snap.attributes,
                    snap.regions,
                    snap.metadata,
                ),
            );
    } else {
        return graph
            .addNode(snap.id)
            .init(
                new RegionArgumentNode.Builder(
                    snap.index,
                    snap.originalName,
                    snap.literalType,
                    snap.shape,
                ),
            );
    }
    //throw new Error(`Cannot restore unknown snapshot kind: ${snap.kind}`);
}

export class AddNodeAction implements GraphAction {
    public readonly type = "ADD_NODE";
    constructor(public readonly snapshot: NodeSnapshot) {}

    apply(graph: OnnxGraph.Class): void {
        restoreSnapshot(graph, this.snapshot);
    }

    revert(graph: OnnxGraph.Class): void {
        graph.getNodeById(this.snapshot.id)?.remove();
    }
}

export class RemoveNodeAction implements GraphAction {
    public readonly type = "REMOVE_NODE";
    constructor(public readonly snapshot: NodeSnapshot) {}

    apply(graph: OnnxGraph.Class): void {
        graph.getNodeById(this.snapshot.id)?.remove();
    }

    revert(graph: OnnxGraph.Class): void {
        restoreSnapshot(graph, this.snapshot);
    }
}

export function findNodeRecursively(g: OnnxGraph.Class, id: string): BaseNode.Class | undefined {
    let n = g.getNodeById(id);
    if (n) return n;
    const meta = getSubgraphMeta(g);
    if (!meta.hasNestedRegions) return undefined;
    for (const op of meta.regionOps) {
        if (!g.hasNode(op.id)) continue;
        for (const sub of op.regions) {
            n = findNodeRecursively(sub as OnnxGraph.Class, id);
            if (n) return n;
        }
    }
    return undefined;
}

const patchTargetGraphs = new WeakMap<MutationPatch, OnnxGraph.Class>();

/** Associates a `MutationPatch` with the exact graph/region it mutated (without affecting JSON serialization). */
export function setPatchTargetGraph(patch: MutationPatch, graph: OnnxGraph.Class): void {
    patchTargetGraphs.set(patch, graph);
}

/** Returns the direct graph/region mutated by `patch`, if recorded. */
export function getPatchTargetGraph(patch: MutationPatch): OnnxGraph.Class | undefined {
    return patchTargetGraphs.get(patch);
}

export class UpdateNodeInputsAction implements GraphAction {
    public readonly type = "UPDATE_NODE_INPUTS";
    constructor(
        public readonly nodeId: string,
        public readonly oldInputs: string[],
        public readonly newInputs: string[],
    ) {}

    apply(graph: OnnxGraph.Class): void {
        const node = findNodeRecursively(graph, this.nodeId)?.tryAs(OperationNode);
        if (node) {
            const resolved = this.newInputs
                .map((id) => resolveValueNode(findNodeRecursively(graph, id)))
                .filter((n): n is ValueNode => n !== undefined);
            node.setInputs(resolved);
        }
    }

    revert(graph: OnnxGraph.Class): void {
        const node = findNodeRecursively(graph, this.nodeId)?.tryAs(OperationNode);
        if (node) {
            const resolved = this.oldInputs
                .map((id) => resolveValueNode(findNodeRecursively(graph, id)))
                .filter((n): n is ValueNode => n !== undefined);
            node.setInputs(resolved);
        }
    }
}

// ------------------------------------------------------------------
// 3. THE MUTATION PATCH
// ------------------------------------------------------------------

/** Optional compiler provenance metadata attached to a `MutationPatch`. */
export interface PatchMetadata {
    readonly passName?: string;
    readonly recipeName?: string;
    readonly sourceNodeIds?: readonly string[];
    readonly sourceOpTypes?: readonly string[];
}

export class MutationPatch {
    constructor(
        public readonly opportunityId: string,
        public readonly description: string,
        public readonly actions: GraphAction[],
        public readonly meta?: PatchMetadata,
    ) {}

    public apply(graph: OnnxGraph.Class): void {
        // Redo applies forward
        for (const action of this.actions) {
            action.apply(graph);
        }
    }

    public revert(graph: OnnxGraph.Class): void {
        // Undo MUST apply in exactly reverse order (e.g., remove edges before removing nodes)
        for (let i = this.actions.length - 1; i >= 0; i--) {
            this.actions[i].revert(graph);
        }
    }

    /** Returns IDs of all nodes created by this patch. */
    public getAddedNodeIds(): string[] {
        const ids: string[] = [];
        for (const action of this.actions) {
            if (action instanceof AddNodeAction) {
                ids.push(action.snapshot.id);
            }
        }
        return ids;
    }

    /** Returns IDs of all nodes removed by this patch. */
    public getRemovedNodeIds(): string[] {
        const ids: string[] = [];
        for (const action of this.actions) {
            if (action instanceof RemoveNodeAction) {
                ids.push(action.snapshot.id);
            }
        }
        return ids;
    }

    /** Returns IDs of existing nodes whose inputs or incident edges were modified by this patch. */
    public getModifiedNodeIds(): string[] {
        const added = new Set(this.getAddedNodeIds());
        const removed = new Set(this.getRemovedNodeIds());
        const modified = new Set<string>();

        for (const action of this.actions) {
            if (action instanceof UpdateNodeInputsAction) {
                if (!added.has(action.nodeId) && !removed.has(action.nodeId)) {
                    modified.add(action.nodeId);
                }
            } else if (action instanceof AddEdgeAction || action instanceof RemoveEdgeAction) {
                if (!added.has(action.sourceId) && !removed.has(action.sourceId)) {
                    modified.add(action.sourceId);
                }
                if (!added.has(action.targetId) && !removed.has(action.targetId)) {
                    modified.add(action.targetId);
                }
            }
        }

        return Array.from(modified);
    }

    /** Returns the full set of node IDs created, removed, or modified by this patch. */
    public getTouchedNodeIds(): Set<string> {
        const touched = new Set<string>();
        for (const action of this.actions) {
            if (action instanceof AddNodeAction || action instanceof RemoveNodeAction) {
                touched.add(action.snapshot.id);
            } else if (action instanceof UpdateNodeInputsAction) {
                touched.add(action.nodeId);
                for (const id of action.oldInputs) touched.add(id);
                for (const id of action.newInputs) touched.add(id);
            } else if (action instanceof AddEdgeAction || action instanceof RemoveEdgeAction) {
                touched.add(action.sourceId);
                touched.add(action.targetId);
            }
        }
        return touched;
    }

    /**
     * Returns the set of node IDs whose net existence or internal state (inputs) is mutated
     * by this patch (net-created nodes, net-removed nodes, and pre-existing ops modified by
     * `UpdateNodeInputsAction`). Excludes pre-existing read-only fan-out inputs and transient
     * scratch nodes that were both created and removed within the same patch.
     */
    public getOwnedNodeIds(): Set<string> {
        const added = new Set<string>();
        const removed = new Set<string>();
        const updated = new Set<string>();
        for (const action of this.actions) {
            if (action instanceof AddNodeAction) {
                added.add(action.snapshot.id);
            } else if (action instanceof RemoveNodeAction) {
                removed.add(action.snapshot.id);
            } else if (action instanceof UpdateNodeInputsAction) {
                updated.add(action.nodeId);
            }
        }
        const owned = new Set<string>();
        for (const id of added) {
            if (!removed.has(id)) owned.add(id);
        }
        for (const id of removed) {
            if (!added.has(id)) owned.add(id);
        }
        for (const id of updated) {
            if (!added.has(id) && !removed.has(id)) owned.add(id);
        }
        return owned;
    }

    /**
     * Returns IDs of transient scratch nodes that were both created and removed within this
     * patch (net effect: absent before and absent after the patch).
     */
    private getEphemeralNodeIds(): Set<string> {
        const added = new Set<string>();
        const ephemeral = new Set<string>();
        for (const action of this.actions) {
            if (action instanceof AddNodeAction) {
                added.add(action.snapshot.id);
            } else if (action instanceof RemoveNodeAction && added.has(action.snapshot.id)) {
                ephemeral.add(action.snapshot.id);
            }
        }
        return ephemeral;
    }

    /** Returns directed edge keys (`sourceId -> targetId`) added or removed on non-ephemeral nodes. */
    public getWrittenEdgeKeys(): Set<string> {
        const ephemeral = this.getEphemeralNodeIds();
        const keys = new Set<string>();
        for (const action of this.actions) {
            if (action instanceof AddEdgeAction || action instanceof RemoveEdgeAction) {
                if (ephemeral.has(action.sourceId) || ephemeral.has(action.targetId)) continue;
                keys.add(`${action.sourceId}->${action.targetId}`);
            }
        }
        return keys;
    }

    /**
     * Returns all nested control-flow region subgraphs owned by `OperationNode`s created
     * or removed by this patch.
     */
    public getOwnedRegions(): Set<OnnxGraph.Class> {
        const regions = new Set<OnnxGraph.Class>();
        const collectSubgraphs = (graph: OnnxGraph.Class): void => {
            if (regions.has(graph)) return;
            regions.add(graph);
            const meta = getSubgraphMeta(graph);
            if (!meta.hasNestedRegions) return;
            for (const op of meta.regionOps) {
                for (const sub of op.regions) {
                    collectSubgraphs(sub as OnnxGraph.Class);
                }
            }
        };
        for (const action of this.actions) {
            if (
                (action instanceof AddNodeAction || action instanceof RemoveNodeAction) &&
                action.snapshot.kind === "OperationNode"
            ) {
                for (const sub of action.snapshot.regions) {
                    collectSubgraphs(sub);
                }
            }
        }
        return regions;
    }

    /**
     * Returns `true` when `laterPatch` depends on or conflicts with this patch such that
     * selectively reverting this patch while keeping `laterPatch` applied would be unsafe.
     *
     * Allows independent patches that merely read the same shared fan-out input/constant
     * or reuse transient scratch IDs to commute cleanly, while catching RAW, WAR, WAW,
     * live ID collisions, edge collisions, and nested-region parent/child dependencies.
     */
    public conflictsWith(laterPatch: MutationPatch): boolean {
        const earlierEphemeral = this.getEphemeralNodeIds();
        const laterEphemeral = laterPatch.getEphemeralNodeIds();

        const earlierOwned = this.getOwnedNodeIds();
        const laterTouched = laterPatch.getTouchedNodeIds();
        for (const id of earlierOwned) {
            if (!laterEphemeral.has(id) && laterTouched.has(id)) return true;
        }

        const laterOwned = laterPatch.getOwnedNodeIds();
        const earlierTouched = this.getTouchedNodeIds();
        for (const id of laterOwned) {
            if (!earlierEphemeral.has(id) && earlierTouched.has(id)) return true;
        }

        // Reverting this patch temporarily recreates its ephemeral scratch IDs: block if
        // `laterPatch` left a live node with the same ID in the graph.
        if (earlierEphemeral.size > 0) {
            for (const id of laterPatch.getAddedNodeIds()) {
                if (!laterEphemeral.has(id) && earlierEphemeral.has(id)) return true;
            }
        }

        const earlierEdges = this.getWrittenEdgeKeys();
        const laterEdges = laterPatch.getWrittenEdgeKeys();
        for (const edgeKey of earlierEdges) {
            if (laterEdges.has(edgeKey)) return true;
        }

        const laterTargetGraph = getPatchTargetGraph(laterPatch);
        if (laterTargetGraph !== undefined && this.getOwnedRegions().has(laterTargetGraph)) {
            return true;
        }
        const earlierTargetGraph = getPatchTargetGraph(this);
        if (
            earlierTargetGraph !== undefined &&
            laterPatch.getOwnedRegions().has(earlierTargetGraph)
        ) {
            return true;
        }

        return false;
    }

    /** Resolves predecessor operation node IDs & op types replaced by this patch. */
    public getResolvedSources(): { sourceNodeIds: string[]; sourceOpTypes: string[] } {
        const removedOpIds: string[] = [];
        const removedOpTypes: string[] = [];

        for (const action of this.actions) {
            if (action instanceof RemoveNodeAction && action.snapshot.kind === "OperationNode") {
                removedOpIds.push(action.snapshot.id);
                removedOpTypes.push(action.snapshot.opType);
            }
        }

        const sourceNodeIds =
            this.meta?.sourceNodeIds !== undefined && this.meta.sourceNodeIds.length > 0
                ? [...this.meta.sourceNodeIds]
                : removedOpIds;
        const sourceOpTypes =
            this.meta?.sourceOpTypes !== undefined && this.meta.sourceOpTypes.length > 0
                ? [...this.meta.sourceOpTypes]
                : removedOpTypes;

        return { sourceNodeIds, sourceOpTypes };
    }
}
