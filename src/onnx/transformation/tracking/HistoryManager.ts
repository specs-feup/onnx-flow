import fs from "fs";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import OperationNode from "../../ir/OperationNode.js";
import {
    AddNodeAction,
    findNodeRecursively,
    getPatchTargetGraph,
    UpdateNodeInputsAction,
    type MutationPatch,
} from "./GraphActions.js";
import {
    setNodeMetadataHistory,
    type NodeHistoryEntry,
    type NodeHistoryRole,
    type SelectiveUndoCheck,
} from "./NodeHistory.js";
import inferShapes from "../../schema/InferShapes.js";

/**
 * Manages the global transformation timeline (undo/redo) alongside a per-node
 * history and derivation lineage index, plus dependency-checked selective undo.
 */
export class HistoryManager {
    private undoStack: MutationPatch[] = [];
    private redoStack: MutationPatch[] = [];

    /** Direct history entries indexed by node ID. */
    private nodeHistoryIndex = new Map<string, NodeHistoryEntry[]>();
    /** Maps a source node ID to all node IDs directly created when transforming it. */
    private sourceToDerived = new Map<string, Set<string>>();
    /** Maps a created node ID back to the source node IDs it was derived from. */
    private derivedToSources = new Map<string, Set<string>>();

    constructor(private graph: OnnxGraph.Class) {}

    /**
     * Pushes a new mutation patch onto the history stack and indexes its per-node lineage.
     * This destroys any "redo" future, as we have branched into a new timeline.
     */
    public pushPatch(patch: MutationPatch): void {
        const stepIndex = this.undoStack.length;
        this.undoStack.push(patch);
        this.redoStack = [];
        this.indexPatch(patch, stepIndex);
        this.stampLiveNodeHistory(patch);
    }

    /**
     * Reverts the most recent transformation.
     * @returns The patch that was undone, or null if nothing to undo.
     */
    public undo(): MutationPatch | null {
        const patch = this.undoStack.pop();
        if (!patch) return null;

        const targetGraph = getPatchTargetGraph(patch) ?? this.graph;
        patch.revert(targetGraph);
        this.redoStack.push(patch);
        this.rebuildNodeIndices();

        inferShapes(this.graph);
        return patch;
    }

    /**
     * Re-applies the most recently undone transformation.
     * @returns The patch that was redone, or null if nothing to redo.
     */
    public redo(): MutationPatch | null {
        const patch = this.redoStack.pop();
        if (!patch) return null;

        const targetGraph = getPatchTargetGraph(patch) ?? this.graph;
        patch.apply(targetGraph);
        const stepIndex = this.undoStack.length;
        this.undoStack.push(patch);
        this.indexPatch(patch, stepIndex);
        this.stampLiveNodeHistory(patch);

        inferShapes(this.graph);
        return patch;
    }

    /**
     * Checks whether the patch at `stepIndex` can be safely undone out-of-order
     * without conflicting with any later patch in the timeline.
     */
    public canUndoStep(stepIndex: number): SelectiveUndoCheck {
        if (stepIndex < 0 || stepIndex >= this.undoStack.length) {
            return {
                canUndo: false,
                blockingStepIndices: [],
                reason: `Step index ${stepIndex} is out of bounds (0..${this.undoStack.length - 1}).`,
            };
        }

        const targetPatch = this.undoStack[stepIndex];
        const blocking: number[] = [];

        for (let j = stepIndex + 1; j < this.undoStack.length; j++) {
            if (targetPatch.conflictsWith(this.undoStack[j])) {
                blocking.push(j);
            }
        }

        if (blocking.length > 0) {
            return {
                canUndo: false,
                blockingStepIndices: blocking,
                reason:
                    `Cannot selectively undo step ${stepIndex} because later step(s) ` +
                    `[${blocking.join(", ")}] depend on nodes it touched.`,
            };
        }

        return { canUndo: true, blockingStepIndices: [] };
    }

    /**
     * Computes all later step indices (`> stepIndex`) that directly or transitively
     * depend on `stepIndex`, returned in ascending order.
     */
    public getDependentSteps(stepIndex: number): number[] {
        if (stepIndex < 0 || stepIndex >= this.undoStack.length) {
            return [];
        }

        const dependent = new Set<number>();
        const queue: number[] = [stepIndex];

        while (queue.length > 0) {
            const curr = queue.shift()!;
            const currPatch = this.undoStack[curr];
            for (let j = curr + 1; j < this.undoStack.length; j++) {
                if (!dependent.has(j) && currPatch.conflictsWith(this.undoStack[j])) {
                    dependent.add(j);
                    queue.push(j);
                }
            }
        }

        return Array.from(dependent).sort((a, b) => a - b);
    }

    /**
     * Selectively reverts the patch at `stepIndex` when no subsequent patch depends on
     * any node it touched. Throws an error if dependent later steps exist.
     */
    public undoStep(stepIndex: number): MutationPatch {
        const check = this.canUndoStep(stepIndex);
        if (!check.canUndo) {
            throw new Error(check.reason ?? `Cannot selectively undo step ${stepIndex}.`);
        }

        const [patch] = this.undoStack.splice(stepIndex, 1);
        const targetGraph = getPatchTargetGraph(patch) ?? this.graph;
        patch.revert(targetGraph);
        this.redoStack.push(patch);
        this.rebuildNodeIndices();

        inferShapes(this.graph);
        return patch;
    }

    /**
     * Selectively reverts `stepIndex` together with its transitive cone of later dependent
     * steps in reverse chronological order, leaving all unrelated steps intact.
     * @returns The reverted `MutationPatch`es in the order they were undone.
     */
    public undoStepCascade(stepIndex: number): MutationPatch[] {
        if (stepIndex < 0 || stepIndex >= this.undoStack.length) {
            throw new Error(
                `Step index ${stepIndex} is out of bounds (0..${this.undoStack.length - 1}).`,
            );
        }

        const toUndo = [stepIndex, ...this.getDependentSteps(stepIndex)].sort((a, b) => b - a);
        const reverted: MutationPatch[] = [];

        for (const idx of toUndo) {
            const [patch] = this.undoStack.splice(idx, 1);
            const targetGraph = getPatchTargetGraph(patch) ?? this.graph;
            patch.revert(targetGraph);
            this.redoStack.push(patch);
            reverted.push(patch);
        }

        this.rebuildNodeIndices();
        inferShapes(this.graph);
        return reverted;
    }

    /** Checks whether the most recent step touching `nodeId` can be selectively undone. */
    public canUndoNode(nodeId: string): SelectiveUndoCheck {
        const entries = this.nodeHistoryIndex.get(nodeId);
        if (!entries || entries.length === 0) {
            return {
                canUndo: false,
                blockingStepIndices: [],
                reason: `No recorded history steps found for node '${nodeId}'.`,
            };
        }
        const latestStep = entries[entries.length - 1].stepIndex;
        return this.canUndoStep(latestStep);
    }

    /**
     * Selectively undoes the most recent transformation step that created, modified,
     * or removed `nodeId`, provided no later step depends on it.
     */
    public undoNode(nodeId: string): MutationPatch {
        const entries = this.nodeHistoryIndex.get(nodeId);
        if (!entries || entries.length === 0) {
            throw new Error(`No recorded history steps found for node '${nodeId}'.`);
        }
        const latestStep = entries[entries.length - 1].stepIndex;
        return this.undoStep(latestStep);
    }

    /**
     * Selectively undoes the most recent transformation step touching `nodeId` along with
     * any later dependent steps, leaving unrelated branches intact.
     */
    public undoNodeCascade(nodeId: string): MutationPatch[] {
        const entries = this.nodeHistoryIndex.get(nodeId);
        if (!entries || entries.length === 0) {
            throw new Error(`No recorded history steps found for node '${nodeId}'.`);
        }
        const latestStep = entries[entries.length - 1].stepIndex;
        return this.undoStepCascade(latestStep);
    }

    /** Returns the full global history of applied transformations. */
    public getHistory(): MutationPatch[] {
        return this.undoStack;
    }

    /** Returns direct transformation events that created, modified, or removed `nodeId`. */
    public getNodeHistory(nodeId: string): readonly NodeHistoryEntry[] {
        return [...(this.nodeHistoryIndex.get(nodeId) ?? [])];
    }

    /**
     * Returns the full chronological derivation lineage leading up to `nodeId`,
     * including ancestor transformation steps across multi-pass lowerings.
     */
    public getNodeLineage(nodeId: string): readonly NodeHistoryEntry[] {
        const visitedNodes = new Set<string>();
        const queue: string[] = [nodeId];
        const byStep = new Map<number, NodeHistoryEntry>();

        while (queue.length > 0) {
            const curr = queue.shift()!;
            if (visitedNodes.has(curr)) continue;
            visitedNodes.add(curr);

            for (const entry of this.nodeHistoryIndex.get(curr) ?? []) {
                // Keep the entry closest to the queried node if the same step touched both
                if (!byStep.has(entry.stepIndex) || curr === nodeId) {
                    byStep.set(entry.stepIndex, entry);
                }
            }

            for (const srcId of this.derivedToSources.get(curr) ?? []) {
                if (!visitedNodes.has(srcId)) {
                    queue.push(srcId);
                }
            }
        }

        return Array.from(byStep.values()).sort((a, b) => a.stepIndex - b.stepIndex);
    }

    /**
     * Returns all node IDs transitively derived from `originalNodeId`.
     * When `liveOnly` is true, filters to nodes currently present in the graph or its regions.
     */
    public getDerivedNodes(originalNodeId: string, liveOnly: boolean = false): string[] {
        const derived = new Set<string>();
        const queue: string[] = [originalNodeId];

        while (queue.length > 0) {
            const curr = queue.shift()!;
            for (const childId of this.sourceToDerived.get(curr) ?? []) {
                if (!derived.has(childId)) {
                    derived.add(childId);
                    queue.push(childId);
                }
            }
        }

        const ids = Array.from(derived);
        return liveOnly
            ? ids.filter((id) => findNodeRecursively(this.graph, id) !== undefined)
            : ids;
    }

    /** Returns the root original source node ID(s) from which `nodeId` originated. */
    public getSourceNodes(nodeId: string): string[] {
        const roots = new Set<string>();
        const visited = new Set<string>();
        const queue: string[] = [nodeId];

        while (queue.length > 0) {
            const curr = queue.shift()!;
            if (visited.has(curr)) continue;
            visited.add(curr);

            const parents = this.derivedToSources.get(curr);
            if (!parents || parents.size === 0) {
                if (curr !== nodeId) roots.add(curr);
            } else {
                for (const p of parents) {
                    if (!visited.has(p)) queue.push(p);
                }
            }
        }

        return Array.from(roots);
    }

    /** Returns a JSON-serializable map of every tracked node ID to its direct history entries. */
    public getNodeHistorySnapshot(): Record<string, readonly NodeHistoryEntry[]> {
        const out: Record<string, readonly NodeHistoryEntry[]> = {};
        for (const [id, entries] of this.nodeHistoryIndex.entries()) {
            out[id] = [...entries];
        }
        return out;
    }

    /** Clears all global and per-node history (useful when loading a completely new graph). */
    public clear(): void {
        this.undoStack = [];
        this.redoStack = [];
        this.nodeHistoryIndex.clear();
        this.sourceToDerived.clear();
        this.derivedToSources.clear();
    }

    public printSummary(): void {
        console.log("\n========================================");
        console.log("       COMPILER HISTORY TIMELINE        ");
        console.log("========================================");

        if (this.undoStack.length === 0) {
            console.log(" [Empty History]");
            return;
        }

        this.undoStack.forEach((patch, index) => {
            console.log(`[Step ${index + 1}] Opportunity: ${patch.opportunityId}`);
            console.log(`         Description: ${patch.description}`);

            let nodesAdded = 0,
                nodesRemoved = 0,
                edgesAdded = 0,
                edgesRemoved = 0;
            for (const action of patch.actions) {
                if (action.type === "ADD_NODE") nodesAdded++;
                if (action.type === "REMOVE_NODE") nodesRemoved++;
                if (action.type === "ADD_EDGE") edgesAdded++;
                if (action.type === "REMOVE_EDGE") edgesRemoved++;
            }
            console.log(
                `         -> +${nodesAdded} Nodes | -${nodesRemoved} Nodes | +${edgesAdded} Edges | -${edgesRemoved} Edges\n`,
            );
        });
        console.log("========================================\n");
    }

    public exportHistoryToJson(filePath: string): void {
        const data = JSON.stringify(this.getHistory(), null, 2);
        fs.writeFileSync(filePath, data);
    }

    public exportNodeHistoryToJson(filePath: string): void {
        const data = JSON.stringify(this.getNodeHistorySnapshot(), null, 2);
        fs.writeFileSync(filePath, data);
    }

    private indexPatch(patch: MutationPatch, stepIndex: number): void {
        const { sourceNodeIds, sourceOpTypes } = patch.getResolvedSources();
        const addedIds = patch.getAddedNodeIds();
        const removedIds = patch.getRemovedNodeIds();
        const modifiedIds = patch.getModifiedNodeIds();

        const record = (nodeId: string, role: NodeHistoryRole): void => {
            const entry: NodeHistoryEntry = {
                stepIndex,
                opportunityId: patch.opportunityId,
                description: patch.description,
                role,
                ...(patch.meta?.passName !== undefined ? { passName: patch.meta.passName } : {}),
                ...(patch.meta?.recipeName !== undefined
                    ? { recipeName: patch.meta.recipeName }
                    : {}),
                sourceNodeIds,
                sourceOpTypes,
            };
            const list = this.nodeHistoryIndex.get(nodeId);
            if (list !== undefined) {
                list.push(entry);
            } else {
                this.nodeHistoryIndex.set(nodeId, [entry]);
            }
        };

        for (const id of addedIds) record(id, "created");
        for (const id of modifiedIds) record(id, "modified");
        for (const id of removedIds) record(id, "removed");

        for (const srcId of sourceNodeIds) {
            let derivedSet = this.sourceToDerived.get(srcId);
            if (derivedSet === undefined) {
                derivedSet = new Set();
                this.sourceToDerived.set(srcId, derivedSet);
            }
            for (const newId of addedIds) {
                if (newId === srcId) continue;
                derivedSet.add(newId);
                let srcSet = this.derivedToSources.get(newId);
                if (srcSet === undefined) {
                    srcSet = new Set();
                    this.derivedToSources.set(newId, srcSet);
                }
                srcSet.add(srcId);
            }
        }
    }

    private stampLiveNodeHistory(patch: MutationPatch): void {
        const touchedOpIds = new Set<string>();
        for (const action of patch.actions) {
            if (action instanceof AddNodeAction && action.snapshot.kind === "OperationNode") {
                touchedOpIds.add(action.snapshot.id);
            } else if (action instanceof UpdateNodeInputsAction) {
                touchedOpIds.add(action.nodeId);
            }
        }
        const targetGraph = getPatchTargetGraph(patch);
        for (const id of touchedOpIds) {
            const node = targetGraph?.getNodeById(id) ?? findNodeRecursively(this.graph, id);
            if (node !== undefined && node.is(OperationNode)) {
                setNodeMetadataHistory(node.as(OperationNode), this.getNodeLineage(id));
            }
        }
    }

    private rebuildNodeIndices(): void {
        this.nodeHistoryIndex.clear();
        this.sourceToDerived.clear();
        this.derivedToSources.clear();
        for (let i = 0; i < this.undoStack.length; i++) {
            this.indexPatch(this.undoStack[i], i);
        }
        // Re-sync metadata["history"] on currently live operations
        const syncLive = (g: OnnxGraph.Class): void => {
            for (const op of g.getOperationNodes()) {
                const lineage = this.getNodeLineage(op.id);
                if (lineage.length > 0) {
                    setNodeMetadataHistory(op, lineage);
                } else {
                    op.setMetadata("history", []);
                }
                for (const reg of op.regions) {
                    syncLive(reg);
                }
            }
        };
        syncLive(this.graph);
    }
}
