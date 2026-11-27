import type OperationNode from "../../ir/OperationNode.js";

/** Metadata key under which compact per-node transformation history entries are stored. */
export const NODE_HISTORY_METADATA_KEY = "history";

/** Role played by a node within a single transformation step. */
export type NodeHistoryRole = "created" | "modified" | "removed";

/**
 * A single structured transformation event in a node's derivation history.
 */
export interface NodeHistoryEntry {
    readonly stepIndex: number;
    readonly opportunityId: string;
    readonly description: string;
    readonly role: NodeHistoryRole;
    readonly passName?: string;
    readonly recipeName?: string;
    readonly sourceNodeIds: readonly string[];
    readonly sourceOpTypes: readonly string[];
}

/**
 * Result of checking whether a specific historical patch can be selectively undone
 * out-of-order without invalidating subsequent patches.
 */
export interface SelectiveUndoCheck {
    readonly canUndo: boolean;
    readonly blockingStepIndices: readonly number[];
    readonly reason?: string;
}

/** Reads the structured per-node history entries stored on `node.metadata["history"]`. */
export function getNodeMetadataHistory(node: OperationNode.Class): readonly NodeHistoryEntry[] {
    const raw = node.getMetadata(NODE_HISTORY_METADATA_KEY);
    if (!Array.isArray(raw)) return [];
    return raw as NodeHistoryEntry[];
}

/**
 * Appends `entry` onto `node.metadata["history"]`, preserving any inherited ancestor
 * entries (deduplicated by `stepIndex`) in chronological order.
 */
export function setNodeMetadataHistory(
    node: OperationNode.Class,
    entries: readonly NodeHistoryEntry[],
): void {
    const byStep = new Map<number, NodeHistoryEntry>();
    for (const entry of entries) {
        byStep.set(entry.stepIndex, entry);
    }
    const ordered = Array.from(byStep.values()).sort((a, b) => a.stepIndex - b.stepIndex);
    node.setMetadata(NODE_HISTORY_METADATA_KEY, ordered);
}
