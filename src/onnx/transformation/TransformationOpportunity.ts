import type { GraphBuilder } from "../ir/GraphBuilder.js";
import type OnnxGraph from "../ir/OnnxGraph.js";

/** Optional provenance metadata carried by a `TransformationOpportunity`. */
export interface TransformationOpportunityMetadata {
    readonly passName?: string;
    readonly sourceNodeIds?: readonly string[];
    readonly sourceOpTypes?: readonly string[];
    readonly scopeTag?: string;
    readonly targetGraph?: OnnxGraph.Class;
}

export class TransformationOpportunity {
    public readonly id: string;
    public readonly passName?: string;
    public readonly sourceNodeIds: readonly string[];
    public readonly sourceOpTypes?: readonly string[];
    public readonly scopeTag?: string;
    public readonly targetGraph?: OnnxGraph.Class;

    constructor(
        public readonly recipeName: string,
        public readonly targetNodeId: string,
        public readonly description: string,
        private readonly applyCallback: (builder: GraphBuilder) => void,
        meta?: TransformationOpportunityMetadata,
    ) {
        // Auto-generate a deterministic ID so the recipes don't have to
        this.id = `${recipeName}_${targetNodeId}`;
        this.sourceNodeIds = meta?.sourceNodeIds ?? targetNodeId.split(",");
        if (meta?.passName !== undefined) this.passName = meta.passName;
        if (meta?.sourceOpTypes !== undefined) this.sourceOpTypes = meta.sourceOpTypes;
        if (meta?.scopeTag !== undefined) this.scopeTag = meta.scopeTag;
        if (meta?.targetGraph !== undefined) this.targetGraph = meta.targetGraph;
    }

    /**
     * Executes the transformation.
     */
    public apply(builder: GraphBuilder): void {
        this.applyCallback(builder);
    }
}
