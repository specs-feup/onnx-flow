import OnnxGraph from "../ir/OnnxGraph.js";
import type { DotEdge, DotGraph, DotNode, DotStatement } from "@specs-feup/flow/graph/dot/dot";
import Dot, { DotSubgraph } from "@specs-feup/flow/graph/dot/dot";
import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import type BaseEdge from "@specs-feup/flow/graph/BaseEdge";
import Node from "@specs-feup/flow/graph/Node";
import TensorNode from "../ir/TensorNode.js";
import ConstantNode from "../ir/ConstantNode.js";
import RegionArgumentNode from "../ir/RegionArgumentNode.js";
import OperationNode from "../ir/OperationNode.js";
import OnnxEdge from "../ir/OnnxEdge.js";
import type { Shape } from "../ir/OnnxTypes.js";
import { readTensorData } from "../utils/index.js";
import BaseOnnxDotFormatter from "./BaseOnnxDotFormatter.js";

/** Configuration options for `OnnxDotFormatter`. */
export interface OnnxDotFormatterOptions {
    readonly idPrefix?: string;
    readonly getNodeAttrs?: (node: BaseNode.Class) => Record<string, string>;
    readonly getEdgeAttrs?: (edge: BaseEdge.Class) => Record<string, string>;
    readonly getContainer?: (node: BaseNode.Class) => BaseNode.Class | undefined;
    readonly getGraphAttrs?: () => Record<string, string>;
    /**
     * Draw dotted feedback edges inside `Loop` clusters from `cond_out` → `cond_in`
     * and `carry_out[k]` → `carry[k]` (`constraint=false`). Defaults to `false`.
     */
    readonly showCarryBackEdges?: boolean;
}

type ResolvedSource = {
    readonly dotId: string;
    readonly portTag?: string;
    readonly shape?: Shape;
    readonly fromChildCluster?: boolean;
};

type LoopPortInfo = {
    readonly op: OperationNode.Class;
    readonly body: OnnxGraph.Class;
    readonly bodyPrefix: string;
    readonly clusterName: string;
    readonly bodyInputs: readonly TensorNode.Class[];
    readonly bodyOutputs: readonly TensorNode.Class[];
    readonly isStandardLoop: boolean;
    readonly numCarries: number;
    readonly inputDotIds: readonly string[];
    readonly outputDotIds: readonly string[];
    readonly fallbackAnchorDotId?: string;
};

type IfPortInfo = {
    readonly op: OperationNode.Class;
    readonly thenBranch: OnnxGraph.Class;
    readonly elseBranch: OnnxGraph.Class;
    readonly thenPrefix: string;
    readonly elsePrefix: string;
    readonly thenClusterName: string;
    readonly elseClusterName: string;
    readonly thenOutputs: readonly TensorNode.Class[];
    readonly elseOutputs: readonly TensorNode.Class[];
    readonly thenOutputDotIds: readonly string[];
    readonly elseOutputDotIds: readonly string[];
    readonly outputCount: number;
};

const FONT_FAMILY = "Helvetica, Arial, sans-serif";

const DATA_MOVEMENT_OPS = new Set([
    "Gather",
    "GatherElements",
    "GatherND",
    "Scatter",
    "ScatterElements",
    "ScatterND",
    "Slice",
    "Concat",
    "Pad",
    "Reshape",
    "Transpose",
    "Unsqueeze",
    "Squeeze",
    "Expand",
    "Tile",
    "Split",
]);

const CONTROL_FLOW_OPS = new Set(["Loop", "If", "Scan"]);

function formatShapeInline(shape?: readonly (number | string)[]): string {
    if (!shape || !Array.isArray(shape)) return "";
    return shape.length > 0 ? `[${shape.join("×")}]` : "0D";
}

function combineEdgeLabel(tag: string | undefined, shapeLabel: string | undefined): string {
    const parts: string[] = [];
    if (tag !== undefined && tag.length > 0) parts.push(tag);
    if (shapeLabel !== undefined && shapeLabel.length > 0) parts.push(shapeLabel);
    return parts.join("\n");
}

function pickBranchAnchor(branch: OnnxGraph.Class, prefix: string): string | undefined {
    const inputs = branch.getInputTensorNodes().toArray();
    if (inputs.length > 0) return prefix + inputs[0].id;
    const ops = branch.getOperationNodes().toArray();
    if (ops.length > 0) return prefix + ops[0].id;
    const outputs = branch.getOutputTensorNodes().toArray();
    if (outputs.length > 0) return prefix + outputs[0].id;
    const nodes = branch.nodes.toArray();
    return nodes.length > 0 ? prefix + nodes[0].id : undefined;
}

/**
 * Standard Graphviz DOT formatter for `OnnxGraph`.
 *
 * Renders nested `Loop` and `If` subgraphs as styled dashed clusters, wires
 * `Loop` inputs/outputs directly port-to-port (eliminating stub nodes and making
 * carry vs. scan outputs explicit), connects `RegionArgumentNode` captures across
 * arbitrary nesting depths, and propagates custom styling hooks recursively.
 */
export default class OnnxDotFormatter<
    G extends OnnxGraph.Class = OnnxGraph.Class,
> extends BaseOnnxDotFormatter<G> {
    protected readonly showCarryBackEdges: boolean;

    static override defaultGetNodeAttrs(node: BaseNode.Class): Record<string, string> {
        const base: Record<string, string> = {
            fontname: FONT_FAMILY,
            fontsize: "10",
            penwidth: "1.4",
            style: "filled",
            tooltip: node.id,
        };

        let result: Record<string, string> | undefined;

        node.switch(
            Node.Case(TensorNode, (tn) => {
                const shapeStr = formatShapeInline(tn.shape as (number | string)[]);
                if (tn.type === "input") {
                    result = {
                        ...base,
                        shape: "ellipse",
                        fillcolor: "#DCFCE7",
                        color: "#15803D",
                        fontcolor: "#14532D",
                        label: `${tn.id}\n${shapeStr}`,
                    };
                } else if (tn.type === "output") {
                    result = {
                        ...base,
                        shape: "ellipse",
                        fillcolor: "#FEE2E2",
                        color: "#B91C1C",
                        fontcolor: "#7F1D1D",
                        label: `${tn.id}\n${shapeStr}`,
                    };
                } else if (tn.type === "index" || tn.type === "index_aux") {
                    result = {
                        ...base,
                        shape: "ellipse",
                        fillcolor: "#FAE8FF",
                        color: "#A21CAF",
                        fontcolor: "#701A75",
                        fontsize: "9",
                        label: `${tn.id}\n${shapeStr}`,
                    };
                } else {
                    result = {
                        ...base,
                        shape: "ellipse",
                        fillcolor: "#F8FAFC",
                        color: "#94A3B8",
                        fontcolor: "#475569",
                        fontsize: "8",
                        label: shapeStr,
                    };
                }
            }),
            Node.Case(RegionArgumentNode, (ra) => {
                const shapeStr = formatShapeInline(ra.shape as (number | string)[]);
                result = {
                    ...base,
                    shape: "ellipse",
                    fillcolor: "#CCFBF1",
                    color: "#0F766E",
                    fontcolor: "#134E4A",
                    fontsize: "9",
                    tooltip: `capture: ${ra.originalName}`,
                    label: `${ra.originalName}\n${shapeStr}`,
                };
            }),
            Node.Case(ConstantNode, (cn) => {
                const vals = readTensorData(cn);
                const shapeStr = formatShapeInline(cn.shape as (number | string)[]);
                const preview =
                    vals && vals.length > 0 && vals.length <= 4
                        ? `[${vals.map((v) => (Number.isInteger(v) ? v : Number(v.toFixed(2)))).join(", ")}]`
                        : `const ${shapeStr}`;
                result = {
                    ...base,
                    shape: "note",
                    fillcolor: "#F1F5F9",
                    color: "#64748B",
                    fontcolor: "#334155",
                    fontsize: "8",
                    label: preview,
                };
            }),
            Node.Case(OperationNode, (op) => {
                if (CONTROL_FLOW_OPS.has(op.type)) {
                    result = {
                        ...base,
                        shape: "box",
                        style: "filled,rounded,bold",
                        fillcolor: "#FEF3C7",
                        color: "#B45309",
                        fontcolor: "#78350F",
                        label: op.type,
                    };
                } else if (DATA_MOVEMENT_OPS.has(op.type)) {
                    result = {
                        ...base,
                        shape: "box",
                        style: "filled,rounded",
                        fillcolor: "#EDE9FE",
                        color: "#6D28D9",
                        fontcolor: "#4C1D95",
                        label: op.type,
                    };
                } else {
                    result = {
                        ...base,
                        shape: "box",
                        style: "filled,rounded",
                        fillcolor: "#DBEAFE",
                        color: "#1D4ED8",
                        fontcolor: "#1E3A8A",
                        label: op.type,
                    };
                }
            }),
        );

        return (
            result ?? {
                ...base,
                shape: "box",
                fillcolor: "#F3F4F6",
                color: "#6B7280",
                label: node.id,
            }
        );
    }

    static override defaultGetEdgeAttrs(edge: BaseEdge.Class): Record<string, string> {
        const onnxEdge = edge.as(OnnxEdge);
        return {
            fontname: FONT_FAMILY,
            fontsize: "8",
            color: "#64748B",
            fontcolor: "#475569",
            arrowsize: "0.7",
            label: OnnxDotFormatter.shapeToLabel(onnxEdge.shape),
        };
    }

    static override defaultGetGraphAttrs(): Record<string, string> {
        const attrs = super.defaultGetGraphAttrs();
        return {
            ...attrs,
            rankdir: "LR",
            bgcolor: "white",
            fontname: FONT_FAMILY,
            nodesep: "0.35",
            ranksep: "0.55",
            pad: "0.25",
        };
    }

    constructor(options?: OnnxDotFormatterOptions);
    constructor(
        idPrefix?: string,
        getNodeAttrs?: (node: BaseNode.Class) => Record<string, string>,
        getEdgeAttrs?: (edge: BaseEdge.Class) => Record<string, string>,
        getContainer?: (node: BaseNode.Class) => BaseNode.Class | undefined,
        getGraphAttrs?: () => Record<string, string>,
        options?: Pick<OnnxDotFormatterOptions, "showCarryBackEdges">,
    );
    constructor(
        idPrefixOrOptions: string | OnnxDotFormatterOptions = "",
        getNodeAttrs?: (node: BaseNode.Class) => Record<string, string>,
        getEdgeAttrs?: (edge: BaseEdge.Class) => Record<string, string>,
        getContainer?: (node: BaseNode.Class) => BaseNode.Class | undefined,
        getGraphAttrs?: () => Record<string, string>,
        extraOptions?: Pick<OnnxDotFormatterOptions, "showCarryBackEdges">,
    ) {
        const opts: OnnxDotFormatterOptions =
            typeof idPrefixOrOptions === "object"
                ? idPrefixOrOptions
                : {
                      idPrefix: idPrefixOrOptions,
                      ...(getNodeAttrs !== undefined ? { getNodeAttrs } : {}),
                      ...(getEdgeAttrs !== undefined ? { getEdgeAttrs } : {}),
                      ...(getContainer !== undefined ? { getContainer } : {}),
                      ...(getGraphAttrs !== undefined ? { getGraphAttrs } : {}),
                      ...(extraOptions?.showCarryBackEdges !== undefined
                          ? { showCarryBackEdges: extraOptions.showCarryBackEdges }
                          : {}),
                  };

        super(
            opts.idPrefix ?? "",
            opts.getNodeAttrs ?? OnnxDotFormatter.defaultGetNodeAttrs,
            opts.getEdgeAttrs ?? OnnxDotFormatter.defaultGetEdgeAttrs,
            opts.getContainer ?? OnnxDotFormatter.defaultGetContainer,
            opts.getGraphAttrs ?? OnnxDotFormatter.defaultGetGraphAttrs,
        );
        this.showCarryBackEdges = opts.showCarryBackEdges ?? false;
    }

    /** Creates a nested sub-formatter preserving this formatter's styling callbacks and options. */
    protected createSubFormatter(idPrefix: string): OnnxDotFormatter<G> {
        return new OnnxDotFormatter<G>({
            idPrefix,
            getNodeAttrs: this.getNodeAttrs,
            getEdgeAttrs: this.getEdgeAttrs,
            getContainer: this.getContainer,
            getGraphAttrs: this.getGraphAttrs,
            showCarryBackEdges: this.showCarryBackEdges,
        });
    }

    public override createDotEdge(
        sourceId: string,
        targetId: string,
        attrs: Record<string, string> = {},
    ): DotEdge {
        return Dot.edge(this.idPrefix + sourceId, this.idPrefix + targetId, attrs);
    }

    private nodeToDotWithRole(node: BaseNode.Class, roleLabel?: string): DotNode {
        const id = this.idPrefix + node.id;
        const attrs = { ...this.getNodeAttrs(node) };
        if (roleLabel !== undefined) {
            const tn = node.tryAs(TensorNode);
            const shapeStr = tn ? formatShapeInline(tn.shape as (number | string)[]) : "";
            attrs["label"] = shapeStr ? `${roleLabel}\n${shapeStr}` : roleLabel;
            if (!("tooltip" in attrs)) {
                attrs["tooltip"] = node.id;
            }
        }
        return Dot.node(id, attrs);
    }

    private defaultEdgeStyleAttrs(label: string): Record<string, string> {
        return {
            fontname: FONT_FAMILY,
            fontsize: "8",
            color: "#64748B",
            fontcolor: "#475569",
            arrowsize: "0.7",
            label,
        };
    }

    /**
     * Pre-indexes every `Loop` and `If` operation in `graph` so port-to-port edges
     * can be resolved deterministically regardless of node iteration order.
     */
    private indexSubgraphPorts(graph: G): {
        loopPorts: Map<string, LoopPortInfo>;
        ifPorts: Map<string, IfPortInfo>;
    } {
        const loopPorts = new Map<string, LoopPortInfo>();
        const ifPorts = new Map<string, IfPortInfo>();

        for (const op of graph.getOperationNodes().toArray()) {
            if (op.type === "Loop" && op.regions.length > 0) {
                const body = op.regions[0];
                const bodyPrefix = `${this.idPrefix}loop${op.id}_`;
                const clusterName = `cluster_loop_${this.idPrefix}${op.id}`;
                const bodyInputs = body.getInputTensorNodes().toArray();
                const bodyOutputs = body.getOutputTensorNodes().toArray();
                const isStandardLoop = bodyInputs.length >= 2 && bodyOutputs.length >= 1;
                const numCarries = isStandardLoop ? bodyInputs.length - 2 : 0;
                const inputDotIds = bodyInputs.map((n) => bodyPrefix + n.id);
                const outputDotIds = (isStandardLoop ? bodyOutputs.slice(1) : bodyOutputs).map(
                    (n) => bodyPrefix + n.id,
                );
                const fallbackAnchorDotId = pickBranchAnchor(body, bodyPrefix);

                loopPorts.set(op.id, {
                    op,
                    body,
                    bodyPrefix,
                    clusterName,
                    bodyInputs,
                    bodyOutputs,
                    isStandardLoop,
                    numCarries,
                    inputDotIds,
                    outputDotIds,
                    ...(fallbackAnchorDotId !== undefined ? { fallbackAnchorDotId } : {}),
                });
            } else if (op.type === "If" && op.regions.length >= 2) {
                const thenBranch = op.regions[0];
                const elseBranch = op.regions[1];
                const basePrefix = `${this.idPrefix}if${op.id}_`;
                const thenPrefix = `${basePrefix}then_`;
                const elsePrefix = `${basePrefix}else_`;
                const thenOutputs = thenBranch.getOutputTensorNodes().toArray();
                const elseOutputs = elseBranch.getOutputTensorNodes().toArray();
                const outputCount = Math.max(
                    op.getOutgoers.targets.toArray().length,
                    thenOutputs.length,
                    elseOutputs.length,
                );

                ifPorts.set(op.id, {
                    op,
                    thenBranch,
                    elseBranch,
                    thenPrefix,
                    elsePrefix,
                    thenClusterName: `cluster_if_then_${this.idPrefix}${op.id}`,
                    elseClusterName: `cluster_if_else_${this.idPrefix}${op.id}`,
                    thenOutputs,
                    elseOutputs,
                    thenOutputDotIds: thenOutputs.map((n) => thenPrefix + n.id),
                    elseOutputDotIds: elseOutputs.map((n) => elsePrefix + n.id),
                    outputCount,
                });
            }
        }

        return { loopPorts, ifPorts };
    }

    /**
     * Resolves every value node in `graph` (`TensorNode`, `ConstantNode`, `RegionArgumentNode`)
     * to the exact rendered DOT node ID(s) that produce it, short-circuiting intermediate tensors
     * and mapping `Loop`/`If` outputs directly to their inner subgraph output nodes.
     */
    private buildValueScope(
        graph: G,
        inheritedScope: ReadonlyMap<string, readonly ResolvedSource[]>,
        loopPorts: ReadonlyMap<string, LoopPortInfo>,
        ifPorts: ReadonlyMap<string, IfPortInfo>,
    ): Map<string, readonly ResolvedSource[]> {
        const scope = new Map<string, readonly ResolvedSource[]>(inheritedScope);

        for (const node of graph.nodes.toArray()) {
            const intermediate = this.tryAsIntermediateTensor(node);
            if (intermediate !== undefined) {
                const inEdges = intermediate.getIncomers.toArray();
                if (inEdges.length === 0) continue;
                const inEdge = inEdges[0];
                const prod = inEdge.source;
                const prodLoop = loopPorts.get(prod.id);
                if (prodLoop !== undefined) {
                    const outIdx = prodLoop.op.getOutgoers.targets
                        .toArray()
                        .findIndex((n) => n.id === intermediate.id);
                    const dotId =
                        outIdx >= 0 && outIdx < prodLoop.outputDotIds.length
                            ? prodLoop.outputDotIds[outIdx]
                            : prodLoop.fallbackAnchorDotId;
                    if (dotId !== undefined) {
                        const portTag = this.formatLoopOutputTag(prodLoop, Math.max(0, outIdx));
                        scope.set(intermediate.id, [
                            {
                                dotId,
                                portTag,
                                shape: intermediate.shape,
                                fromChildCluster: true,
                            },
                        ]);
                    }
                    continue;
                }

                const prodIf = ifPorts.get(prod.id);
                if (prodIf !== undefined) {
                    const outIdx = prodIf.op.getOutgoers.targets
                        .toArray()
                        .findIndex((n) => n.id === intermediate.id);
                    const sources = this.resolveIfOutputSources(
                        prodIf,
                        Math.max(0, outIdx),
                        intermediate.shape,
                    );
                    scope.set(intermediate.id, sources);
                    continue;
                }

                scope.set(intermediate.id, [
                    { dotId: this.idPrefix + prod.id, shape: intermediate.shape },
                ]);
                continue;
            }

            if (node.is(TensorNode)) {
                const tn = node.as(TensorNode);
                scope.set(tn.id, [{ dotId: this.idPrefix + tn.id, shape: tn.shape }]);
            } else if (node.is(ConstantNode)) {
                const cn = node.as(ConstantNode);
                scope.set(cn.id, [{ dotId: this.idPrefix + cn.id, shape: cn.shape }]);
            } else if (node.is(RegionArgumentNode)) {
                const ra = node.as(RegionArgumentNode);
                const resolved: ResolvedSource[] = [
                    { dotId: this.idPrefix + ra.id, shape: ra.shape },
                ];
                scope.set(ra.id, resolved);
                scope.set(ra.originalName, resolved);
            }
        }

        return scope;
    }

    private formatLoopOutputTag(lp: LoopPortInfo, outIdx: number): string {
        if (!lp.isStandardLoop) {
            return `out[${outIdx}]`;
        }
        if (outIdx < lp.numCarries) {
            return `out[${outIdx}] (carry[${outIdx}])`;
        }
        return `out[${outIdx}] (scan[${outIdx - lp.numCarries}])`;
    }

    private formatLoopInputTag(lp: LoopPortInfo, inIdx: number): string | undefined {
        if (!lp.isStandardLoop) return undefined;
        if (inIdx === 0) return "trip M";
        if (inIdx === 1) return "cond";
        return `init carry[${inIdx - 2}]`;
    }

    private resolveIfOutputSources(
        ip: IfPortInfo,
        outIdx: number,
        shape?: Shape,
    ): ResolvedSource[] {
        const sources: ResolvedSource[] = [];
        const suffix = ip.outputCount > 1 ? ` out[${outIdx}]` : "";
        if (outIdx < ip.thenOutputDotIds.length) {
            sources.push({
                dotId: ip.thenOutputDotIds[outIdx],
                portTag: `then${suffix}`,
                ...(shape !== undefined ? { shape } : {}),
                fromChildCluster: true,
            });
        }
        if (outIdx < ip.elseOutputDotIds.length) {
            sources.push({
                dotId: ip.elseOutputDotIds[outIdx],
                portTag: `else${suffix}`,
                ...(shape !== undefined ? { shape } : {}),
                fromChildCluster: true,
            });
        }
        if (sources.length === 0) {
            sources.push({
                dotId: this.idPrefix + ip.op.id,
                ...(shape !== undefined ? { shape } : {}),
            });
        }
        return sources;
    }

    private buildLoopRoleOverrides(lp: LoopPortInfo): Map<string, string> {
        const roles = new Map<string, string>();
        if (!lp.isStandardLoop) return roles;

        roles.set(lp.bodyInputs[0].id, "iter");
        roles.set(lp.bodyInputs[1].id, "cond_in");
        for (let k = 0; k < lp.numCarries; k++) {
            roles.set(lp.bodyInputs[2 + k].id, `carry[${k}]`);
        }

        roles.set(lp.bodyOutputs[0].id, "cond_out");
        for (let i = 1; i < lp.bodyOutputs.length; i++) {
            const outIdx = i - 1;
            const outNode = lp.bodyOutputs[i];
            if (outIdx < lp.numCarries) {
                roles.set(outNode.id, `carry_out[${outIdx}]`);
            } else {
                roles.set(outNode.id, `scan_out[${outIdx - lp.numCarries}]`);
            }
        }
        return roles;
    }

    private formatLoopCluster(
        lp: LoopPortInfo,
        currentScope: ReadonlyMap<string, readonly ResolvedSource[]>,
        rootCrossScopeEdges: DotEdge[],
    ): DotStatement[] {
        if (lp.fallbackAnchorDotId === undefined) {
            // Degenerate empty body: fall back to rendering the Loop node itself
            return [this.nodeToDot(lp.op)];
        }

        const subFormatter = this.createSubFormatter(lp.bodyPrefix);
        const roleOverrides = this.buildLoopRoleOverrides(lp);
        const bodyStatements = subFormatter.formatGraphStatements(
            lp.body as G,
            currentScope,
            roleOverrides,
            rootCrossScopeEdges,
        );

        if (this.showCarryBackEdges && lp.isStandardLoop) {
            const condOut = lp.bodyOutputs[0];
            const condIn = lp.bodyInputs[1];
            bodyStatements.push(
                Dot.edge(lp.bodyPrefix + condOut.id, lp.bodyPrefix + condIn.id, {
                    fontname: FONT_FAMILY,
                    fontsize: "8",
                    style: "dotted",
                    constraint: "false",
                    color: "#B45309",
                    fontcolor: "#92400E",
                    arrowsize: "0.65",
                    label: "next cond",
                }),
            );
            for (let k = 0; k < lp.numCarries && 1 + k < lp.bodyOutputs.length; k++) {
                const carryOut = lp.bodyOutputs[1 + k];
                const carryIn = lp.bodyInputs[2 + k];
                bodyStatements.push(
                    Dot.edge(lp.bodyPrefix + carryOut.id, lp.bodyPrefix + carryIn.id, {
                        fontname: FONT_FAMILY,
                        fontsize: "8",
                        style: "dotted",
                        constraint: "false",
                        color: "#B45309",
                        fontcolor: "#92400E",
                        arrowsize: "0.65",
                        label: `next carry[${k}]`,
                    }),
                );
            }
        }

        const bodySubdot = new DotSubgraph(lp.clusterName, bodyStatements)
            .graphAttr("label", `Loop (${lp.op.id})`)
            .graphAttr("fontname", FONT_FAMILY)
            .graphAttr("fontsize", "10")
            .graphAttr("fontcolor", "#92400E")
            .graphAttr("style", "rounded,dashed,filled")
            .graphAttr("fillcolor", "#FFFBEB")
            .graphAttr("color", "#D97706");

        // Emit incoming port-to-port edges at root scope so Graphviz never moves outer nodes into the cluster
        const loopInputs = lp.op.getInputs() ?? [];
        for (let inIdx = 0; inIdx < loopInputs.length; inIdx++) {
            const inNode = loopInputs[inIdx];
            const sources = currentScope.get(inNode.id) ?? [
                { dotId: this.idPrefix + inNode.id, shape: inNode.shape },
            ];
            const hasDirectTarget = inIdx < lp.inputDotIds.length;
            const targetDotId = hasDirectTarget ? lp.inputDotIds[inIdx] : lp.fallbackAnchorDotId;
            const roleTag = this.formatLoopInputTag(lp, inIdx);

            for (const src of sources) {
                const shapeLabel = OnnxDotFormatter.shapeToLabel(src.shape ?? inNode.shape);
                const combinedTag =
                    src.portTag !== undefined && roleTag !== undefined
                        ? `${src.portTag} → ${roleTag}`
                        : (roleTag ?? src.portTag);
                const attrs = this.defaultEdgeStyleAttrs(combineEdgeLabel(combinedTag, shapeLabel));
                if (!hasDirectTarget) {
                    attrs["lhead"] = lp.clusterName;
                }
                rootCrossScopeEdges.push(Dot.edge(src.dotId, targetDotId, attrs));
            }
        }

        return [bodySubdot];
    }

    private formatIfClusters(
        ip: IfPortInfo,
        currentScope: ReadonlyMap<string, readonly ResolvedSource[]>,
        rootCrossScopeEdges: DotEdge[],
    ): DotStatement[] {
        const statements: DotStatement[] = [this.nodeToDot(ip.op)];

        const buildBranch = (
            branch: OnnxGraph.Class,
            branchPrefix: string,
            clusterName: string,
            branchName: "then" | "else",
            labelTitle: string,
            strokeColor: string,
            fillColor: string,
            branchOutputs: readonly TensorNode.Class[],
        ): void => {
            const roleOverrides = new Map<string, string>();
            if (branchOutputs.length > 1) {
                branchOutputs.forEach((o, idx) =>
                    roleOverrides.set(o.id, `${branchName}_out[${idx}]`),
                );
            }
            const subFormatter = this.createSubFormatter(branchPrefix);
            const branchStatements = subFormatter.formatGraphStatements(
                branch as G,
                currentScope,
                roleOverrides,
                rootCrossScopeEdges,
            );
            const branchCluster = new DotSubgraph(clusterName, branchStatements)
                .graphAttr("label", `${labelTitle} (${ip.op.id})`)
                .graphAttr("fontname", FONT_FAMILY)
                .graphAttr("fontsize", "10")
                .graphAttr("fontcolor", strokeColor)
                .graphAttr("style", "rounded,dashed,filled")
                .graphAttr("fillcolor", fillColor)
                .graphAttr("color", strokeColor);
            statements.push(branchCluster);

            const anchor = pickBranchAnchor(branch, branchPrefix);
            if (anchor !== undefined) {
                rootCrossScopeEdges.push(
                    Dot.edge(this.idPrefix + ip.op.id, anchor, {
                        lhead: clusterName,
                        label: branchName,
                        fontname: FONT_FAMILY,
                        fontsize: "8",
                        style: "dashed",
                        color: strokeColor,
                        fontcolor: strokeColor,
                        arrowsize: "0.7",
                    }),
                );
            }
        };

        buildBranch(
            ip.thenBranch,
            ip.thenPrefix,
            ip.thenClusterName,
            "then",
            "If-Then",
            "#15803D",
            "#F0FDF4",
            ip.thenOutputs,
        );
        buildBranch(
            ip.elseBranch,
            ip.elsePrefix,
            ip.elseClusterName,
            "else",
            "If-Else",
            "#B91C1C",
            "#FEF2F2",
            ip.elseOutputs,
        );

        return statements;
    }

    /** Adds dashed edges for legacy captured inputs not represented via `RegionArgumentNode`. */
    private emitLegacyExternalInputs(
        opNode: OperationNode.Class,
        inheritedScope: ReadonlyMap<string, readonly ResolvedSource[]>,
        rootCrossScopeEdges: DotEdge[],
    ): void {
        const extInputs = (opNode.getInputs() ?? []).filter(
            (input) => !opNode.graph.as(OnnxGraph).hasNode(input.id),
        );

        for (const input of extInputs) {
            const sources = inheritedScope.get(input.id);
            const tensor = input.tryAs(TensorNode) ?? input.tryAs(ConstantNode);
            const fallbackShape = tensor?.shape;
            const resolvedList: readonly ResolvedSource[] =
                sources ??
                (tensor !== undefined ? [{ dotId: tensor.id, shape: tensor.shape }] : []);

            for (const src of resolvedList) {
                const shapeLabel = OnnxDotFormatter.shapeToLabel(src.shape ?? fallbackShape);
                rootCrossScopeEdges.push(
                    Dot.edge(src.dotId, this.idPrefix + opNode.id, {
                        label: combineEdgeLabel("capture", shapeLabel),
                        fontname: FONT_FAMILY,
                        fontsize: "8",
                        style: "dashed",
                        color: "#0F766E",
                        fontcolor: "#0F766E",
                        arrowsize: "0.65",
                    }),
                );
            }
        }
    }

    /** Formats a graph (root or nested region body) into DOT statements without duplicating root graph attrs. */
    protected formatGraphStatements(
        graph: G,
        inheritedScope: ReadonlyMap<string, readonly ResolvedSource[]>,
        roleLabelOverrides: ReadonlyMap<string, string>,
        rootCrossScopeEdges: DotEdge[],
    ): DotStatement[] {
        const statements: DotStatement[] = [];
        const { loopPorts, ifPorts } = this.indexSubgraphPorts(graph);
        const currentScope = this.buildValueScope(graph, inheritedScope, loopPorts, ifPorts);

        // 1. Emit all nodes and nested clusters (skipping short-circuited intermediate tensors)
        for (const node of graph.nodes.toArray().filter((n) => !this.isContained(n))) {
            if (this.tryAsIntermediateTensor(node) !== undefined) {
                continue;
            }

            const opNode = node.tryAs(OperationNode);
            if (opNode !== undefined) {
                const lp = loopPorts.get(opNode.id);
                if (lp !== undefined) {
                    statements.push(
                        ...this.formatLoopCluster(lp, currentScope, rootCrossScopeEdges),
                    );
                    continue;
                }
                const ip = ifPorts.get(opNode.id);
                if (ip !== undefined) {
                    statements.push(
                        ...this.formatIfClusters(ip, currentScope, rootCrossScopeEdges),
                    );
                    continue;
                }
                if (this.isContainer(node)) {
                    statements.push(this.clusterNodeToDot(node));
                } else {
                    statements.push(this.nodeToDotWithRole(node, roleLabelOverrides.get(node.id)));
                }
                this.emitLegacyExternalInputs(opNode, inheritedScope, rootCrossScopeEdges);
                continue;
            }

            const raNode = node.tryAs(RegionArgumentNode);
            if (raNode !== undefined) {
                statements.push(this.nodeToDotWithRole(raNode, roleLabelOverrides.get(raNode.id)));
                const capturedSources = inheritedScope.get(raNode.originalName);
                if (capturedSources !== undefined) {
                    for (const src of capturedSources) {
                        const shapeLabel = OnnxDotFormatter.shapeToLabel(src.shape ?? raNode.shape);
                        const tag =
                            src.portTag !== undefined ? `${src.portTag} · capture` : "capture";
                        rootCrossScopeEdges.push(
                            Dot.edge(src.dotId, this.idPrefix + raNode.id, {
                                label: combineEdgeLabel(tag, shapeLabel),
                                fontname: FONT_FAMILY,
                                fontsize: "8",
                                style: "dashed",
                                color: "#0F766E",
                                fontcolor: "#0F766E",
                                arrowsize: "0.65",
                            }),
                        );
                    }
                }
                continue;
            }

            if (this.isContainer(node)) {
                statements.push(this.clusterNodeToDot(node));
            } else {
                statements.push(this.nodeToDotWithRole(node, roleLabelOverrides.get(node.id)));
            }
        }

        // 2. Emit short-circuited edges passing through intermediate TensorNodes
        for (const node of graph.nodes.toArray()) {
            const intermediate = this.tryAsIntermediateTensor(node);
            if (intermediate === undefined) continue;
            const sources = currentScope.get(intermediate.id);
            if (sources === undefined) continue;
            const inEdges = intermediate.getIncomers.toArray();
            const inEdge = inEdges.length > 0 ? inEdges[0] : undefined;

            for (const outEdge of intermediate.getOutgoers.toArray()) {
                // Incoming Loop edges are emitted port-to-port from Loop.getInputs()
                if (loopPorts.has(outEdge.target.id)) continue;

                const baseAttrs = this.getEdgeAttrs(inEdge ?? outEdge);
                const shapeLabel =
                    "label" in baseAttrs && baseAttrs["label"].length > 0
                        ? baseAttrs["label"]
                        : OnnxDotFormatter.shapeToLabel(intermediate.shape);

                for (const src of sources) {
                    const edgeAttrs: Record<string, string> = {
                        ...baseAttrs,
                        label: combineEdgeLabel(src.portTag, shapeLabel),
                    };
                    const dotEdge = Dot.edge(
                        src.dotId,
                        this.idPrefix + outEdge.target.id,
                        edgeAttrs,
                    );
                    if (src.fromChildCluster === true) {
                        rootCrossScopeEdges.push(dotEdge);
                    } else {
                        statements.push(dotEdge);
                    }
                }
            }
        }

        // 3. Emit direct edges (not involving short-circuited intermediate tensors or Loop inputs)
        for (const edge of graph.edges.toArray()) {
            if (
                this.tryAsIntermediateTensor(edge.source) !== undefined ||
                this.tryAsIntermediateTensor(edge.target) !== undefined
            ) {
                continue;
            }
            if (loopPorts.has(edge.target.id)) {
                continue;
            }

            const srcLoop = loopPorts.get(edge.source.id);
            if (srcLoop !== undefined) {
                const outIdx = srcLoop.op.getOutgoers.targets
                    .toArray()
                    .findIndex((n) => n.id === edge.target.id);
                const srcDotId =
                    outIdx >= 0 && outIdx < srcLoop.outputDotIds.length
                        ? srcLoop.outputDotIds[outIdx]
                        : srcLoop.fallbackAnchorDotId;
                if (srcDotId !== undefined) {
                    const baseAttrs = this.getEdgeAttrs(edge);
                    const portTag = this.formatLoopOutputTag(srcLoop, Math.max(0, outIdx));
                    rootCrossScopeEdges.push(
                        Dot.edge(srcDotId, this.idPrefix + edge.target.id, {
                            ...baseAttrs,
                            label: combineEdgeLabel(portTag, baseAttrs["label"]),
                        }),
                    );
                }
                continue;
            }

            const srcIf = ifPorts.get(edge.source.id);
            if (srcIf !== undefined) {
                const outIdx = srcIf.op.getOutgoers.targets
                    .toArray()
                    .findIndex((n) => n.id === edge.target.id);
                const sources = this.resolveIfOutputSources(srcIf, Math.max(0, outIdx));
                const baseAttrs = this.getEdgeAttrs(edge);
                for (const src of sources) {
                    rootCrossScopeEdges.push(
                        Dot.edge(src.dotId, this.idPrefix + edge.target.id, {
                            ...baseAttrs,
                            label: combineEdgeLabel(src.portTag, baseAttrs["label"]),
                        }),
                    );
                }
                continue;
            }

            statements.push(this.edgeToDot(edge));
        }

        return statements;
    }

    public override toDot(graph: G): DotGraph {
        const dot = Dot.graph().graphAttrs(this.getGraphAttrs());
        const rootCrossScopeEdges: DotEdge[] = [];
        const statements = this.formatGraphStatements(
            graph,
            new Map(),
            new Map(),
            rootCrossScopeEdges,
        );
        dot.statements(...statements, ...rootCrossScopeEdges);
        return dot;
    }
}
