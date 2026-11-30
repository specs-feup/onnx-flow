import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import OperationNode from "../../ir/OperationNode.js";
import ConstantNode from "../../ir/ConstantNode.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";
import type { ValueNode } from "../../ir/OnnxTypes.js";
import { DataType } from "../../ir/OnnxTypes.js";
import type { GraphBuilder } from "../../ir/GraphBuilder.js";
import {
    getIntAttr,
    getIntsAttr,
    makeTensorProto,
    readTensorData,
    topologicalSortOperationNodes,
    toStaticShape,
} from "../../utils/index.js";
import { BaseGraphPass } from "../GraphPass.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    asRewritableIntermediate,
    cleanupOrphanConstant,
    collectCapturedIds,
    commitOptimizationPatch,
    createOptimizationBuilder,
} from "./OptimizationUtils.js";

const INT_DTYPES = new Set<DataType>([DataType.INT32, DataType.INT64]);

function isAllValue(node: ValueNode, expected: number): boolean {
    if (!node.is(ConstantNode)) return false;
    const vals = readTensorData(node);
    return vals !== undefined && vals.length > 0 && vals.every((v) => v === expected);
}

function sameKnownShape(a: ValueNode, b: ValueNode): boolean {
    const sa = toStaticShape(a.shape);
    const sb = toStaticShape(b.shape);
    if (sa.length !== sb.length) return false;
    if (sa.includes(-1) || sb.includes(-1)) return false;
    return sa.every((d, i) => d === sb[i]);
}

function isIdentityPerm(perm: readonly number[]): boolean {
    return perm.every((p, i) => p === i);
}

/**
 * Performs safe, semantics-preserving algebraic identity and view-chain simplifications
 * across all nested regions:
 * - `Add(x, 0)`, `Add(0, x)`, `Sub(x, 0)`, `Mul(x, 1)`, `Mul(1, x)`, `Div(x, 1)` → `x`
 * - Integer `Mul(x, 0)` / `Mul(0, x)` → zero constant (preserving IEEE float NaN/Inf rules)
 * - No-op `Cast(x, to = x.dtype)` → `x`
 * - Identity `Transpose(x, [0..r-1])` → `x` and chained `Transpose(Transpose(x, p1), p2)` composition
 * - Chained `Reshape(Reshape(x, s1), s2)` → `Reshape(x, s2)` when `s2` has no `0` copy-dims
 */
export class AlgebraicSimplificationPass extends BaseGraphPass {
    public override readonly name = "AlgebraicSimplification";

    constructor(
        private readonly maxZeroFillElements: number = 4096,
        private readonly trackHistory: boolean = false,
    ) {
        super();
    }

    public override run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        let globalChanged = this.runOnRegions(graph, historyManager);
        const capturedIds = collectCapturedIds(graph);
        const batchMode = !this.trackHistory || historyManager === undefined;

        let localChanged = true;
        while (localChanged) {
            localChanged = false;
            const ops = topologicalSortOperationNodes(graph);
            const deferredRemovals: BaseNode.Class[] = [];
            const deferredIds = new Set<string>();
            const orphanConstCandidates: ConstantNode.Class[] = [];

            for (const op of ops) {
                if (!graph.hasNode(op.id) || deferredIds.has(op.id)) continue;
                const outputs = op.getOutputs();
                if (op.type === "Dropout") {
                    if (
                        this.tryEliminateInferenceDropout(
                            op,
                            outputs,
                            graph,
                            capturedIds,
                            historyManager,
                            batchMode ? deferredRemovals : undefined,
                            batchMode ? deferredIds : undefined,
                            batchMode ? orphanConstCandidates : undefined,
                        )
                    ) {
                        localChanged = true;
                        globalChanged = true;
                    }
                    continue;
                }
                if (outputs.length !== 1) continue;

                const outTensor = asRewritableIntermediate(outputs[0], capturedIds);
                if (outTensor === undefined || outTensor.outgoers.length === 0) continue;

                if (
                    this.trySimplifyOp(
                        op,
                        outTensor,
                        graph,
                        capturedIds,
                        historyManager,
                        batchMode ? deferredRemovals : undefined,
                        batchMode ? deferredIds : undefined,
                        batchMode ? orphanConstCandidates : undefined,
                    )
                ) {
                    localChanged = true;
                    globalChanged = true;
                }
            }

            if (batchMode && deferredRemovals.length > 0) {
                const batchBuilder = createOptimizationBuilder(
                    graph,
                    "AlgSimp_batch",
                    "Remove simplified ops",
                    "alg",
                    false,
                );
                batchBuilder.removeNodes(deferredRemovals);
                const deadConsts = orphanConstCandidates.filter(
                    (c) => graph.hasNode(c.id) && c.outgoers.length === 0 && !capturedIds.has(c.id),
                );
                if (deadConsts.length > 0) {
                    batchBuilder.removeNodes(deadConsts);
                }
            }
        }

        return globalChanged;
    }

    /**
     * Eliminates inference-mode `Dropout(data, [ratio], [training_mode]) -> (output, [mask])`
     * when `training_mode` is absent or statically false (`0`) and any optional `mask` output
     * has no live consumers.
     */
    private tryEliminateInferenceDropout(
        op: OperationNode.Class,
        outputs: ValueNode[],
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
        orphanConstCandidates?: ConstantNode.Class[],
    ): boolean {
        if (outputs.length < 1 || outputs.length > 2) return false;
        const inputs = op.getInputs() ?? [];
        if (inputs.length < 1) return false;

        // If training_mode (3rd input) is provided, only elide when statically false (0).
        if (inputs.length >= 3) {
            const tm = inputs[2];
            if (!tm.is(ConstantNode)) return false;
            const vals = readTensorData(tm);
            if (vals === undefined || vals.length === 0 || vals.some((v) => v !== 0)) {
                return false;
            }
        }

        const outTensor = asRewritableIntermediate(outputs[0], capturedIds);
        if (outTensor === undefined || outTensor.outgoers.length === 0) return false;

        const maskOut = outputs.length === 2 ? outputs[1] : undefined;
        if (maskOut !== undefined) {
            const deadMask = asRewritableIntermediate(maskOut, capturedIds);
            if (deadMask === undefined || deadMask.outgoers.length > 0) return false;
        }

        const dataIn = inputs[0];
        if (!graph.hasNode(dataIn.id) || dataIn.is(RegionArgumentNode)) return false;

        const builder = createOptimizationBuilder(
            graph,
            `AlgDropout_${op.id}`,
            `Eliminate inference-mode Dropout '${op.id}'`,
            `alg_drop_${op.id}`,
            this.trackHistory,
            historyManager,
        );
        if (maskOut !== undefined && graph.hasNode(maskOut.id)) {
            if (deferredRemovals !== undefined) {
                deferredRemovals.push(maskOut);
                deferredIds?.add(maskOut.id);
            } else {
                builder.removeNode(maskOut);
            }
        }
        return this.bypassWith(
            op,
            outTensor,
            dataIn,
            graph,
            capturedIds,
            historyManager,
            builder,
            deferredRemovals,
            deferredIds,
            orphanConstCandidates,
        );
    }

    private bypassWith(
        op: OperationNode.Class,
        outTensor: ValueNode,
        replacement: ValueNode,
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
        historyManager?: HistoryManager,
        existingBuilder?: GraphBuilder,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
        orphanConstCandidates?: ConstantNode.Class[],
    ): boolean {
        if (
            !graph.hasNode(replacement.id) ||
            deferredIds?.has(replacement.id) === true ||
            replacement.is(RegionArgumentNode)
        ) {
            return false;
        }
        const opId = op.id;
        const opType = op.type;
        const inputs = op.getInputs() ?? [];
        const builder =
            existingBuilder ??
            createOptimizationBuilder(
                graph,
                `AlgSimp_${opId}`,
                `Simplify ${opType} '${opId}'`,
                `alg_${opId}`,
                this.trackHistory,
                historyManager,
            );
        if (deferredRemovals !== undefined) {
            builder.replaceAllUsesWith(outTensor, replacement, deferredRemovals);
            deferredRemovals.push(op);
            deferredIds?.add(opId);
            deferredIds?.add(outTensor.id);
            for (const inp of inputs) {
                if (inp.id !== replacement.id && inp.is(ConstantNode)) {
                    orphanConstCandidates?.push(inp.as(ConstantNode));
                }
            }
            return true;
        }
        builder.replaceAllUsesWith(outTensor, replacement);
        builder.removeNode(op);
        if (graph.hasNode(outTensor.id) && outTensor.outgoers.length === 0) {
            builder.removeNode(outTensor);
        }
        for (const inp of inputs) {
            if (inp.id !== replacement.id) {
                cleanupOrphanConstant(inp, graph, capturedIds, builder);
            }
        }
        commitOptimizationPatch(builder, historyManager, {
            passName: this.name,
            sourceNodeIds: [opId],
            sourceOpTypes: [opType],
        });
        return true;
    }

    private trySimplifyOp(
        op: OperationNode.Class,
        outTensor: ValueNode,
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
        orphanConstCandidates?: ConstantNode.Class[],
    ): boolean {
        const inputs = op.getInputs() ?? [];
        const doBypass = (replacement: ValueNode, existingBuilder?: GraphBuilder): boolean =>
            this.bypassWith(
                op,
                outTensor,
                replacement,
                graph,
                capturedIds,
                historyManager,
                existingBuilder,
                deferredRemovals,
                deferredIds,
                orphanConstCandidates,
            );

        // 1. Additive identities: Add(x, 0), Add(0, x), Sub(x, 0)
        if ((op.type === "Add" || op.type === "Sub") && inputs.length === 2) {
            const [a, b] = inputs;
            if (isAllValue(b, 0) && sameKnownShape(a, outTensor)) {
                return doBypass(a);
            }
            if (op.type === "Add" && isAllValue(a, 0) && sameKnownShape(b, outTensor)) {
                return doBypass(b);
            }
        }

        // 2. Multiplicative identities & integer zero annihilation
        if ((op.type === "Mul" || op.type === "Div") && inputs.length === 2) {
            const [a, b] = inputs;
            if (isAllValue(b, 1) && sameKnownShape(a, outTensor)) {
                return doBypass(a);
            }
            if (op.type === "Mul" && isAllValue(a, 1) && sameKnownShape(b, outTensor)) {
                return doBypass(b);
            }
            if (
                op.type === "Mul" &&
                INT_DTYPES.has(outTensor.literalType) &&
                (isAllValue(a, 0) || isAllValue(b, 0))
            ) {
                const outShape = toStaticShape(outTensor.shape);
                const size = outShape.reduce((acc, d) => acc * d, 1);
                if (!outShape.includes(-1) && size <= this.maxZeroFillElements) {
                    const builder = createOptimizationBuilder(
                        graph,
                        `AlgZero_${op.id}`,
                        `Fold integer Mul-by-zero '${op.id}'`,
                        `alg_zero_${op.id}`,
                        this.trackHistory,
                        historyManager,
                    );
                    const zeroConst = builder.createConstant(
                        `zero_${op.id}`,
                        makeTensorProto(outTensor.literalType, outShape, new Array(size).fill(0)),
                    );
                    return doBypass(zeroConst, builder);
                }
            }
        }

        // 3. No-op Cast
        if (op.type === "Cast" && inputs.length === 1) {
            const to = getIntAttr(op, "to", DataType.UNDEFINED) as DataType;
            if (to !== DataType.UNDEFINED && inputs[0].literalType === to) {
                return doBypass(inputs[0]);
            }
        }

        // 4. Identity & chained Transpose composition
        if (op.type === "Transpose" && inputs.length === 1) {
            const src = inputs[0];
            const rank = src.shape.length;
            if (rank > 0) {
                const defaultPerm = Array.from({ length: rank }, (_, i) => rank - 1 - i);
                const perm = getIntsAttr(op, "perm", defaultPerm);
                if (perm.length === rank && isIdentityPerm(perm)) {
                    return doBypass(src);
                }

                // Compose Transpose(Transpose(x, p1), p2) -> Transpose(x, p2[p1])
                const prod = src.incomers.sources.filterIs(OperationNode).first();
                if (
                    prod !== undefined &&
                    prod.type === "Transpose" &&
                    deferredIds?.has(prod.id) !== true
                ) {
                    const grandIn = prod.getInputs()?.[0];
                    if (
                        grandIn !== undefined &&
                        graph.hasNode(grandIn.id) &&
                        deferredIds?.has(grandIn.id) !== true &&
                        !grandIn.is(RegionArgumentNode)
                    ) {
                        const p1 = getIntsAttr(prod, "perm", defaultPerm);
                        if (p1.length === rank && perm.length === rank) {
                            const composed = perm.map((p) => p1[p]);
                            if (isIdentityPerm(composed)) {
                                return doBypass(grandIn);
                            }
                            const builder = createOptimizationBuilder(
                                graph,
                                `AlgComposeTr_${op.id}`,
                                `Compose chained Transpose '${op.id}'`,
                                `alg_tr_${op.id}`,
                                this.trackHistory,
                                historyManager,
                            );
                            const [newTr] = builder.createOp(
                                "Transpose",
                                [grandIn],
                                { perm: composed },
                                [
                                    {
                                        type: outTensor.literalType,
                                        shape: toStaticShape(outTensor.shape),
                                    },
                                ],
                            );
                            return doBypass(newTr, builder);
                        }
                    }
                }
            }
        }

        // 5. Chained Reshape collapse: Reshape(Reshape(x, s1), s2) -> Reshape(x, s2)
        if (op.type === "Reshape" && inputs.length === 2) {
            const [src, shapeSpec] = inputs;
            const prod = src.incomers.sources.filterIs(OperationNode).first();
            if (
                prod !== undefined &&
                prod.type === "Reshape" &&
                deferredIds?.has(prod.id) !== true
            ) {
                const grandIn = prod.getInputs()?.[0];
                const allowZero = getIntAttr(op, "allowzero", 0);
                const specVals = shapeSpec.is(ConstantNode) ? readTensorData(shapeSpec) : undefined;
                const safeToCollapse =
                    allowZero === 1 || (specVals !== undefined && !specVals.includes(0));
                if (
                    safeToCollapse &&
                    grandIn !== undefined &&
                    graph.hasNode(grandIn.id) &&
                    deferredIds?.has(grandIn.id) !== true &&
                    !grandIn.is(RegionArgumentNode)
                ) {
                    const builder = createOptimizationBuilder(
                        graph,
                        `AlgCollapseRs_${op.id}`,
                        `Collapse chained Reshape '${op.id}'`,
                        `alg_rs_${op.id}`,
                        this.trackHistory,
                        historyManager,
                    );
                    const [newRs] = builder.createOp(
                        "Reshape",
                        [grandIn, shapeSpec],
                        { ...op.attributes },
                        [{ type: outTensor.literalType, shape: toStaticShape(outTensor.shape) }],
                    );
                    return doBypass(newRs, builder);
                }
            }
        }

        return false;
    }
}
