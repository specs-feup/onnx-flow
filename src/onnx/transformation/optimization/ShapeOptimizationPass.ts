import type BaseNode from "@specs-feup/flow/graph/BaseNode";
import type OnnxGraph from "../../ir/OnnxGraph.js";
import { BaseGraphPass } from "../GraphPass.js";
import type OperationNode from "../../ir/OperationNode.js";
import ConstantNode from "../../ir/ConstantNode.js";
import TensorNode from "../../ir/TensorNode.js";
import RegionArgumentNode from "../../ir/RegionArgumentNode.js";
import {
    topologicalSortOperationNodes,
    toStaticShape,
    makeTensorProto,
} from "../../utils/index.js";
import { DataType } from "../../ir/OnnxTypes.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    cleanupOrphanConstant,
    collectCapturedIds,
    commitOptimizationPatch,
    createOptimizationBuilder,
} from "./OptimizationUtils.js";

/**
 * Folds static `Shape` ops, eliminates single-input `Concat`s, redundant `Identity`
 * and no-op `Reshape` ops, and simplifies degenerate shape math across all regions.
 */
export class ShapeOptimizationPass extends BaseGraphPass {
    public override readonly name = "ShapeOptimization";

    constructor(private readonly trackHistory: boolean = false) {
        super();
    }

    public override run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        // Recurse into nested Loop / If / Scan subgraphs first so inner shape math is simplified
        let globalChanged = this.runOnRegions(graph, historyManager);

        const capturedIds = collectCapturedIds(graph);
        const batchMode = !this.trackHistory || historyManager === undefined;

        let localChanged = true;

        // Run until we reach a fixed point (optimizing one shape might unlock another)
        while (localChanged) {
            localChanged = false;
            const ops = topologicalSortOperationNodes(graph);
            const deferredRemovals: BaseNode.Class[] = [];
            const deferredIds = new Set<string>();
            const orphanConstCandidates: ConstantNode.Class[] = [];
            const defRem = batchMode ? deferredRemovals : undefined;
            const defIds = batchMode ? deferredIds : undefined;
            const orph = batchMode ? orphanConstCandidates : undefined;

            for (const node of ops) {
                if (!graph.hasNode(node.id) || deferredIds.has(node.id)) continue;

                // 1. Fold Static Shapes
                if (
                    node.type === "Shape" &&
                    this.foldStaticShape(node, graph, historyManager, defRem, defIds)
                ) {
                    localChanged = true;
                    continue; // Node was removed, move to next
                }

                // 2. Eliminate Degenerate Ops (e.g., Concat of 1)
                if (
                    node.type === "Concat" &&
                    this.eliminateDegenerateConcat(node, graph, historyManager, defRem, defIds)
                ) {
                    localChanged = true;
                    continue;
                }

                // 3. Eliminate Redundant Identity & No-op Reshape Ops
                if (
                    node.type === "Identity" &&
                    this.eliminateRedundantIdentity(
                        node,
                        graph,
                        capturedIds,
                        historyManager,
                        defRem,
                        defIds,
                    )
                ) {
                    localChanged = true;
                    continue;
                }
                if (
                    node.type === "Reshape" &&
                    this.eliminateNoOpReshape(
                        node,
                        graph,
                        capturedIds,
                        historyManager,
                        defRem,
                        defIds,
                        orph,
                    )
                ) {
                    localChanged = true;
                    continue;
                }

                // 4. Scalarize 1x1 Math Operations (Legacy Port)
                if (["Add", "Sub", "Mul", "Div"].includes(node.type)) {
                    if (this.optimizeScalarMath(node, graph, historyManager, defRem, defIds)) {
                        localChanged = true;
                        continue;
                    }
                }

                // 5. MatMul Outer Product Optimization
                if (node.type === "MatMul") {
                    if (
                        this.optimizeOuterProductMatMul(node, graph, historyManager, defRem, defIds)
                    ) {
                        localChanged = true;
                        continue;
                    }
                }
            }

            if (batchMode && deferredRemovals.length > 0) {
                const batchBuilder = createOptimizationBuilder(
                    graph,
                    "ShapeOpt_batch",
                    "Remove simplified shape ops",
                    "opt_shape",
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
            if (localChanged) globalChanged = true;
        }

        return globalChanged;
    }

    /**
     * Replaces `Shape(X)` with a Constant if `X` has statically known dimensions.
     */
    private foldStaticShape(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
    ): boolean {
        const inputs = node.getInputs();
        if (!inputs || inputs.length === 0) return false;

        const target = inputs[0];
        const shape = toStaticShape(target.shape);

        // If the shape is fully known (no -1s) and not a scalar/unknown (length > 0)
        if (shape.length > 0 && !shape.includes(-1)) {
            const opId = node.id;
            const builder = createOptimizationBuilder(
                graph,
                `ShapeOpt_FoldShape_${opId}`,
                `Fold static Shape '${opId}'`,
                `opt_shape_${opId}`,
                this.trackHistory,
                historyManager,
            );

            const shapeConst = builder.createConstant(
                `static_shape_${target.id}`,
                makeTensorProto(DataType.INT64, [shape.length], shape),
            );

            const outNode = node.getOutputs()[0];
            if (deferredRemovals !== undefined) {
                builder.replaceAllUsesWith(outNode, shapeConst, deferredRemovals);
                deferredRemovals.push(node);
                deferredIds?.add(opId);
                deferredIds?.add(outNode.id);
            } else {
                builder.replaceAllUsesWith(outNode, shapeConst);
                builder.removeNode(node);
                commitOptimizationPatch(builder, historyManager, {
                    passName: this.name,
                    sourceNodeIds: [opId],
                    sourceOpTypes: ["Shape"],
                });
            }
            return true;
        }
        return false;
    }

    /**
     * A Concat with only 1 input is useless. Replace it with Identity.
     */
    private eliminateDegenerateConcat(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
    ): boolean {
        const inputs = node.getInputs();
        if (inputs && inputs.length === 1) {
            const opId = node.id;
            const builder = createOptimizationBuilder(
                graph,
                `ShapeOpt_Concat_${opId}`,
                `Replace single-input Concat '${opId}' with Identity`,
                `opt_concat_${opId}`,
                this.trackHistory,
                historyManager,
            );

            // Just pass the single input straight through
            const [identity] = builder.createOp("Identity", [inputs[0]]);

            const outNode = node.getOutputs()[0];
            if (deferredRemovals !== undefined) {
                builder.replaceAllUsesWith(outNode, identity, deferredRemovals);
                deferredRemovals.push(node);
                deferredIds?.add(opId);
                deferredIds?.add(outNode.id);
            } else {
                builder.replaceAllUsesWith(outNode, identity);
                builder.removeNode(node);
                commitOptimizationPatch(builder, historyManager, {
                    passName: this.name,
                    sourceNodeIds: [opId],
                    sourceOpTypes: ["Concat"],
                });
            }
            return true;
        }
        return false;
    }

    /**
     * Bypasses a non-staging `Identity` whose output is a locally consumed intermediate
     * tensor (preserving `cacheRead` staging nodes, graph outputs, and region captures).
     */
    private eliminateRedundantIdentity(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
    ): boolean {
        if (node.getMetadata("cacheRead") === true) return false;
        const inputs = node.getInputs();
        const outputs = node.getOutputs();
        if (!inputs || inputs.length !== 1 || outputs.length !== 1) return false;

        const src = inputs[0];
        const out = outputs[0];
        if (
            !graph.hasNode(src.id) ||
            deferredIds?.has(src.id) === true ||
            src.is(RegionArgumentNode)
        ) {
            return false;
        }
        if (!out.is(TensorNode)) return false;
        const outTensor = out.as(TensorNode);
        if (outTensor.type !== "intermediate" || outTensor.outgoers.length === 0) return false;
        if (capturedIds.has(outTensor.id)) return false;

        const opId = node.id;
        const builder = createOptimizationBuilder(
            graph,
            `ShapeOpt_Identity_${opId}`,
            `Eliminate redundant Identity '${opId}'`,
            `opt_id_${opId}`,
            this.trackHistory,
            historyManager,
        );
        if (deferredRemovals !== undefined) {
            builder.replaceAllUsesWith(outTensor, src, deferredRemovals);
            deferredRemovals.push(node);
            deferredIds?.add(opId);
            deferredIds?.add(outTensor.id);
        } else {
            builder.replaceAllUsesWith(outTensor, src);
            builder.removeNode(node);
            if (graph.hasNode(outTensor.id) && outTensor.outgoers.length === 0) {
                builder.removeNode(outTensor);
            }
            commitOptimizationPatch(builder, historyManager, {
                passName: this.name,
                sourceNodeIds: [opId],
                sourceOpTypes: ["Identity"],
            });
        }
        return true;
    }

    /**
     * Removes a `Reshape` whose input and output have identical static shapes
     * (preserving graph outputs and tensors captured by nested regions).
     */
    private eliminateNoOpReshape(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        capturedIds: Set<string>,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
        orphanConstCandidates?: ConstantNode.Class[],
    ): boolean {
        const inputs = node.getInputs();
        const outputs = node.getOutputs();
        if (!inputs || inputs.length < 2 || outputs.length !== 1) return false;

        const src = inputs[0];
        const out = outputs[0];
        if (
            !graph.hasNode(src.id) ||
            deferredIds?.has(src.id) === true ||
            src.is(RegionArgumentNode)
        ) {
            return false;
        }
        if (!out.is(TensorNode)) return false;
        const outTensor = out.as(TensorNode);
        if (outTensor.type !== "intermediate" || outTensor.outgoers.length === 0) return false;
        if (capturedIds.has(outTensor.id)) return false;

        const shapeIn = toStaticShape(src.shape);
        const shapeOut = toStaticShape(outTensor.shape);
        if (
            shapeIn.length === 0 ||
            shapeIn.includes(-1) ||
            shapeIn.length !== shapeOut.length ||
            shapeIn.some((d, i) => d !== shapeOut[i])
        ) {
            return false;
        }

        const opId = node.id;
        const shapeArg = inputs[1];
        const builder = createOptimizationBuilder(
            graph,
            `ShapeOpt_NoOpReshape_${opId}`,
            `Eliminate no-op Reshape '${opId}'`,
            `opt_noop_reshape_${opId}`,
            this.trackHistory,
            historyManager,
        );
        if (deferredRemovals !== undefined) {
            builder.replaceAllUsesWith(outTensor, src, deferredRemovals);
            deferredRemovals.push(node);
            deferredIds?.add(opId);
            deferredIds?.add(outTensor.id);
            if (shapeArg.is(ConstantNode)) {
                orphanConstCandidates?.push(shapeArg.as(ConstantNode));
            }
        } else {
            builder.replaceAllUsesWith(outTensor, src);
            builder.removeNode(node);
            if (graph.hasNode(outTensor.id) && outTensor.outgoers.length === 0) {
                builder.removeNode(outTensor);
            }
            cleanupOrphanConstant(shapeArg, graph, capturedIds, builder);
            commitOptimizationPatch(builder, historyManager, {
                passName: this.name,
                sourceNodeIds: [opId],
                sourceOpTypes: ["Reshape"],
            });
        }
        return true;
    }

    /**
     * Ports the legacy 1x1 shape optimization to standard ONNX.
     * Replaces Add( [1,1], [1,1] ) with Gather(0) -> Math -> Reshape([1,1])
     */
    private optimizeScalarMath(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
    ): boolean {
        const inputs = node.getInputs();
        if (!inputs || inputs.length !== 2) return false;

        const A = inputs[0];
        const B = inputs[1];

        const shapeA = toStaticShape(A.shape);
        const shapeB = toStaticShape(B.shape);

        // Check if both are exactly [1, 1]
        const isOneByOne = (s: number[]) => s.length === 2 && s[0] === 1 && s[1] === 1;

        if (isOneByOne(shapeA) && isOneByOne(shapeB)) {
            const opId = node.id;
            const opType = node.type;
            const builder = createOptimizationBuilder(
                graph,
                `ShapeOpt_ScalarMath_${opId}`,
                `Scalarize 1x1 ${opType} '${opId}'`,
                `opt_scalar_${opId}`,
                this.trackHistory,
                historyManager,
            );

            // Equivalent to legacy "zero_offset"
            const zeroIdx = builder.createConstant(
                `zero_idx_${opId}`,
                makeTensorProto(DataType.INT64, [1], [0]),
            );
            const flatShape = builder.createConstant(
                `flat_${opId}`,
                makeTensorProto(DataType.INT64, [1], [-1]),
            );

            // Equivalent to Legacy "Load": Flatten to 1D, then Gather index 0 to make it a 0D scalar
            const [flatA] = builder.createOp("Reshape", [A, flatShape]);
            const [loadA] = builder.createOp("Gather", [flatA, zeroIdx], { axis: 0 });

            const [flatB] = builder.createOp("Reshape", [B, flatShape]);
            const [loadB] = builder.createOp("Gather", [flatB, zeroIdx], { axis: 0 });

            // Squeeze to pure 0D scalars
            const zeroAxis = builder.createConstant(
                `ax_${opId}`,
                makeTensorProto(DataType.INT64, [1], [0]),
            );
            const [scalarA] = builder.createOp("Squeeze", [loadA, zeroAxis]);
            const [scalarB] = builder.createOp("Squeeze", [loadB, zeroAxis]);

            // Perform Math on scalars
            const [mathOut] = builder.createOp(opType, [scalarA, scalarB]);

            // Equivalent to Legacy "Store": Reshape the 0D result back to [1, 1] for the rest of the graph
            const outShape = builder.createConstant(
                `out_sh_${opId}`,
                makeTensorProto(DataType.INT64, [2], [1, 1]),
            );
            const [storeOut] = builder.createOp("Reshape", [mathOut, outShape]);

            const outNode = node.getOutputs()[0];
            if (deferredRemovals !== undefined) {
                builder.replaceAllUsesWith(outNode, storeOut, deferredRemovals);
                deferredRemovals.push(node);
                deferredIds?.add(opId);
                deferredIds?.add(outNode.id);
            } else {
                builder.replaceAllUsesWith(outNode, storeOut);
                builder.removeNode(node);
                commitOptimizationPatch(builder, historyManager, {
                    passName: this.name,
                    sourceNodeIds: [opId],
                    sourceOpTypes: [opType],
                });
            }
            return true;
        }

        return false;
    }

    /**
     * Replaces an Outer Product MatMul with a broadcasted element-wise Mul.
     * Matches: MatMul( [M, 1], [1, N] ) -> Mul( [M, 1], [1, N] )
     */
    private optimizeOuterProductMatMul(
        node: OperationNode.Class,
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
        deferredRemovals?: BaseNode.Class[],
        deferredIds?: Set<string>,
    ): boolean {
        const inputs = node.getInputs();
        if (!inputs || inputs.length !== 2) return false;

        const A = inputs[0];
        const B = inputs[1];

        const shapeA = toStaticShape(A.shape);
        const shapeB = toStaticShape(B.shape);

        // For simplicity in the base version, we only match explicit 2D tensors.
        // (ONNX MatMul has complex broadcasting for 3D/4D and 1D tensors)
        if (shapeA.length === 2 && shapeB.length === 2) {
            const K_A = shapeA[1]; // Inner dimension of A
            const K_B = shapeB[0]; // Inner dimension of B

            // If the shared inner dimension is exactly 1, it's an outer product!
            if (K_A === 1 && K_B === 1) {
                const opId = node.id;
                const builder = createOptimizationBuilder(
                    graph,
                    `ShapeOpt_OuterMatMul_${opId}`,
                    `Replace outer-product MatMul '${opId}' with Mul`,
                    `opt_outer_prod_${opId}`,
                    this.trackHistory,
                    historyManager,
                );

                // Mul will automatically broadcast [M, 1] and [1, N] to [M, N]
                const [mulOut] = builder.createOp("Mul", [A, B]);

                const outNode = node.getOutputs()[0];
                if (deferredRemovals !== undefined) {
                    builder.replaceAllUsesWith(outNode, mulOut, deferredRemovals);
                    deferredRemovals.push(node);
                    deferredIds?.add(opId);
                    deferredIds?.add(outNode.id);
                } else {
                    builder.replaceAllUsesWith(outNode, mulOut);
                    builder.removeNode(node);
                    commitOptimizationPatch(builder, historyManager, {
                        passName: this.name,
                        sourceNodeIds: [opId],
                        sourceOpTypes: ["MatMul"],
                    });
                }

                return true;
            }
        }

        return false;
    }
}
