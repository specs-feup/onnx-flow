import type OnnxGraph from "../../ir/OnnxGraph.js";
import OperationNode from "../../ir/OperationNode.js";
import TensorNode from "../../ir/TensorNode.js";
import {
    DataType,
    type ConcreteValueNode,
    type KnownShape,
    type ValueNode,
} from "../../ir/OnnxTypes.js";
import { OpRegistry } from "../../schema/OpRegistry.js";
import { OpCategory } from "../../schema/OpSchema.js";
import type { PreferredLayout } from "../TargetProfile.js";
import type { GraphPass } from "../GraphPass.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    getIntAttr,
    getIntsAttr,
    getStringAttr,
    int64Vec,
    toStaticShape,
    topologicalSortOperationNodes,
} from "../../utils/index.js";

export interface LayoutLegalizationOptions {
    /** Desired 4D spatial data layout (`"NCHW"` is a no-op; `"NHWC"` legalizes to channel-last). */
    readonly targetLayout: PreferredLayout;
}

const NCHW_TO_NHWC = [0, 2, 3, 1];
const NHWC_TO_NCHW = [0, 3, 1, 2];

const NCHW_AXIS_TO_NHWC = [0, 3, 1, 2];

function permEquals(a: readonly number[], b: readonly number[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

function getProducerOp(node: ValueNode): OperationNode.Class | undefined {
    if (!node.is(TensorNode)) return undefined;
    return node.incomers.sources.filterIs(OperationNode).first();
}

function isNhwcToNchwTranspose(op: OperationNode.Class | undefined): boolean {
    if (op === undefined || op.type !== "Transpose") return false;
    return permEquals(getIntsAttr(op, "perm", []), NHWC_TO_NCHW);
}

function isNchwToNhwcTranspose(op: OperationNode.Class | undefined): boolean {
    if (op === undefined || op.type !== "Transpose") return false;
    return permEquals(getIntsAttr(op, "perm", []), NCHW_TO_NHWC);
}

function permuteShape4D(shape: KnownShape, perm: readonly number[]): KnownShape {
    if (shape.length !== 4) return shape;
    return [shape[perm[0]], shape[perm[1]], shape[perm[2]], shape[perm[3]]];
}

function mapAxisNchwToNhwc(axis: number): number {
    const norm = axis < 0 ? axis + 4 : axis;
    return norm >= 0 && norm < 4 ? NCHW_AXIS_TO_NHWC[norm] : axis;
}

/**
 * Legalizes 4D spatial subgraphs into channel-last `NHWC` layout while remaining 100%
 * valid executable ONNX:
 * 1. Rewrites 1×1 unit-stride `Conv` into native `NHWC` `MatMul (+ Add)` wrapped by
 *    boundary layout `Transpose`s (`[0,2,3,1]` / `[0,3,1,2]`).
 * 2. Sinks `NHWC → NCHW` (`[0,3,1,2]`) transposes forward across 4D layout-agnostic
 *    elementwise ops (adapting `[1, C, 1, 1]` channel broadcasts to `[1, 1, 1, C]`),
 *    `Concat` (remapping `axis`), and `GlobalAveragePool` (`ReduceMean(axes=[1,2])`).
 * 3. Cancels adjacent inverse layout transpose pairs (`[0,3,1,2] → [0,2,3,1]`).
 *
 * Every op/tensor executing in `NHWC` is tagged with `dataLayout: "NHWC"` / `layout: "NHWC"`.
 */
export class LayoutLegalizationPass implements GraphPass {
    public readonly name = "LayoutLegalization";
    private readonly targetLayout: PreferredLayout;

    constructor(options: LayoutLegalizationOptions) {
        this.targetLayout = options.targetLayout;
    }

    public run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        if (this.targetLayout !== "NHWC") return false;

        let anyChanged = false;

        // 1. Convert 1x1 Conv ops directly into NHWC MatMul (+ bias Add)
        if (this.lowerConv1x1ToNhwcMatMul(graph, historyManager)) {
            anyChanged = true;
        }

        // 2. Fixed-point sink of NHWC->NCHW transposes & inverse-pair cancellation
        for (let iter = 0; iter < 16; iter++) {
            let iterChanged = false;
            if (this.cancelInverseLayoutTransposes(graph, historyManager)) {
                iterChanged = true;
                anyChanged = true;
            }
            if (this.sinkNhwcToNchwTransposes(graph, historyManager)) {
                iterChanged = true;
                anyChanged = true;
            }
            if (this.cancelInverseLayoutTransposes(graph, historyManager)) {
                iterChanged = true;
                anyChanged = true;
            }
            if (!iterChanged) break;
        }

        return anyChanged;
    }

    private lowerConv1x1ToNhwcMatMul(
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
    ): boolean {
        let changed = false;
        for (const op of topologicalSortOperationNodes(graph)) {
            if (!graph.hasNode(op.id) || op.type !== "Conv") continue;
            const ins = op.getInputs();
            const outs = op.getOutputs();
            if (!ins || ins.length < 2 || outs.length !== 1) continue;

            const xDims = toStaticShape(ins[0].shape);
            const wDims = toStaticShape(ins[1].shape);
            if (xDims.length !== 4 || wDims.length !== 4) continue;
            if (wDims[0] <= 0 || wDims[1] <= 0 || wDims[2] !== 1 || wDims[3] !== 1) continue;

            const group = getIntAttr(op, "group", 1);
            if (group !== 1) continue;
            const strides = getIntsAttr(op, "strides", [1, 1]);
            if (strides.some((s) => s !== 1)) continue;
            const pads = getIntsAttr(op, "pads", [0, 0, 0, 0]);
            if (pads.some((p) => p !== 0)) continue;
            const autoPad = getStringAttr(op, "auto_pad", "NOTSET");
            if (
                autoPad !== "NOTSET" &&
                autoPad !== "VALID" &&
                autoPad !== "SAME_UPPER" &&
                autoPad !== "SAME_LOWER"
            ) {
                continue;
            }

            const outNode = outs[0];
            const dtype = (ins[0].literalType as DataType | undefined) ?? DataType.FLOAT;
            const cOut = wDims[0];
            const cIn = wDims[1];
            const xKnown = ins[0].shape as KnownShape;
            const xNhwcShape = permuteShape4D(xKnown, NCHW_TO_NHWC);
            const yNhwcShape: KnownShape = [xNhwcShape[0], xNhwcShape[1], xNhwcShape[2], cOut];
            const yNchwShape: KnownShape = [xKnown[0], cOut, xKnown[2], xKnown[3]];

            const tb = new TrackedGraphBuilder(
                graph,
                `NhwcConv1x1_${op.id}`,
                `Legalize 1x1 Conv '${op.id}' to NHWC MatMul`,
                `nhwc_c1x1_${op.id}`,
            );

            const [xNhwc] = tb.createOp(
                "Transpose",
                [ins[0] as ConcreteValueNode],
                { perm: NCHW_TO_NHWC },
                [{ type: dtype, shape: xNhwcShape }],
            );
            xNhwc.setMetadata("layout", "NHWC");

            const [w2d] = tb.createOp(
                "Reshape",
                [ins[1] as ConcreteValueNode, tb.createConstant(`w2d_sh`, int64Vec([cOut, cIn]))],
                {},
                [{ type: dtype, shape: [cOut, cIn] }],
            );
            const [wT] = tb.createOp("Transpose", [w2d], { perm: [1, 0] }, [
                { type: dtype, shape: [cIn, cOut] },
            ]);

            let [yNhwc] = tb.createOp("MatMul", [xNhwc, wT], {}, [
                { type: dtype, shape: yNhwcShape },
            ]);
            const mmOp = yNhwc.incomers.sources.filterIs(OperationNode).first();
            if (mmOp) mmOp.setMetadata("dataLayout", "NHWC");
            yNhwc.setMetadata("layout", "NHWC");

            if (ins.length > 2 && ins[2].id !== "") {
                [yNhwc] = tb.createOp("Add", [yNhwc, ins[2] as ConcreteValueNode], {}, [
                    { type: dtype, shape: yNhwcShape },
                ]);
                const addOp = yNhwc.incomers.sources.filterIs(OperationNode).first();
                if (addOp) addOp.setMetadata("dataLayout", "NHWC");
                yNhwc.setMetadata("layout", "NHWC");
            }

            const [yNchw] = tb.createOp("Transpose", [yNhwc], { perm: NHWC_TO_NCHW }, [
                { type: dtype, shape: yNchwShape },
            ]);

            const toRemove: (OperationNode.Class | TensorNode.Class)[] = [op];
            tb.replaceAllUsesWith(outNode, yNchw, toRemove);
            tb.removeNodes(toRemove);
            if (historyManager !== undefined) {
                historyManager.pushPatch(
                    tb.commitPatch({
                        passName: this.name,
                        sourceNodeIds: [op.id],
                        sourceOpTypes: [op.type],
                    }),
                );
            }
            changed = true;
        }
        return changed;
    }

    private sinkNhwcToNchwTransposes(
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
    ): boolean {
        const registry = OpRegistry.getInstance();
        const opset = graph.getTargetOpset();
        let changed = false;

        for (const op of topologicalSortOperationNodes(graph)) {
            if (!graph.hasNode(op.id) || op.regions.length > 0) continue;
            const ins = op.getInputs();
            const outs = op.getOutputs();
            if (!ins || ins.length === 0 || outs.length !== 1) continue;

            const outNode = outs[0];
            if (!Array.isArray(outNode.shape) || outNode.shape.length !== 4) continue;
            const outShape = outNode.shape as KnownShape;
            const dtype = (outNode.literalType as DataType | undefined) ?? DataType.FLOAT;

            // Case 1: GlobalAveragePool(Transpose_NHWC_to_NCHW(x)) -> ReduceMean(x, [1,2]) -> Transpose
            if (op.type === "GlobalAveragePool") {
                const p0 = getProducerOp(ins[0]);
                if (!isNhwcToNchwTranspose(p0)) continue;
                const xNhwc = p0!.getInputs()![0] as ConcreteValueNode;
                if (!Array.isArray(xNhwc.shape) || xNhwc.shape.length !== 4) continue;
                const nhwcInShape = xNhwc.shape as KnownShape;
                const nhwcOutShape: KnownShape = [nhwcInShape[0], 1, 1, nhwcInShape[3]];

                const tb = new TrackedGraphBuilder(
                    graph,
                    `NhwcGap_${op.id}`,
                    `Sink NHWC layout into GlobalAveragePool '${op.id}'`,
                    `nhwc_gap_${op.id}`,
                );
                const axesConst = tb.createConstant(`gap_ax`, int64Vec([1, 2]));
                const [rmOut] = tb.createOp("ReduceMean", [xNhwc, axesConst], { keepdims: 1 }, [
                    { type: dtype, shape: nhwcOutShape },
                ]);
                const rmOp = rmOut.incomers.sources.filterIs(OperationNode).first();
                if (rmOp) rmOp.setMetadata("dataLayout", "NHWC");
                rmOut.setMetadata("layout", "NHWC");

                const [yNchw] = tb.createOp("Transpose", [rmOut], { perm: NHWC_TO_NCHW }, [
                    { type: dtype, shape: outShape },
                ]);
                const toRemove: (OperationNode.Class | TensorNode.Class)[] = [op];
                tb.replaceAllUsesWith(outNode, yNchw, toRemove);
                tb.removeNodes(toRemove);
                if (historyManager !== undefined) {
                    historyManager.pushPatch(
                        tb.commitPatch({
                            passName: this.name,
                            sourceNodeIds: [op.id],
                            sourceOpTypes: [op.type],
                        }),
                    );
                }
                changed = true;
                continue;
            }

            // Case 2: Concat where all inputs come from NHWC->NCHW transposes
            if (op.type === "Concat") {
                const allFromNhwc = ins.every((inp) => isNhwcToNchwTranspose(getProducerOp(inp)));
                if (!allFromNhwc) continue;
                const origAxis = getIntAttr(op, "axis", 1);
                const nhwcAxis = mapAxisNchwToNhwc(origAxis);
                const nhwcIns = ins.map(
                    (inp) => getProducerOp(inp)!.getInputs()![0] as ConcreteValueNode,
                );
                const nhwcOutShape = permuteShape4D(outShape, NCHW_TO_NHWC);

                const tb = new TrackedGraphBuilder(
                    graph,
                    `NhwcConcat_${op.id}`,
                    `Sink NHWC layout into Concat '${op.id}'`,
                    `nhwc_cat_${op.id}`,
                );
                const [catNhwc] = tb.createOp("Concat", nhwcIns, { axis: nhwcAxis }, [
                    { type: dtype, shape: nhwcOutShape },
                ]);
                const catOp = catNhwc.incomers.sources.filterIs(OperationNode).first();
                if (catOp) catOp.setMetadata("dataLayout", "NHWC");
                catNhwc.setMetadata("layout", "NHWC");

                const [yNchw] = tb.createOp("Transpose", [catNhwc], { perm: NHWC_TO_NCHW }, [
                    { type: dtype, shape: outShape },
                ]);
                const toRemove: (OperationNode.Class | TensorNode.Class)[] = [op];
                tb.replaceAllUsesWith(outNode, yNchw, toRemove);
                tb.removeNodes(toRemove);
                if (historyManager !== undefined) {
                    historyManager.pushPatch(
                        tb.commitPatch({
                            passName: this.name,
                            sourceNodeIds: [op.id],
                            sourceOpTypes: [op.type],
                        }),
                    );
                }
                changed = true;
                continue;
            }

            // Case 3: Layout-agnostic 4D elementwise ops (unary / binary / ternary)
            const schema = registry.get(op.type, opset);
            if (schema?.category !== OpCategory.ElementWise) continue;

            const hasNhwcInput = ins.some((inp) => isNhwcToNchwTranspose(getProducerOp(inp)));
            if (!hasNhwcInput) continue;

            // Every input must either come from NHWC->NCHW, be scalar/1-elem, or be 4D channel-broadcast [1, C, 1, 1]
            let allCompatible = true;
            for (const inp of ins) {
                if (isNhwcToNchwTranspose(getProducerOp(inp))) continue;
                const s = toStaticShape(inp.shape);
                if (s.length === 0) continue;
                if (!s.includes(-1) && s.reduce((a, b) => a * b, 1) === 1) continue;
                if (s.length === 4) continue; // Can be transposed to NHWC (e.g. [1, C, 1, 1] -> [1, 1, 1, C])
                allCompatible = false;
                break;
            }
            if (!allCompatible) continue;

            const nhwcOutShape = permuteShape4D(outShape, NCHW_TO_NHWC);
            const tb = new TrackedGraphBuilder(
                graph,
                `NhwcEw_${op.id}`,
                `Sink NHWC layout into ${op.type} '${op.id}'`,
                `nhwc_ew_${op.id}`,
            );

            const nhwcIns: ConcreteValueNode[] = ins.map((inp) => {
                const prod = getProducerOp(inp);
                if (isNhwcToNchwTranspose(prod)) {
                    return prod!.getInputs()![0] as ConcreteValueNode;
                }
                const s = toStaticShape(inp.shape);
                if (s.length === 4) {
                    const inDt = (inp.literalType as DataType | undefined) ?? dtype;
                    const inNhwcShape = permuteShape4D(inp.shape as KnownShape, NCHW_TO_NHWC);
                    const [tIn] = tb.createOp(
                        "Transpose",
                        [inp as ConcreteValueNode],
                        { perm: NCHW_TO_NHWC },
                        [{ type: inDt, shape: inNhwcShape }],
                    );
                    return tIn;
                }
                return inp as ConcreteValueNode;
            });

            const [ewNhwc] = tb.createOp(op.type, nhwcIns, { ...op.attributes }, [
                { type: dtype, shape: nhwcOutShape },
            ]);
            const ewOp = ewNhwc.incomers.sources.filterIs(OperationNode).first();
            if (ewOp) ewOp.setMetadata("dataLayout", "NHWC");
            ewNhwc.setMetadata("layout", "NHWC");

            const [yNchw] = tb.createOp("Transpose", [ewNhwc], { perm: NHWC_TO_NCHW }, [
                { type: dtype, shape: outShape },
            ]);
            const toRemove: (OperationNode.Class | TensorNode.Class)[] = [op];
            tb.replaceAllUsesWith(outNode, yNchw, toRemove);
            tb.removeNodes(toRemove);
            if (historyManager !== undefined) {
                historyManager.pushPatch(
                    tb.commitPatch({
                        passName: this.name,
                        sourceNodeIds: [op.id],
                        sourceOpTypes: [op.type],
                    }),
                );
            }
            changed = true;
        }

        return changed;
    }

    private cancelInverseLayoutTransposes(
        graph: OnnxGraph.Class,
        historyManager?: HistoryManager,
    ): boolean {
        let changed = false;
        const toRemove: (OperationNode.Class | TensorNode.Class)[] = [];
        const srcIds: string[] = [];
        const srcTypes: string[] = [];

        const tb = new TrackedGraphBuilder(
            graph,
            "NhwcCancelTransposes",
            "Cancel inverse NCHW<->NHWC Transpose pairs",
            "nhwc_cancel",
        );

        for (const op of topologicalSortOperationNodes(graph)) {
            if (!graph.hasNode(op.id) || toRemove.includes(op) || op.type !== "Transpose") continue;
            const ins = op.getInputs();
            const outs = op.getOutputs();
            if (!ins || ins.length !== 1 || outs.length !== 1) continue;

            const prod = getProducerOp(ins[0]);
            if (prod === undefined || toRemove.includes(prod)) continue;
            const isInversePair =
                (isNchwToNhwcTranspose(op) && isNhwcToNchwTranspose(prod)) ||
                (isNhwcToNchwTranspose(op) && isNchwToNhwcTranspose(prod));
            if (!isInversePair) continue;

            const origSrc = prod.getInputs()![0] as ConcreteValueNode;
            tb.replaceAllUsesWith(outs[0], origSrc, toRemove);
            toRemove.push(op);
            srcIds.push(op.id);
            srcTypes.push(op.type);
            changed = true;
        }

        // Also prune any dead layout transposes whose outputs now have 0 consumers
        for (const op of graph.getOperationNodes().toArray()) {
            if (
                !graph.hasNode(op.id) ||
                toRemove.includes(op) ||
                (!isNhwcToNchwTranspose(op) && !isNchwToNhwcTranspose(op))
            ) {
                continue;
            }
            const outs = op.getOutputs();
            const outT = outs.length === 1 ? outs[0].tryAs(TensorNode) : undefined;
            if (outT !== undefined && outT.type === "intermediate" && outT.outgoers.length === 0) {
                toRemove.push(op);
                if (!toRemove.includes(outT)) toRemove.push(outT);
                changed = true;
            }
        }

        if (toRemove.length > 0) {
            tb.removeNodes(toRemove);
            if (historyManager !== undefined && srcIds.length > 0) {
                historyManager.pushPatch(
                    tb.commitPatch({
                        passName: this.name,
                        sourceNodeIds: srcIds,
                        sourceOpTypes: srcTypes,
                    }),
                );
            }
        }

        return changed;
    }
}
