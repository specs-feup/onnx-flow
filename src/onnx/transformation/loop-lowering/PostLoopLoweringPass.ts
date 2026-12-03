import type OnnxGraph from "../../ir/OnnxGraph.js";
import type { GraphPass } from "../PassManager.js";
import type OperationNode from "../../ir/OperationNode.js";
import ConstantNode from "../../ir/ConstantNode.js";
import { DataType, type ConcreteValueNode, type KnownShape } from "../../ir/OnnxTypes.js";
import { OpRegistry } from "../../schema/OpRegistry.js";
import { OpCategory } from "../../schema/OpSchema.js";
import type { IndexingMode, RecipeFilterOptions } from "../../../DecompositionOptions.js";
import {
    isOpNativeForCanonicalization,
    isOpNativeForLoopLowering,
    type RecipeSelectionStrategy,
    type TargetProfile,
} from "../TargetProfile.js";
import {
    getIntAttr,
    getIntsAttr,
    int64Vec,
    readConstIntegerVectorFromTensorNode,
    readTensorData,
    scalarInt64,
    toStaticShape,
} from "../../utils/index.js";
import { getSubgraphMeta } from "../../ir/GraphBuilder.js";
import inferShapes, { propagateToRegion } from "../../schema/InferShapes.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import { CanonicalizationPass } from "../canonicalization/CanonicalizationPass.js";
import { InferShapesPass } from "../InferShapesPass.js";
import { LoopLoweringPass } from "./LoopLoweringPass.js";
import { emitScalarIntDivMod } from "./ScalarIntDivMod.js";
import type { ScheduleConfig } from "../schedule/Schedule.js";

const POST_LOOP_SCALAR_OPS = new Set(["Div", "Reciprocal", "Sqrt", "Log", "Ceil"]);
const POST_LOOP_TENSOR_OPS = new Set(["Mul", "Add", "Sub", "Pad"]);
let nextPostLoopScopeId = 0;

export interface PostLoopLoweringOptions {
    loopLowering: boolean;
    coalesce: boolean;
    fuse: boolean;
    indexingMode: IndexingMode;
    useScanOutputs: boolean;
    fuseMultiOutput: boolean;
    schedule?: ScheduleConfig;
    nativePrimitives?: ReadonlySet<string>;
    nativeTensorOps?: ReadonlySet<string>;
    targetProfile?: TargetProfile;
    recipeFilter?: RecipeFilterOptions;
    recipeSelection?: RecipeSelectionStrategy;
}

/**
 * Post-loop lowering pass executed when `canonicalize && loopLowering && recurse`
 * are enabled.
 *
 * Loop lowering can synthesize depth-0 helper ops (such as float `Div`/`Sqrt`,
 * tensor `Add`/`Mul`/`Pad`, or zero-fill `Expand` carry buffers). This pass
 * canonicalizes and re-lowers any remaining depth-0 non-native ops, then lowers
 * zero-fill `Expand(0, shape)` carry allocations into `ConstantOfShape (+ Cast)`.
 */
export class PostLoopLoweringPass implements GraphPass {
    public readonly name = "PostLoopDepth0Lower";

    constructor(private readonly options: PostLoopLoweringOptions) {}

    public run(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        return this.runRecursive(graph, historyManager, 0);
    }

    private runRecursive(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager,
        depth: number,
    ): boolean {
        let changed = this.runOnSingleGraph(graph, historyManager);

        if (depth < 8) {
            const meta = getSubgraphMeta(graph);
            if (meta.hasNestedRegions) {
                for (const op of [...meta.regionOps]) {
                    if (!graph.hasNode(op.id)) continue;
                    if (op.getMetadata("scalarIntDivModLoop") === true) continue;
                    const isScalarized =
                        op.getMetadata("scalarizedLoop") === true ||
                        op.getMetadata("vectorizedLoop") === true ||
                        op.getMetadata("tiledMatrixLoop") === true;
                    for (const region of op.regions) {
                        propagateToRegion(graph, region);
                        inferShapes(region);
                        const subChanged = isScalarized
                            ? this.lowerScalarIntDivModRecursive(region, historyManager, depth + 1)
                            : this.runRecursive(region, historyManager, depth + 1);
                        if (subChanged) {
                            changed = true;
                            inferShapes(region);
                        }
                    }
                }
            }
        }

        return changed;
    }

    private runOnSingleGraph(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        let changed = false;

        // Lower zero-fill Expand(0, shape) carry allocations BEFORE canonicalization so
        // LowerExpandRecipe does not rewrite them into tensor Add(ConstantOfShape, 0)
        // ops that the subsequent LoopLoweringPass would then wrap in pointless Loops.
        if (this.lowerZeroFillExpands(graph, historyManager)) {
            changed = true;
        }

        if (this.hasPostLoopTarget(graph)) {
            const canonPass = new CanonicalizationPass(undefined, {
                loopLowering: this.options.loopLowering,
                recurse: false,
                ...(this.options.schedule !== undefined ? { schedule: this.options.schedule } : {}),
                ...(this.options.nativePrimitives !== undefined
                    ? { nativePrimitives: this.options.nativePrimitives }
                    : {}),
                ...(this.options.targetProfile !== undefined
                    ? { targetProfile: this.options.targetProfile }
                    : {}),
                ...(this.options.recipeFilter !== undefined
                    ? { recipeFilter: this.options.recipeFilter }
                    : {}),
                ...(this.options.recipeSelection !== undefined
                    ? { recipeSelection: this.options.recipeSelection }
                    : {}),
            });
            if (canonPass.run(graph, historyManager)) {
                changed = true;
            }
            new InferShapesPass().run(graph);

            if (this.needsSecondLoopPass(graph)) {
                const loopPass = new LoopLoweringPass({
                    coalesce: this.options.coalesce,
                    fuse: this.options.fuse,
                    indexingMode: this.options.indexingMode,
                    useScanOutputs: this.options.useScanOutputs,
                    fuseMultiOutput: this.options.fuseMultiOutput,
                    ...(this.options.schedule !== undefined
                        ? { schedule: this.options.schedule }
                        : {}),
                    ...(this.options.nativeTensorOps !== undefined
                        ? { nativeTensorOps: this.options.nativeTensorOps }
                        : {}),
                    ...(this.options.targetProfile !== undefined
                        ? { targetProfile: this.options.targetProfile }
                        : {}),
                    ...(this.options.recipeFilter !== undefined
                        ? { recipeFilter: this.options.recipeFilter }
                        : {}),
                    ...(this.options.recipeSelection !== undefined
                        ? { recipeSelection: this.options.recipeSelection }
                        : {}),
                });
                if (loopPass.run(graph, historyManager)) {
                    changed = true;
                }
            }
        }

        // Catch any new zero-fill Expand carry allocations emitted by the second loop pass.
        if (this.lowerZeroFillExpands(graph, historyManager)) {
            changed = true;
        }

        // Unroll fixed-length 1D integer ReduceProd shape/carry calculations (len 1..8)
        // into native Gather + scalar Mul chains when ReduceProd is not target-native.
        if (this.unrollSmallShapeReduceProds(graph, historyManager)) {
            changed = true;
        }

        // Lower residual 0D INT64/INT32 Div and Mod (e.g., dynamic shape / PadLoop index math)
        // when Div or Mod is not target-native.
        if (this.lowerScalarIntDivMod(graph, historyManager)) {
            changed = true;
        }

        return changed;
    }

    private isFloatType(dt?: DataType): boolean {
        return (
            dt === undefined ||
            dt === DataType.UNDEFINED ||
            dt === DataType.FLOAT ||
            dt === DataType.DOUBLE ||
            dt === DataType.FLOAT16 ||
            dt === DataType.BFLOAT16
        );
    }

    private isNon0DOp(op: OperationNode.Class): boolean {
        return (op.getInputs() ?? []).some(
            (inp) => Array.isArray(inp.shape) && inp.shape.length > 0,
        );
    }

    private isZeroFillExpand(op: OperationNode.Class): boolean {
        if (op.type !== "Expand") return false;
        const ins = op.getInputs() ?? [];
        if (ins.length < 2 || !ins[0].is(ConstantNode)) return false;
        const vals = readTensorData(ins[0].as(ConstantNode));
        return vals !== undefined && vals.length > 0 && vals.every((v) => v === 0);
    }

    private isExpandNative(op: OperationNode.Class): boolean {
        if (this.options.targetProfile !== undefined) {
            return (
                isOpNativeForLoopLowering(this.options.targetProfile, op) ||
                isOpNativeForCanonicalization(this.options.targetProfile, op)
            );
        }
        return (
            this.options.nativeTensorOps?.has("Expand") === true ||
            this.options.nativePrimitives?.has("Expand") === true
        );
    }

    private hasPostLoopTarget(graph: OnnxGraph.Class): boolean {
        return graph
            .getOperationNodes()
            .toArray()
            .some((op) => {
                if (POST_LOOP_SCALAR_OPS.has(op.type)) {
                    const isNative =
                        this.options.targetProfile !== undefined
                            ? isOpNativeForCanonicalization(this.options.targetProfile, op)
                            : this.options.nativePrimitives?.has(op.type) === true;
                    if (isNative) return false;
                    return this.isFloatType(op.getInputs()?.[0]?.literalType);
                }
                if (POST_LOOP_TENSOR_OPS.has(op.type)) {
                    const isNative =
                        this.options.targetProfile !== undefined
                            ? isOpNativeForLoopLowering(this.options.targetProfile, op)
                            : this.options.nativeTensorOps?.has(op.type) === true;
                    if (isNative) return false;
                    return this.isFloatType(op.getInputs()?.[0]?.literalType) && this.isNon0DOp(op);
                }
                return (
                    op.type === "Expand" && !this.isZeroFillExpand(op) && !this.isExpandNative(op)
                );
            });
    }

    private needsSecondLoopPass(graph: OnnxGraph.Class): boolean {
        const registry = OpRegistry.getInstance();
        const opset = graph.getTargetOpset();
        return graph
            .getOperationNodes()
            .toArray()
            .some((op) => {
                if (op.type === "Loop" || op.type === "If" || op.type === "Scan") {
                    return false;
                }
                if (!this.isNon0DOp(op)) return false;
                if (op.type === "Pad") {
                    const isNative =
                        this.options.targetProfile !== undefined
                            ? isOpNativeForLoopLowering(this.options.targetProfile, op)
                            : this.options.nativeTensorOps?.has("Pad") === true;
                    return !isNative;
                }
                const cat = registry.get(op.type, opset)?.category;
                return (
                    cat === OpCategory.ElementWise &&
                    this.isFloatType(op.getInputs()?.[0]?.literalType)
                );
            });
    }

    /**
     * Replaces zero-fill `Expand(zeros, shape)` carry-buffer allocations with
     * native `ConstantOfShape` (+ optional `Cast` for non-float element types),
     * skipping `Expand` ops marked native by the active `TargetProfile`.
     */
    private lowerZeroFillExpands(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        let changed = false;

        const expandOps = graph
            .getOperationNodes()
            .toArray()
            .filter((op) => this.isZeroFillExpand(op) && !this.isExpandNative(op));
        if (expandOps.length === 0) return false;

        const scopePrefix = `post_loop_exp_${++nextPostLoopScopeId}`;
        const tb = new TrackedGraphBuilder(
            graph,
            `PostLoopExpands`,
            `Lower ${expandOps.length} zero-fill Expand ops to ConstantOfShape`,
            scopePrefix,
        );
        const deferredRemovals: (OperationNode.Class | ConcreteValueNode)[] = [];
        const sourceNodeIds: string[] = [];
        const sourceOpTypes: string[] = [];

        for (const op of expandOps) {
            const ins = op.getInputs()!;
            const outs = op.getOutputs();
            if (outs.length === 0) continue;

            const out = outs[0];
            const dt =
                (ins[0].literalType as DataType | undefined) ??
                (out.literalType as DataType | undefined) ??
                DataType.FLOAT;
            const outShape = toStaticShape(out.shape) as KnownShape;

            let rep: ConcreteValueNode = tb.createOp(
                "ConstantOfShape",
                [ins[1] as ConcreteValueNode],
                {},
                [{ type: DataType.FLOAT, shape: outShape }],
            )[0];
            if (dt !== DataType.FLOAT) {
                [rep] = tb.createOp("Cast", [rep], { to: dt }, [{ type: dt, shape: outShape }]);
            }
            tb.replaceAllUsesWith(out, rep, deferredRemovals);
            deferredRemovals.push(op);
            sourceNodeIds.push(op.id);
            sourceOpTypes.push(op.type);
            changed = true;
        }

        if (deferredRemovals.length > 0) {
            tb.removeNodes(deferredRemovals);
            historyManager.pushPatch(
                tb.commitPatch({
                    passName: this.name,
                    sourceNodeIds,
                    sourceOpTypes,
                }),
            );
        }

        return changed;
    }

    /**
     * Unrolls non-native 1D integer `ReduceProd` ops of statically known length `1..8`
     * (commonly emitted for dynamic carry-buffer size calculations like `ReduceProd([N, C, H, W])`)
     * into scalar `Gather(x, i)` + `Mul` chains.
     */
    private unrollSmallShapeReduceProds(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager,
    ): boolean {
        const candidates = graph
            .getOperationNodes()
            .toArray()
            .filter((op) => {
                if (op.type !== "ReduceProd") return false;
                const isNative =
                    this.options.targetProfile !== undefined
                        ? isOpNativeForLoopLowering(this.options.targetProfile, op)
                        : this.options.nativeTensorOps?.has("ReduceProd") === true;
                if (isNative) return false;

                const ins = op.getInputs() ?? [];
                if (ins.length < 1) return false;
                const x = ins[0];
                if (x.literalType !== DataType.INT64 && x.literalType !== DataType.INT32) {
                    return false;
                }
                const xShape = toStaticShape(x.shape);
                if (xShape.length !== 1 || xShape[0] < 1 || xShape[0] > 8) return false;

                // Ensure axes is absent or reduces axis 0 (the only axis of a 1D vector).
                if (ins.length >= 2) {
                    const axes = readConstIntegerVectorFromTensorNode(ins[1]);
                    if (
                        axes === undefined ||
                        axes.length !== 1 ||
                        (axes[0] !== 0 && axes[0] !== -1)
                    ) {
                        return false;
                    }
                } else {
                    const attrAxes = getIntsAttr(op, "axes", []);
                    if (
                        attrAxes.length > 0 &&
                        (attrAxes.length !== 1 || (attrAxes[0] !== 0 && attrAxes[0] !== -1))
                    ) {
                        return false;
                    }
                }
                return true;
            });

        if (candidates.length === 0) return false;

        const scopePrefix = `post_loop_rp_${++nextPostLoopScopeId}`;
        const tb = new TrackedGraphBuilder(
            graph,
            "PostLoopReduceProdUnroll",
            `Unroll ${candidates.length} small 1D integer ReduceProd ops`,
            scopePrefix,
        );
        const deferredRemovals: (OperationNode.Class | ConcreteValueNode)[] = [];
        const sourceNodeIds: string[] = [];
        const sourceOpTypes: string[] = [];
        let changed = false;

        for (const op of candidates) {
            const ins = op.getInputs()!;
            const outs = op.getOutputs();
            if (outs.length === 0) continue;

            const x = ins[0] as ConcreteValueNode;
            const out = outs[0];
            const dt = x.literalType as DataType;
            const len = toStaticShape(x.shape)[0];
            const keepdims = getIntAttr(op, "keepdims", 1) !== 0;

            let acc: ConcreteValueNode | undefined;
            for (let i = 0; i < len; i++) {
                const idxConst = tb.createConstant(`rp_idx_${op.id}_${i}`, scalarInt64(i));
                const [elem] = tb.createOp("Gather", [x, idxConst], { axis: 0 }, [
                    { type: dt, shape: [] },
                ]);
                if (acc === undefined) {
                    acc = elem;
                } else {
                    [acc] = tb.createOp("Mul", [acc, elem], {}, [{ type: dt, shape: [] }]);
                }
            }

            let rep = acc!;
            if (keepdims) {
                const ax0 = tb.createConstant(`rp_ax0_${op.id}`, int64Vec([0]));
                [rep] = tb.createOp("Unsqueeze", [rep, ax0], {}, [{ type: dt, shape: [1] }]);
            }

            tb.replaceAllUsesWith(out, rep, deferredRemovals);
            deferredRemovals.push(op);
            sourceNodeIds.push(op.id);
            sourceOpTypes.push(op.type);
            changed = true;
        }

        if (deferredRemovals.length > 0) {
            tb.removeNodes(deferredRemovals);
            historyManager.pushPatch(
                tb.commitPatch({
                    passName: this.name,
                    sourceNodeIds,
                    sourceOpTypes,
                }),
            );
        }

        return changed;
    }

    private lowerScalarIntDivModRecursive(
        graph: OnnxGraph.Class,
        historyManager: HistoryManager,
        depth: number,
    ): boolean {
        let changed = this.lowerScalarIntDivMod(graph, historyManager);
        if (depth < 8) {
            const meta = getSubgraphMeta(graph);
            if (meta.hasNestedRegions) {
                for (const op of [...meta.regionOps]) {
                    if (!graph.hasNode(op.id)) continue;
                    if (op.getMetadata("scalarIntDivModLoop") === true) continue;
                    for (const region of op.regions) {
                        propagateToRegion(graph, region);
                        inferShapes(region);
                        if (this.lowerScalarIntDivModRecursive(region, historyManager, depth + 1)) {
                            changed = true;
                            inferShapes(region);
                        }
                    }
                }
            }
        }
        return changed;
    }

    /**
     * Lowers non-native 0D scalar `INT64`/`INT32` `Div` and `Mod` ops (commonly emitted
     * by dynamic Conv/Pool output-shape math or PadLoop reflection indexing) into exact
     * native scalar binary long-division `Loop`s.
     */
    private lowerScalarIntDivMod(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        const candidates = graph
            .getOperationNodes()
            .toArray()
            .filter((op) => {
                if (op.type !== "Div" && op.type !== "Mod") return false;
                const isNative =
                    this.options.targetProfile !== undefined
                        ? isOpNativeForCanonicalization(this.options.targetProfile, op)
                        : this.options.nativePrimitives?.has(op.type) === true;
                if (isNative) return false;

                const ins = op.getInputs() ?? [];
                if (ins.length < 2) return false;
                const a = ins[0];
                const b = ins[1];
                const isIntA = a.literalType === DataType.INT64 || a.literalType === DataType.INT32;
                const isIntB = b.literalType === DataType.INT64 || b.literalType === DataType.INT32;
                if (!isIntA || !isIntB || a.literalType !== b.literalType) return false;

                return (
                    Array.isArray(a.shape) &&
                    a.shape.length === 0 &&
                    Array.isArray(b.shape) &&
                    b.shape.length === 0
                );
            });

        if (candidates.length === 0) return false;

        const scopeId = ++nextPostLoopScopeId;
        const tb = new TrackedGraphBuilder(
            graph,
            "PostLoopIntDivMod",
            `Lower ${candidates.length} scalar integer Div/Mod ops`,
            `post_loop_idiv_${scopeId}`,
        );
        const deferredRemovals: (OperationNode.Class | ConcreteValueNode)[] = [];
        const sourceNodeIds: string[] = [];
        const sourceOpTypes: string[] = [];
        let changed = false;

        for (const op of candidates) {
            const ins = op.getInputs()!;
            const outs = op.getOutputs();
            if (outs.length === 0) continue;

            const a = ins[0] as ConcreteValueNode;
            const b = ins[1] as ConcreteValueNode;
            const out = outs[0];
            const dt = a.literalType as DataType;
            const fmod = op.type === "Mod" ? getIntAttr(op, "fmod", 0) : 0;

            const rep = emitScalarIntDivMod(
                tb,
                a,
                b,
                op.type as "Div" | "Mod",
                fmod,
                dt,
                `idiv_${scopeId}_${op.id}`,
            );

            tb.replaceAllUsesWith(out, rep, deferredRemovals);
            deferredRemovals.push(op);
            sourceNodeIds.push(op.id);
            sourceOpTypes.push(op.type);
            changed = true;
        }

        if (deferredRemovals.length > 0) {
            tb.removeNodes(deferredRemovals);
            historyManager.pushPatch(
                tb.commitPatch({
                    passName: this.name,
                    sourceNodeIds,
                    sourceOpTypes,
                }),
            );
        }

        return changed;
    }
}
