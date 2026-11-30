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
    type TargetProfile,
} from "../TargetProfile.js";
import { readTensorData, toStaticShape } from "../../utils/index.js";
import { getSubgraphMeta } from "../../ir/GraphBuilder.js";
import inferShapes, { propagateToRegion } from "../../schema/InferShapes.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import { CanonicalizationPass } from "../canonicalization/CanonicalizationPass.js";
import { InferShapesPass } from "../InferShapesPass.js";
import { LoopLoweringPass } from "./LoopLoweringPass.js";
import type { ScheduleConfig } from "../schedule/Schedule.js";

const POST_LOOP_SCALAR_OPS = new Set(["Div", "Reciprocal", "Sqrt", "Log", "Ceil"]);
const POST_LOOP_TENSOR_OPS = new Set(["Mul", "Add", "Sub", "Pad"]);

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
                    if (op.getMetadata("scalarizedLoop") === true) continue;
                    for (const region of op.regions) {
                        propagateToRegion(graph, region);
                        inferShapes(region);
                        if (this.runRecursive(region, historyManager, depth + 1)) {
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
                return op.type === "Expand" && !this.isZeroFillExpand(op);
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
                if (op.type === "Pad") return true;
                const cat = registry.get(op.type, opset)?.category;
                return (
                    cat === OpCategory.ElementWise &&
                    this.isFloatType(op.getInputs()?.[0]?.literalType)
                );
            });
    }

    /**
     * Replaces zero-fill `Expand(zeros, shape)` carry-buffer allocations with
     * native `ConstantOfShape` (+ optional `Cast` for non-float element types).
     */
    private lowerZeroFillExpands(graph: OnnxGraph.Class, historyManager: HistoryManager): boolean {
        let changed = false;

        const expandOps = graph
            .getOperationNodes()
            .toArray()
            .filter((op) => this.isZeroFillExpand(op));
        if (expandOps.length === 0) return false;

        const tb = new TrackedGraphBuilder(
            graph,
            `PostLoopExpands`,
            `Lower ${expandOps.length} zero-fill Expand ops to ConstantOfShape`,
            "post_loop",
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
}
