import type OnnxGraph from "../../ir/OnnxGraph.js";
import OperationNode from "../../ir/OperationNode.js";
import {
    DataType,
    type ConcreteValueNode,
    type KnownShape,
    type ValueNode,
} from "../../ir/OnnxTypes.js";
import { IndexingMode } from "../../../DecompositionOptions.js";
import type { DiscoverableGraphPass } from "../GraphPass.js";
import type { GraphBuilder } from "../../ir/GraphBuilder.js";
import { TransformationOpportunity } from "../TransformationOpportunity.js";
import { isOpNativeForLoopLowering, type TargetProfile } from "../TargetProfile.js";
import { lookupScheduleMap, type ScheduleConfig } from "../schedule/Schedule.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    int64Vec,
    toStaticShape,
    topologicalSortOperationNodes,
    zeroTensor,
} from "../../utils/index.js";
import { buildForLoopRegion } from "./LoopBuilder.js";
import {
    buildAguPointer,
    buildLinearIndex,
    decodeMixedRadix,
    ensureInnerValueNode,
} from "./RecipeUtils.js";
import { getLoopSemanticMeta, setLoopSemanticMeta } from "./LoopSemanticMeta.js";

export interface MatrixTileLoweringOptions {
    /** Native matrix micro-kernel tile dimensions `[Tm, Tn, Tk]` (each positive integer). */
    readonly matrixTile: readonly [number, number, number];
    /** Addressing mode for tile AGU pointers (default: `IndexingMode.Pointer`). */
    readonly indexingMode?: IndexingMode;
    /** Optional target profile (skips `MatMul` ops marked native for loop lowering). */
    readonly targetProfile?: TargetProfile;
    /** Optional schedule configuration (respects `stopAt` and `recipeOverrides`). */
    readonly schedule?: ScheduleConfig;
}

function product(dims: readonly number[]): number {
    return dims.reduce((acc, d) => acc * d, 1);
}

function dimsEqual(a: readonly number[], b: readonly number[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

/**
 * Lowers static-shape `MatMul` operations (2D, 3D/4D batched, and `NHWC` 1×1 `Conv → MatMul`)
 * into blocked two-level tile loops:
 * - Outer parallel tile loop over `[B, ceil(M/Tm), ceil(N/Tn)]`
 * - Inner `k_tile` reduction loop over `ceil(K/Tk)` executing a native static
 *   `MatMul([Tm, Tk], [Tk, Tn]) + Add([Tm, Tn])` micro-kernel.
 *
 * Constant weight matrices pack cleanly into `[nTiles, kTiles, Tk, Tn]` tile order at
 * compile time via `ConstantFoldingPass`. Non-multiple dimensions are zero-padded and
 * sliced back to exact output shapes (100% valid executable ONNX).
 */
export class MatrixTileLoweringPass implements DiscoverableGraphPass {
    public readonly name = "MatrixTileLowering";
    private readonly tm: number;
    private readonly tn: number;
    private readonly tk: number;
    private readonly indexingMode: IndexingMode;
    private readonly targetProfile?: TargetProfile;
    private readonly schedule?: ScheduleConfig;

    constructor(options: MatrixTileLoweringOptions) {
        const [tm, tn, tk] = options.matrixTile;
        if (
            !Number.isInteger(tm) ||
            tm <= 0 ||
            !Number.isInteger(tn) ||
            tn <= 0 ||
            !Number.isInteger(tk) ||
            tk <= 0
        ) {
            throw new Error(
                `MatrixTileLoweringPass: matrixTile dimensions must be positive integers, got [${tm}, ${tn}, ${tk}]`,
            );
        }
        this.tm = tm;
        this.tn = tn;
        this.tk = tk;
        this.indexingMode = options.indexingMode ?? IndexingMode.Pointer;
        if (options.targetProfile !== undefined) {
            this.targetProfile = options.targetProfile;
        }
        if (options.schedule !== undefined) {
            this.schedule = options.schedule;
        }
    }

    private canTileOp(op: OperationNode.Class): boolean {
        if (op.type !== "MatMul") return false;
        if (op.getMetadata("tiledMatrixKernel") === true) return false;
        const stopPhase = lookupScheduleMap(this.schedule?.stopAt, op);
        if (stopPhase === "none" || stopPhase === "canonicalization") return false;
        const preferred = lookupScheduleMap(this.schedule?.recipeOverrides, op);
        if (preferred !== undefined && preferred !== "MatrixTileLowering") return false;
        if (
            preferred === undefined &&
            this.targetProfile !== undefined &&
            isOpNativeForLoopLowering(this.targetProfile, op)
        ) {
            return false;
        }
        const ins = op.getInputs();
        const outs = op.getOutputs();
        if (!ins || ins.length < 2 || outs.length !== 1) return false;

        const aDims = toStaticShape(ins[0].shape);
        const bDims = toStaticShape(ins[1].shape);
        const outDims = toStaticShape(outs[0].shape);
        if (
            aDims.length < 2 ||
            bDims.length < 2 ||
            aDims.includes(-1) ||
            bDims.includes(-1) ||
            outDims.includes(-1)
        ) {
            return false;
        }

        const M = aDims[aDims.length - 2];
        const K = aDims[aDims.length - 1];
        const Kb = bDims[bDims.length - 2];
        const N = bDims[bDims.length - 1];
        if (K !== Kb || M <= 0 || N <= 0 || K <= 0) return false;

        const aBatch = aDims.slice(0, -2);
        const bBatch = bDims.slice(0, -2);
        const aBatchTotal = product(aBatch);
        const bBatchTotal = product(bBatch);
        if (!dimsEqual(aBatch, bBatch) && bBatchTotal !== 1) return false;
        if (aBatchTotal === 1 && M === this.tm && N === this.tn && K === this.tk) {
            return false;
        }
        return true;
    }

    /** Discovers all eligible static `MatMul` tiling opportunities without mutating `graph`. */
    public findOpportunities(graph: OnnxGraph.Class): TransformationOpportunity[] {
        const opportunities: TransformationOpportunity[] = [];
        for (const op of topologicalSortOperationNodes(graph)) {
            if (!graph.hasNode(op.id) || !this.canTileOp(op)) continue;
            opportunities.push(
                new TransformationOpportunity(
                    "MatrixTileLowering",
                    op.id,
                    `Lower MatMul '${op.id}' to [${this.tm}x${this.tn}x${this.tk}] blocked tile Loops`,
                    (builder) => {
                        this.tryLowerMatMul(graph, op, undefined, builder);
                    },
                    {
                        passName: this.name,
                        sourceNodeIds: [op.id],
                        sourceOpTypes: [op.type],
                        scopeTag: `mtile_${op.id}`,
                        targetGraph: graph,
                    },
                ),
            );
        }
        return opportunities;
    }

    public run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        let changed = false;
        const topoOps = topologicalSortOperationNodes(graph);

        for (const op of topoOps) {
            if (!graph.hasNode(op.id) || op.type !== "MatMul") continue;
            if (op.getMetadata("tiledMatrixKernel") === true) continue;
            const stopPhase = lookupScheduleMap(this.schedule?.stopAt, op);
            if (stopPhase === "none" || stopPhase === "canonicalization") continue;
            const preferred = lookupScheduleMap(this.schedule?.recipeOverrides, op);
            if (preferred !== undefined && preferred !== "MatrixTileLowering") continue;
            if (
                preferred === undefined &&
                this.targetProfile !== undefined &&
                isOpNativeForLoopLowering(this.targetProfile, op)
            ) {
                continue;
            }
            if (this.tryLowerMatMul(graph, op, historyManager)) {
                changed = true;
            }
        }

        return changed;
    }

    private tryLowerMatMul(
        graph: OnnxGraph.Class,
        op: OperationNode.Class,
        historyManager?: HistoryManager,
        externalBuilder?: GraphBuilder,
    ): boolean {
        const ins = op.getInputs();
        const outs = op.getOutputs();
        if (!ins || ins.length < 2 || outs.length !== 1) return false;

        const aDims = toStaticShape(ins[0].shape);
        const bDims = toStaticShape(ins[1].shape);
        const outDims = toStaticShape(outs[0].shape);
        if (
            aDims.length < 2 ||
            bDims.length < 2 ||
            aDims.includes(-1) ||
            bDims.includes(-1) ||
            outDims.includes(-1)
        ) {
            return false;
        }

        const M = aDims[aDims.length - 2];
        const K = aDims[aDims.length - 1];
        const Kb = bDims[bDims.length - 2];
        const N = bDims[bDims.length - 1];
        if (K !== Kb || M <= 0 || N <= 0 || K <= 0) return false;

        const aBatch = aDims.slice(0, -2);
        const bBatch = bDims.slice(0, -2);
        const aBatchTotal = product(aBatch);
        const bBatchTotal = product(bBatch);

        // Support equal batch dims or broadcast-B weight matrices (bBatchTotal === 1)
        const sameBatch = dimsEqual(aBatch, bBatch);
        const broadcastB = bBatchTotal === 1;
        if (!sameBatch && !broadcastB) return false;

        const BTotal = aBatchTotal;
        const Tm = this.tm;
        const Tn = this.tn;
        const Tk = this.tk;

        // Already an exact single native tile micro-kernel
        if (BTotal === 1 && M === Tm && N === Tn && K === Tk) {
            op.setMetadata("tiledMatrixKernel", true);
            return false;
        }

        const outNode = outs[0];
        const dtype = (ins[0].literalType as DataType | undefined) ?? DataType.FLOAT;
        const mTiles = Math.ceil(M / Tm);
        const nTiles = Math.ceil(N / Tn);
        const kTiles = Math.ceil(K / Tk);
        const Mpad = mTiles * Tm;
        const Npad = nTiles * Tn;
        const Kpad = kTiles * Tk;
        const mPad = Mpad - M;
        const nPad = Npad - N;
        const kPad = Kpad - K;

        const tb: GraphBuilder =
            externalBuilder ??
            new TrackedGraphBuilder(
                graph,
                `MatrixTile_${op.id}`,
                `Lower MatMul '${op.id}' to [${Tm}x${Tn}x${Tk}] blocked tile Loops`,
                `mtile_${op.id}`,
            );

        // 1. Pack A -> [BTotal * mTiles * kTiles, Tm, Tk]
        let a3d = tb.createOp(
            "Reshape",
            [ins[0] as ConcreteValueNode, tb.createConstant(`a3d_sh`, int64Vec([BTotal, M, K]))],
            {},
            [{ type: dtype, shape: [BTotal, M, K] }],
        )[0];
        if (mPad > 0 || kPad > 0) {
            const padsA = tb.createConstant(`a_pads`, int64Vec([0, 0, 0, 0, mPad, kPad]));
            [a3d] = tb.createOp("Pad", [a3d, padsA], { mode: "constant" }, [
                { type: dtype, shape: [BTotal, Mpad, Kpad] },
            ]);
        }
        const [a5d] = tb.createOp(
            "Reshape",
            [a3d, tb.createConstant(`a5d_sh`, int64Vec([BTotal, mTiles, Tm, kTiles, Tk]))],
            {},
            [{ type: dtype, shape: [BTotal, mTiles, Tm, kTiles, Tk] }],
        );
        const [a5dT] = tb.createOp("Transpose", [a5d], { perm: [0, 1, 3, 2, 4] }, [
            { type: dtype, shape: [BTotal, mTiles, kTiles, Tm, Tk] },
        ]);
        const [aTiles] = tb.createOp(
            "Reshape",
            [a5dT, tb.createConstant(`at_sh`, int64Vec([BTotal * mTiles * kTiles, Tm, Tk]))],
            {},
            [{ type: dtype, shape: [BTotal * mTiles * kTiles, Tm, Tk] }],
        );

        // 2. Pack B -> [bBatchTotal * nTiles * kTiles, Tk, Tn]
        const effBBatch = sameBatch ? BTotal : 1;
        let b3d = tb.createOp(
            "Reshape",
            [ins[1] as ConcreteValueNode, tb.createConstant(`b3d_sh`, int64Vec([effBBatch, K, N]))],
            {},
            [{ type: dtype, shape: [effBBatch, K, N] }],
        )[0];
        if (kPad > 0 || nPad > 0) {
            const padsB = tb.createConstant(`b_pads`, int64Vec([0, 0, 0, 0, kPad, nPad]));
            [b3d] = tb.createOp("Pad", [b3d, padsB], { mode: "constant" }, [
                { type: dtype, shape: [effBBatch, Kpad, Npad] },
            ]);
        }
        const [b5d] = tb.createOp(
            "Reshape",
            [b3d, tb.createConstant(`b5d_sh`, int64Vec([effBBatch, kTiles, Tk, nTiles, Tn]))],
            {},
            [{ type: dtype, shape: [effBBatch, kTiles, Tk, nTiles, Tn] }],
        );
        const [b5dT] = tb.createOp("Transpose", [b5d], { perm: [0, 3, 1, 2, 4] }, [
            { type: dtype, shape: [effBBatch, nTiles, kTiles, Tk, Tn] },
        ]);
        const [bTiles] = tb.createOp(
            "Reshape",
            [b5dT, tb.createConstant(`bt_sh`, int64Vec([effBBatch * nTiles * kTiles, Tk, Tn]))],
            {},
            [{ type: dtype, shape: [effBBatch * nTiles * kTiles, Tk, Tn] }],
        );

        // 3. Outer Parallel Tile Loop over [BTotal, mTiles, nTiles]
        const outerTrips = BTotal * mTiles * nTiles;
        const outerLoop = buildForLoopRegion(
            tb,
            outerTrips,
            dtype,
            [1],
            `MTileOuter_${op.id}`,
            `mto_${op.id}`,
            this.indexingMode,
            false,
        );
        const ob = outerLoop.innerBuilder;
        outerLoop.loopCtx.setIterationAxes?.([
            { name: "batch", extent: BTotal, kind: "parallel" },
            { name: "m_tile", extent: mTiles, kind: "parallel" },
            { name: "n_tile", extent: nTiles, kind: "parallel" },
        ]);

        const outerDims = [BTotal, mTiles, nTiles];
        const aBaseStrides = [mTiles * kTiles, kTiles, 0];
        const bBaseStrides = [effBBatch === 1 ? 0 : nTiles * kTiles, 0, kTiles];
        const outerValMap = new Map<string, ValueNode>();

        let aBase: ConcreteValueNode;
        let bBase: ConcreteValueNode;
        if (this.indexingMode === IndexingMode.Pointer) {
            aBase = buildAguPointer(
                ob,
                outerLoop.loopCtx,
                outerValMap,
                outerDims,
                aBaseStrides,
                `ab_${op.id}`,
                0,
                undefined,
                aTiles.id,
            );
            bBase = buildAguPointer(
                ob,
                outerLoop.loopCtx,
                outerValMap,
                outerDims,
                bBaseStrides,
                `bb_${op.id}`,
                0,
                undefined,
                bTiles.id,
            );
        } else {
            const coords = decodeMixedRadix(ob, outerLoop.trip, outerDims, `ode_${op.id}`);
            aBase = buildLinearIndex(ob, coords, aBaseStrides, `ablin_${op.id}`);
            bBase = buildLinearIndex(ob, coords, bBaseStrides, `bblin_${op.id}`);
        }

        const obATiles = ensureInnerValueNode(ob, aTiles);
        const obBTiles = ensureInnerValueNode(ob, bTiles);

        // 4. Inner Reduction Loop over kTiles executing native MatMul([Tm,Tk], [Tk,Tn]) + Add([Tm,Tn])
        const kLoop = buildForLoopRegion(
            ob,
            kTiles,
            dtype,
            [1],
            `MTileK_${op.id}`,
            `mtk_${op.id}`,
            this.indexingMode,
            false,
        );
        const kb = kLoop.innerBuilder;
        kLoop.loopCtx.setIterationAxes?.([{ name: "k_tile", extent: kTiles, kind: "reduction" }]);

        const tileShapeConst = ob.createConstant(`acc_tsh_${op.id}`, int64Vec([Tm, Tn]));
        const cosAttrs = dtype === DataType.FLOAT ? {} : { value: zeroTensor(dtype, [1]) };
        const [accInit] = ob.createOp("ConstantOfShape", [tileShapeConst], cosAttrs, [
            { type: dtype, shape: [Tm, Tn] },
        ]);
        const accIn = kLoop.loopCtx.addCarry(`tile_acc_${op.id}`, accInit, dtype, [Tm, Tn], {
            role: "output_accumulator",
            reductionKind: "add",
        });

        const kbATiles = ensureInnerValueNode(kb, obATiles);
        const kbBTiles = ensureInnerValueNode(kb, obBTiles);
        const kValMap = new Map<string, ValueNode>();

        let aTileIdx: ConcreteValueNode;
        let bTileIdx: ConcreteValueNode;
        if (this.indexingMode === IndexingMode.Pointer) {
            aTileIdx = buildAguPointer(
                kb,
                kLoop.loopCtx,
                kValMap,
                [kTiles],
                [1],
                `ak_${op.id}`,
                aBase,
                undefined,
                aTiles.id,
            );
            bTileIdx = buildAguPointer(
                kb,
                kLoop.loopCtx,
                kValMap,
                [kTiles],
                [1],
                `bk_${op.id}`,
                bBase,
                undefined,
                bTiles.id,
            );
        } else {
            const kbABase = ensureInnerValueNode(kb, aBase) as ConcreteValueNode;
            const kbBBase = ensureInnerValueNode(kb, bBase) as ConcreteValueNode;
            [aTileIdx] = kb.createOp("Add", [kbABase, kLoop.trip], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            [bTileIdx] = kb.createOp("Add", [kbBBase, kLoop.trip], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
        }

        const [aTile] = kb.createOp("Gather", [kbATiles, aTileIdx], { axis: 0 }, [
            { type: dtype, shape: [Tm, Tk] },
        ]);
        const [bTile] = kb.createOp("Gather", [kbBTiles, bTileIdx], { axis: 0 }, [
            { type: dtype, shape: [Tk, Tn] },
        ]);
        const [prodTile] = kb.createOp("MatMul", [aTile, bTile], {}, [
            { type: dtype, shape: [Tm, Tn] },
        ]);
        const prodOp = prodTile.incomers.sources.filterIs(OperationNode).first();
        if (prodOp) {
            prodOp.setMetadata("tiledMatrixKernel", true);
        }
        const [accNext] = kb.createOp("Add", [accIn, prodTile], {}, [
            { type: dtype, shape: [Tm, Tn] },
        ]);
        kLoop.loopCtx.setNextState(accIn, accNext);

        const kLoopOp = kLoop.finalize([]);
        kLoopOp.setMetadata("tiledMatrixLoop", true);
        kLoopOp.setMetadata("scalarizedLoop", true);
        kLoopOp.setMetadata("sourceOps", [op.id]);
        kLoopOp.setMetadata("sourceOpTypes", [op.type]);
        const kMeta = getLoopSemanticMeta(kLoopOp);
        if (kMeta !== undefined) {
            setLoopSemanticMeta(kLoopOp, {
                ...kMeta,
                granularity: "tile",
                tileSize: Tk,
                sourceOps: [op.id],
                sourceOpTypes: [op.type],
            });
        }

        const cTileOut = kLoop.loopOutputs[0];
        const outerLoopOp = outerLoop.finalize(
            [],
            [{ tag: "c_tile", node: cTileOut, elemTy: dtype, shape: [Tm, Tn] }],
        );
        outerLoopOp.setMetadata("tiledMatrixLoop", true);
        outerLoopOp.setMetadata("scalarizedLoop", true);
        outerLoopOp.setMetadata("sourceOps", [op.id]);
        outerLoopOp.setMetadata("sourceOpTypes", [op.type]);
        const oMeta = getLoopSemanticMeta(outerLoopOp);
        if (oMeta !== undefined) {
            setLoopSemanticMeta(outerLoopOp, {
                ...oMeta,
                granularity: "tile",
                tileSize: Tm,
                sourceOps: [op.id],
                sourceOpTypes: [op.type],
            });
        }

        // 5. Unpack [BTotal * mTiles * nTiles, Tm, Tn] -> [BTotal, Mpad, Npad] -> Slice -> outDims
        const stackedTiles = outerLoop.loopOutputs[outerLoop.loopOutputs.length - 1];
        const [c5d] = tb.createOp(
            "Reshape",
            [stackedTiles, tb.createConstant(`c5d_sh`, int64Vec([BTotal, mTiles, nTiles, Tm, Tn]))],
            {},
            [{ type: dtype, shape: [BTotal, mTiles, nTiles, Tm, Tn] }],
        );
        const [c5dT] = tb.createOp("Transpose", [c5d], { perm: [0, 1, 3, 2, 4] }, [
            { type: dtype, shape: [BTotal, mTiles, Tm, nTiles, Tn] },
        ]);
        let c3d = tb.createOp(
            "Reshape",
            [c5dT, tb.createConstant(`c3d_sh`, int64Vec([BTotal, Mpad, Npad]))],
            {},
            [{ type: dtype, shape: [BTotal, Mpad, Npad] }],
        )[0];

        if (mPad > 0 || nPad > 0) {
            [c3d] = tb.createOp(
                "Slice",
                [
                    c3d,
                    tb.createConstant(`cs_s`, int64Vec([0, 0])),
                    tb.createConstant(`cs_e`, int64Vec([M, N])),
                    tb.createConstant(`cs_a`, int64Vec([1, 2])),
                ],
                {},
                [{ type: dtype, shape: [BTotal, M, N] }],
            );
        }

        const [finalOut] = tb.createOp(
            "Reshape",
            [c3d, tb.createConstant(`cout_sh`, int64Vec(outDims))],
            {},
            [{ type: dtype, shape: outDims as KnownShape }],
        );

        const toRemove: (OperationNode.Class | ValueNode)[] = [op];
        tb.replaceAllUsesWith(outNode, finalOut, toRemove as ConcreteValueNode[]);
        tb.removeNodes(toRemove as (OperationNode.Class | ConcreteValueNode)[]);

        if (
            externalBuilder === undefined &&
            historyManager !== undefined &&
            tb instanceof TrackedGraphBuilder
        ) {
            historyManager.pushPatch(
                tb.commitPatch({
                    passName: this.name,
                    sourceNodeIds: [op.id],
                    sourceOpTypes: [op.type],
                }),
            );
        }

        return true;
    }
}
