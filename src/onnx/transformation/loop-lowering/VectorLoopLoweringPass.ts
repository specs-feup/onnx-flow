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
import { IndexingMode } from "../../../DecompositionOptions.js";
import { isOpNativeForLoopLowering, type TargetProfile } from "../TargetProfile.js";
import type { DiscoverableGraphPass } from "../GraphPass.js";
import type { GraphBuilder } from "../../ir/GraphBuilder.js";
import { TransformationOpportunity } from "../TransformationOpportunity.js";
import { TrackedGraphBuilder } from "../tracking/TrackedGraphBuilder.js";
import type { HistoryManager } from "../tracking/HistoryManager.js";
import {
    int64Vec,
    makeTensorProto,
    scalarInt64,
    toStaticShape,
    topologicalSortOperationNodes,
} from "../../utils/index.js";
import { buildForLoopRegion } from "./LoopBuilder.js";
import { ensureInnerValueNode, getOrCreateIterationSpaceCounters } from "./RecipeUtils.js";
import { getLoopSemanticMeta, setLoopSemanticMeta } from "./LoopSemanticMeta.js";
import { collectCapturedIds } from "../optimization/OptimizationUtils.js";

export interface VectorLoopLoweringOptions {
    /** SIMD / vector lane width `V` (must be an integer `> 1`). */
    readonly vectorWidth: number;
    /** Whether to fuse single-consumer chains of elementwise ops into one `[V]` loop (default: `true`). */
    readonly fuse?: boolean;
    /** Addressing mode for trailing-broadcast counters (default: `IndexingMode.Pointer`). */
    readonly indexingMode?: IndexingMode;
    /** Optional target profile (skips ops marked native tensor ops). */
    readonly targetProfile?: TargetProfile;
}

type InputKind =
    | { readonly kind: "full" }
    | { readonly kind: "scalar" }
    | { readonly kind: "trailing"; readonly trailingLen: number };

const NON_ZERO_TAIL_PAD_OPS = new Set(["Div", "Reciprocal", "Log", "Pow"]);

function dimsEqual(a: readonly number[], b: readonly number[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
}

function product(dims: readonly number[]): number {
    return dims.reduce((acc, d) => acc * d, 1);
}

/**
 * Lowers eligible static-shape elementwise operations (and single-consumer chains)
 * into explicit ONNX `Loop`s whose body operates directly on fixed-width 1D `[V]`
 * vector chunks (`granularity: "vector"`), with exact tail padding/slicing when
 * `totalElems % V !== 0` and native ONNX scan-output stacking.
 */
export class VectorLoopLoweringPass implements DiscoverableGraphPass {
    public readonly name = "VectorLoopLowering";
    private readonly vectorWidth: number;
    private readonly fuse: boolean;
    private readonly indexingMode: IndexingMode;
    private readonly targetProfile?: TargetProfile;

    constructor(options: VectorLoopLoweringOptions) {
        if (!Number.isInteger(options.vectorWidth) || options.vectorWidth <= 1) {
            throw new Error(
                `VectorLoopLoweringPass: vectorWidth must be an integer > 1, got ${options.vectorWidth}`,
            );
        }
        this.vectorWidth = options.vectorWidth;
        this.fuse = options.fuse ?? true;
        this.indexingMode = options.indexingMode ?? IndexingMode.Pointer;
        if (options.targetProfile !== undefined) {
            this.targetProfile = options.targetProfile;
        }
    }

    private discoverClusters(graph: OnnxGraph.Class): {
        readonly clusterOps: OperationNode.Class[];
        readonly outDims: number[];
        readonly totalElems: number;
    }[] {
        const registry = OpRegistry.getInstance();
        const opset = graph.getTargetOpset();

        const topoOps = topologicalSortOperationNodes(graph);
        const topoRank = new Map<string, number>();
        topoOps.forEach((op, idx) => topoRank.set(op.id, idx));
        const capturedIds = collectCapturedIds(graph);
        const consumed = new Set<string>();
        const clusters: {
            readonly clusterOps: OperationNode.Class[];
            readonly outDims: number[];
            readonly totalElems: number;
        }[] = [];

        // Walk in reverse topological order so each unconsumed eligible sink grows a
        // maximal single-output convex elementwise DAG (supporting diamonds like Relu
        // = Where(Greater(x, 0), x, 0) and Swish = Mul(x, Sigmoid(x))) without cycles.
        for (let idx = topoOps.length - 1; idx >= 0; idx--) {
            const sinkOp = topoOps[idx];
            if (!graph.hasNode(sinkOp.id) || consumed.has(sinkOp.id)) continue;
            if (!this.isEligibleOp(sinkOp, registry, opset)) continue;

            const outNode = sinkOp.getOutputs()[0];
            const outDims = toStaticShape(outNode.shape);
            const totalElems = product(outDims);

            const clusterSet = new Set<string>([sinkOp.id]);
            const clusterOps: OperationNode.Class[] = [sinkOp];

            if (this.fuse) {
                let expanded = true;
                while (expanded) {
                    expanded = false;
                    for (const member of [...clusterOps]) {
                        for (const inp of member.getInputs() ?? []) {
                            if (!inp.is(TensorNode)) continue;
                            const inpT = inp.as(TensorNode);
                            if (inpT.type !== "intermediate" || capturedIds.has(inpT.id)) continue;

                            const prod = inpT.incomers.sources.filterIs(OperationNode).first();
                            if (prod === undefined) continue;
                            if (
                                clusterSet.has(prod.id) ||
                                consumed.has(prod.id) ||
                                !graph.hasNode(prod.id)
                            ) {
                                continue;
                            }
                            if (!this.isEligibleOp(prod, registry, opset)) continue;

                            const prodOut = prod.getOutputs()[0];
                            if (!dimsEqual(toStaticShape(prodOut.shape), outDims)) continue;

                            // Convexity invariant: every consumer of prod's output must already be in clusterSet
                            const consumers = inpT.outgoers.targets
                                .filterIs(OperationNode)
                                .toArray();
                            if (
                                consumers.length === 0 ||
                                !consumers.every((c) => clusterSet.has(c.id))
                            ) {
                                continue;
                            }

                            clusterSet.add(prod.id);
                            clusterOps.push(prod);
                            expanded = true;
                        }
                    }
                }
            }

            // Order cluster in topological order so producers precede consumers and sinkOp is last
            clusterOps.sort((a, b) => (topoRank.get(a.id) ?? 0) - (topoRank.get(b.id) ?? 0));
            for (const op of clusterOps) {
                consumed.add(op.id);
            }

            clusters.push({ clusterOps, outDims, totalElems });
        }

        return clusters;
    }

    /** Discovers all eligible `[V]` vector-loop lowering opportunities without mutating `graph`. */
    public findOpportunities(graph: OnnxGraph.Class): TransformationOpportunity[] {
        const V = this.vectorWidth;
        return this.discoverClusters(graph).map(({ clusterOps, outDims, totalElems }) => {
            const ids = clusterOps.map((o) => o.id);
            const types = clusterOps.map((o) => o.type);
            return new TransformationOpportunity(
                "VectorLoopLowering",
                ids.join(","),
                `Lower ${types.join("->")} into [V=${V}] vector Loop`,
                (builder) => {
                    this.lowerChain(graph, clusterOps, outDims, totalElems, V, undefined, builder);
                },
                {
                    passName: this.name,
                    sourceNodeIds: ids,
                    sourceOpTypes: types,
                    scopeTag: `vec_${clusterOps[0].id}`,
                    targetGraph: graph,
                },
            );
        });
    }

    public run(graph: OnnxGraph.Class, historyManager?: HistoryManager): boolean {
        const V = this.vectorWidth;
        let changed = false;

        for (const { clusterOps, outDims, totalElems } of this.discoverClusters(graph)) {
            if (this.lowerChain(graph, clusterOps, outDims, totalElems, V, historyManager)) {
                changed = true;
            }
        }

        return changed;
    }

    private isEligibleOp(op: OperationNode.Class, registry: OpRegistry, opset: number): boolean {
        if (op.regions.length > 0) return false;
        if (
            op.getMetadata("vectorizedLoop") === true ||
            op.getMetadata("tiledMatrixLoop") === true
        ) {
            return false;
        }
        const schema = registry.get(op.type, opset);
        if (schema?.category !== OpCategory.ElementWise) return false;

        if (this.targetProfile !== undefined) {
            if (isOpNativeForLoopLowering(this.targetProfile, op)) return false;
        }

        const outs = op.getOutputs();
        if (outs.length !== 1) return false;
        const outDims = toStaticShape(outs[0].shape);
        if (outDims.length === 0 || outDims.includes(-1)) return false;
        const totalElems = product(outDims);
        if (totalElems < 2) return false;

        const ins = op.getInputs() ?? [];
        if (ins.length === 0) return false;
        for (const inp of ins) {
            if (this.classifyInput(inp, outDims, totalElems) === undefined) {
                return false;
            }
        }
        return true;
    }

    private classifyInput(
        inp: ValueNode,
        outDims: readonly number[],
        totalElems: number,
    ): InputKind | undefined {
        const inDims = toStaticShape(inp.shape);
        if (inDims.includes(-1)) return undefined;
        if (inDims.length === 0) return { kind: "scalar" };
        const inTotal = product(inDims);
        if (inTotal === 1) return { kind: "scalar" };
        if (dimsEqual(inDims, outDims)) return { kind: "full" };

        // Trailing contiguous broadcast (e.g., [C] or [1, 1, 1, C] into NHWC [N, H, W, C])
        const lastOut = outDims[outDims.length - 1];
        if (
            inTotal === lastOut &&
            inDims[inDims.length - 1] === lastOut &&
            lastOut % this.vectorWidth === 0 &&
            totalElems % this.vectorWidth === 0
        ) {
            return { kind: "trailing", trailingLen: lastOut };
        }
        return undefined;
    }

    private lowerChain(
        graph: OnnxGraph.Class,
        chain: OperationNode.Class[],
        outDims: number[],
        totalElems: number,
        V: number,
        historyManager?: HistoryManager,
        externalBuilder?: GraphBuilder,
    ): boolean {
        const rootOp = chain[0];
        const finalOp = chain[chain.length - 1];
        const finalOut = finalOp.getOutputs()[0];
        const outDtype = (finalOut.literalType as DataType | undefined) ?? DataType.FLOAT;

        const padTail = (V - (totalElems % V)) % V;
        const paddedTotal = totalElems + padTail;
        const numVecs = paddedTotal / V;

        const chainIds = new Set(chain.map((o) => o.id));
        const chainOutIds = new Set<string>();
        for (const o of chain) {
            for (const t of o.getOutputs()) chainOutIds.add(t.id);
        }

        const needsOnePad = chain.some((o) => NON_ZERO_TAIL_PAD_OPS.has(o.type));
        const tb: GraphBuilder =
            externalBuilder ??
            new TrackedGraphBuilder(
                graph,
                `VectorLoop_${rootOp.id}`,
                `Lower ${chain.map((o) => o.type).join("->")} into [V=${V}] vector Loop`,
                `vec_${rootOp.id}`,
            );

        // Prepare external inputs outside the loop
        const preparedExternal = new Map<
            string,
            { readonly kind: InputKind; readonly node: ConcreteValueNode; readonly origId: string }
        >();

        for (const op of chain) {
            for (const inp of op.getInputs() ?? []) {
                if (chainOutIds.has(inp.id) || preparedExternal.has(inp.id)) continue;
                const kind = this.classifyInput(inp, outDims, totalElems)!;
                const concrete = inp as ConcreteValueNode;
                const inDt = (concrete.literalType as DataType | undefined) ?? outDtype;

                if (kind.kind === "scalar") {
                    preparedExternal.set(inp.id, { kind, node: concrete, origId: inp.id });
                } else if (kind.kind === "full") {
                    let flatNode = tb.createOp(
                        "Reshape",
                        [concrete, tb.createConstant(`vf_sh_${inp.id}`, int64Vec([totalElems]))],
                        {},
                        [{ type: inDt, shape: [totalElems] }],
                    )[0];
                    if (padTail > 0) {
                        const padsConst = tb.createConstant(
                            `vpads_${inp.id}`,
                            int64Vec([0, padTail]),
                        );
                        const padVal =
                            needsOnePad && (inDt === DataType.FLOAT || inDt === DataType.DOUBLE)
                                ? 1
                                : 0;
                        const padValConst = tb.createConstant(
                            `vpadv_${inp.id}`,
                            makeTensorProto(inDt, [], [padVal]),
                        );
                        [flatNode] = tb.createOp(
                            "Pad",
                            [flatNode, padsConst, padValConst],
                            { mode: "constant" },
                            [{ type: inDt, shape: [paddedTotal] }],
                        );
                    }
                    const [blocked] = tb.createOp(
                        "Reshape",
                        [flatNode, tb.createConstant(`vb_sh_${inp.id}`, int64Vec([numVecs, V]))],
                        {},
                        [{ type: inDt, shape: [numVecs, V] }],
                    );
                    preparedExternal.set(inp.id, { kind, node: blocked, origId: inp.id });
                } else {
                    const cVecs = kind.trailingLen / V;
                    const [blocked] = tb.createOp(
                        "Reshape",
                        [concrete, tb.createConstant(`vt_sh_${inp.id}`, int64Vec([cVecs, V]))],
                        {},
                        [{ type: inDt, shape: [cVecs, V] }],
                    );
                    preparedExternal.set(inp.id, { kind, node: blocked, origId: inp.id });
                }
            }
        }

        // Build [V] vector Loop with scan_outputs (no ScatterElements)
        const loopRegion = buildForLoopRegion(
            tb,
            numVecs,
            outDtype,
            [1],
            `VecLoop_${rootOp.id}`,
            `vec_${rootOp.id}`,
            this.indexingMode,
            false,
        );
        const { innerBuilder, trip, loopCtx, finalize, loopOutputs } = loopRegion;
        loopCtx.setIterationAxes?.([{ name: "vec_tile", extent: numVecs, kind: "parallel" }]);

        const innerValMap = new Map<string, ConcreteValueNode>();
        const aguCache = new Map<string, ValueNode>();

        // Load external inputs inside the vector loop body
        for (const [origId, prep] of preparedExternal.entries()) {
            const inDt = (prep.node.literalType as DataType | undefined) ?? outDtype;
            const cap = ensureInnerValueNode(innerBuilder, prep.node);
            if (prep.kind.kind === "scalar") {
                innerValMap.set(origId, cap as ConcreteValueNode);
            } else if (prep.kind.kind === "full") {
                const [vecChunk] = innerBuilder.createOp("Gather", [cap, trip], { axis: 0 }, [
                    { type: inDt, shape: [V] },
                ]);
                innerValMap.set(origId, vecChunk);
            } else {
                const cVecs = prep.kind.trailingLen / V;
                let colIdx: ConcreteValueNode;
                if (this.indexingMode === IndexingMode.Pointer) {
                    const outerTiles = Math.max(1, Math.floor(numVecs / cVecs));
                    const { counters } = getOrCreateIterationSpaceCounters(
                        innerBuilder,
                        loopCtx,
                        aguCache,
                        [outerTiles, cVecs],
                        `vtrail_${origId}`,
                    );
                    colIdx = counters[1];
                } else {
                    const cVecsConst = innerBuilder.createConstant(
                        `vcvecs_${origId}`,
                        scalarInt64(cVecs),
                    );
                    [colIdx] = innerBuilder.createOp("Mod", [trip, cVecsConst], {}, [
                        { type: DataType.INT64, shape: [] },
                    ]);
                }
                const [vecChunk] = innerBuilder.createOp("Gather", [cap, colIdx], { axis: 0 }, [
                    { type: inDt, shape: [V] },
                ]);
                innerValMap.set(origId, vecChunk);
            }
        }

        // Emit fused chain ops directly on [V] vector tensors
        for (const op of chain) {
            const mappedIns = (op.getInputs() ?? []).map((inp) => innerValMap.get(inp.id)!);
            const origOut = op.getOutputs()[0];
            const opOutDt = (origOut.literalType as DataType | undefined) ?? outDtype;
            const [vecRes] = innerBuilder.createOp(op.type, mappedIns, { ...op.attributes }, [
                { type: opOutDt, shape: [V] },
            ]);
            innerValMap.set(origOut.id, vecRes);
        }

        const finalVecNode = innerValMap.get(finalOut.id)!;
        const loopOp = finalize(
            [],
            [{ tag: "vec_out", node: finalVecNode, elemTy: outDtype, shape: [V] }],
        );

        // Stamp rich vector LoopSemanticMeta & protect from scalar re-lowering
        const srcOps = chain.map((o) => o.id);
        const srcTypes = Array.from(new Set(chain.map((o) => o.type)));
        loopOp.setMetadata("sourceOps", srcOps);
        loopOp.setMetadata("sourceOpTypes", srcTypes);
        loopOp.setMetadata("vectorizedLoop", true);
        loopOp.setMetadata("scalarizedLoop", true);

        const baseMeta = getLoopSemanticMeta(loopOp);
        if (baseMeta !== undefined) {
            setLoopSemanticMeta(loopOp, {
                ...baseMeta,
                granularity: "vector",
                vectorWidth: V,
                sourceOps: srcOps,
                sourceOpTypes: srcTypes,
            });
        }

        // Unpack [numVecs, V] -> optional Slice(0..totalElems) -> outDims
        const rawOut = loopOutputs[loopOutputs.length - 1];
        let unpacked: ConcreteValueNode;
        if (padTail > 0) {
            const [flatPadded] = tb.createOp(
                "Reshape",
                [rawOut, tb.createConstant(`vunp_p_${rootOp.id}`, int64Vec([paddedTotal]))],
                {},
                [{ type: outDtype, shape: [paddedTotal] }],
            );
            const [sliced] = tb.createOp(
                "Slice",
                [
                    flatPadded,
                    tb.createConstant(`vs_s_${rootOp.id}`, int64Vec([0])),
                    tb.createConstant(`vs_e_${rootOp.id}`, int64Vec([totalElems])),
                    tb.createConstant(`vs_a_${rootOp.id}`, int64Vec([0])),
                ],
                {},
                [{ type: outDtype, shape: [totalElems] }],
            );
            [unpacked] = tb.createOp(
                "Reshape",
                [sliced, tb.createConstant(`vout_sh_${rootOp.id}`, int64Vec(outDims))],
                {},
                [{ type: outDtype, shape: outDims as KnownShape }],
            );
        } else {
            [unpacked] = tb.createOp(
                "Reshape",
                [rawOut, tb.createConstant(`vout_sh_${rootOp.id}`, int64Vec(outDims))],
                {},
                [{ type: outDtype, shape: outDims as KnownShape }],
            );
        }

        // Reconnect final output and remove lowered chain nodes + internal intermediates
        const toRemove: (OperationNode.Class | TensorNode.Class)[] = [...chain];
        for (const op of chain) {
            for (const t of op.getOutgoers.targets.filterIs(TensorNode)) {
                if (t.id !== finalOut.id && t.type === "intermediate" && !chainIds.has(t.id)) {
                    toRemove.push(t);
                }
            }
        }
        tb.replaceAllUsesWith(finalOut, unpacked, toRemove);
        tb.removeNodes(toRemove);

        if (
            externalBuilder === undefined &&
            historyManager !== undefined &&
            tb instanceof TrackedGraphBuilder
        ) {
            historyManager.pushPatch(
                tb.commitPatch({
                    passName: this.name,
                    sourceNodeIds: srcOps,
                    sourceOpTypes: srcTypes,
                }),
            );
        }

        return true;
    }
}
