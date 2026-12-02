import Graph from "@specs-feup/flow/graph/Graph";
import OnnxGraph from "../../ir/OnnxGraph.js";
import { GraphBuilder } from "../../ir/GraphBuilder.js";
import ConstantNode from "../../ir/ConstantNode.js";
import OperationNode from "../../ir/OperationNode.js";
import TensorNode from "../../ir/TensorNode.js";
import OnnxEdge from "../../ir/OnnxEdge.js";
import {
    DataType,
    type ConcreteValueNode,
    type KnownShape,
    type ValueNode,
} from "../../ir/OnnxTypes.js";
import { bool, int64Vec, readTensorData, scalarInt64, uniq } from "../../utils/index.js";
import { IndexingMode } from "../../../DecompositionOptions.js";
import { ensureInnerValueNode } from "./RecipeUtils.js";
import { setLoopSemanticMeta, type LoopCarryDescriptor } from "./LoopSemanticMeta.js";

/** Maximum magnitude covered by the binary-long-division shift table (exact in JS Number & INT64). */
const MAX_SAFE_DIV_MAGNITUDE = 2 ** 48;
const MAX_SHIFT_ITERS = 48;

function addBodyOutput(
    innerGraph: OnnxGraph.Class,
    src: ConcreteValueNode,
    outName: string,
    idOpName: string,
    dtype: DataType,
    shape: KnownShape,
): void {
    const outTensor = innerGraph
        .addNode(uniq(innerGraph, outName))
        .init(new TensorNode.Builder(dtype, shape, "output"))
        .as(TensorNode);
    const idOp = innerGraph
        .addNode(uniq(innerGraph, idOpName))
        .init(new OperationNode.Builder("Identity", [src]))
        .as(OperationNode);
    innerGraph.addEdge(src, idOp).init(new OnnxEdge.Builder(src.literalType, src.shape));
    innerGraph.addEdge(idOp, outTensor).init(new OnnxEdge.Builder(dtype, shape));
}

function attachLoopOp(
    outerBuilder: GraphBuilder,
    tag: string,
    loopInputs: ValueNode[],
    innerGraph: OnnxGraph.Class,
    outputSpecs: readonly {
        readonly name: string;
        readonly dtype: DataType;
        readonly shape: KnownShape;
    }[],
): { readonly loopOp: OperationNode.Class; readonly outputs: TensorNode.Class[] } {
    const outerGraph = outerBuilder.graph;
    const loopOp = outerBuilder
        .addNode(
            uniq(outerGraph, tag),
            new OperationNode.Builder("Loop", loopInputs, {}, [innerGraph]),
        )
        .as(OperationNode);
    loopOp.setMetadata("scalarizedLoop", true);
    loopOp.setMetadata("scalarIntDivModLoop", true);

    for (const inp of loopInputs) {
        if (outerGraph.hasNode(inp.id)) {
            outerBuilder.addEdge(inp, loopOp, inp.literalType, inp.shape);
        }
    }

    const outputs: TensorNode.Class[] = [];
    for (const spec of outputSpecs) {
        const outNode = outerBuilder
            .addNode(
                uniq(outerGraph, spec.name),
                new TensorNode.Builder(spec.dtype, spec.shape, "intermediate"),
            )
            .as(TensorNode);
        outerBuilder.addEdge(loopOp, outNode, spec.dtype, spec.shape);
        outputs.push(outNode);
    }

    const carryCount = Math.max(0, loopInputs.length - 2);
    const bodyInputs = innerGraph.getInputTensorNodes().toArray();
    const carries: LoopCarryDescriptor[] = [];
    for (let i = 0; i < carryCount; i++) {
        const spec = outputSpecs[i];
        carries.push({
            carryIndex: i,
            tag: spec.name,
            innerInputId: bodyInputs[2 + i]?.id ?? `${tag}_carry_${i}`,
            initialValId: loopInputs[2 + i].id,
            outerOutputId: outputs[i].id,
            elemType: spec.dtype,
            shape: [...spec.shape],
            role: "recurrence",
        });
    }
    const tripVal = loopInputs[0];
    const constTrip = readScalarIntConstant(tripVal);
    const resolvedTrip: number | string = constTrip !== undefined ? constTrip : tripVal.id;
    setLoopSemanticMeta(loopOp, {
        granularity: "scalar",
        indexingMode: IndexingMode.Pointer,
        tripCount: resolvedTrip,
        axes: [{ name: "bit", extent: resolvedTrip, kind: "reduction" }],
        carries,
        aguPointers: [],
        scanOutputCount: Math.max(0, outputSpecs.length - carryCount),
    });

    return { loopOp, outputs };
}

function readScalarIntConstant(node: ValueNode): number | undefined {
    if (!node.is(ConstantNode)) return undefined;
    const vals = readTensorData(node.as(ConstantNode));
    if (vals === undefined || vals.length !== 1) return undefined;
    const v = vals[0];
    if (!Number.isFinite(v) || !Number.isInteger(v)) return undefined;
    return v;
}

/**
 * Emits an exact non-negative `INT64` `(qAbs, rAbs)` binary long-division loop for
 * compile-time constant positive divisor `cAbs >= 2` using only native scalar primitives
 * (`Loop`, `Gather`, `Less`, `Not`, `Sub`, `Add`, `Where`, `Identity`).
 */
function emitConstantDivisorUnsigned(
    outerBuilder: GraphBuilder,
    u: ConcreteValueNode,
    cAbs: number,
    tag: string,
    maxMagnitude: number,
): { readonly qAbs: ConcreteValueNode; readonly rAbs: ConcreteValueNode } {
    const mults: number[] = [];
    const pows: number[] = [];
    let p = 1;
    let m = cAbs;
    while (m <= maxMagnitude) {
        mults.push(m);
        pows.push(p);
        if (m > Math.floor(maxMagnitude / 2)) break;
        m *= 2;
        p *= 2;
    }
    mults.reverse();
    pows.reverse();

    const multTable = outerBuilder.createConstant(`${tag}_mtbl`, int64Vec(mults));
    const pow2Table = outerBuilder.createConstant(`${tag}_ptbl`, int64Vec(pows));
    const tripCount = outerBuilder.createConstant(`${tag}_trip`, scalarInt64(mults.length));
    const condTrue = outerBuilder.createConstant(`${tag}_cond`, bool(true));
    const zeroI64 = outerBuilder.createConstant(`${tag}_z0`, scalarInt64(0));

    const innerGraph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
    const ib = new GraphBuilder(innerGraph, `${tag}_b`);

    const iter = innerGraph
        .addNode(uniq(innerGraph, `${tag}_iter`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    const condIn = innerGraph
        .addNode(uniq(innerGraph, `${tag}_cond_in`))
        .init(new TensorNode.Builder(DataType.BOOL, [], "input"))
        .as(TensorNode);
    const remIn = innerGraph
        .addNode(uniq(innerGraph, `${tag}_rem_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    const qIn = innerGraph
        .addNode(uniq(innerGraph, `${tag}_q_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);

    const multCap = ensureInnerValueNode(ib, multTable);
    const powCap = ensureInnerValueNode(ib, pow2Table);
    const [cand] = ib.createOp("Gather", [multCap, iter], { axis: 0 }, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [bit] = ib.createOp("Gather", [powCap, iter], { axis: 0 }, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [lt] = ib.createOp("Less", [remIn, cand], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [fits] = ib.createOp("Not", [lt], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [remSub] = ib.createOp("Sub", [remIn, cand], {}, [{ type: DataType.INT64, shape: [] }]);
    const [qAdd] = ib.createOp("Add", [qIn, bit], {}, [{ type: DataType.INT64, shape: [] }]);
    const [remNext] = ib.createOp("Where", [fits, remSub, remIn], {}, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [qNext] = ib.createOp("Where", [fits, qAdd, qIn], {}, [
        { type: DataType.INT64, shape: [] },
    ]);

    addBodyOutput(innerGraph, condIn, `${tag}_cond_out`, `${tag}_id_cond`, DataType.BOOL, []);
    addBodyOutput(innerGraph, remNext, `${tag}_rem_out`, `${tag}_id_rem`, DataType.INT64, []);
    addBodyOutput(innerGraph, qNext, `${tag}_q_out`, `${tag}_id_q`, DataType.INT64, []);

    const { outputs } = attachLoopOp(
        outerBuilder,
        `${tag}_loop`,
        [tripCount, condTrue, u, zeroI64],
        innerGraph,
        [
            { name: `${tag}_r_abs`, dtype: DataType.INT64, shape: [] },
            { name: `${tag}_q_abs`, dtype: DataType.INT64, shape: [] },
        ],
    );

    return { rAbs: outputs[0], qAbs: outputs[1] };
}

/**
 * Emits an overflow-free, 2-loop binary long-division for runtime `INT64` scalars
 * `u >= 0, v > 0`:
 * 1. Shift-up scan loop builds `[v, 2v, ..., 2^k*v]` and `[1, 2, ..., 2^k]` while `d <= u - d`
 *    (guaranteed `L >= 1` iterations so scan outputs are never empty).
 * 2. Descending subtraction loop recovers exact `(qAbs, rAbs)` in `L` iterations.
 */
function emitDynamicDivisorUnsigned(
    outerBuilder: GraphBuilder,
    u: ConcreteValueNode,
    v: ConcreteValueNode,
    tag: string,
): { readonly qAbs: ConcreteValueNode; readonly rAbs: ConcreteValueNode } {
    const maxTrip = outerBuilder.createConstant(`${tag}_maxtrip`, scalarInt64(MAX_SHIFT_ITERS));
    const condTrue = outerBuilder.createConstant(`${tag}_cond1`, bool(true));
    const oneI64 = outerBuilder.createConstant(`${tag}_one`, scalarInt64(1));
    const zeroI64 = outerBuilder.createConstant(`${tag}_z0`, scalarInt64(0));

    // Loop 1: Build doubling tables via scan outputs (always >= 1 iteration)
    const g1 = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
    const b1 = new GraphBuilder(g1, `${tag}_l1`);
    g1.addNode(uniq(g1, `${tag}_l1_iter`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    g1.addNode(uniq(g1, `${tag}_l1_cond_in`))
        .init(new TensorNode.Builder(DataType.BOOL, [], "input"))
        .as(TensorNode);
    const dIn = g1
        .addNode(uniq(g1, `${tag}_l1_d_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    const bitIn = g1
        .addNode(uniq(g1, `${tag}_l1_bit_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);

    const uCap1 = ensureInnerValueNode(b1, u);
    const [uMinusD] = b1.createOp("Sub", [uCap1, dIn], {}, [{ type: DataType.INT64, shape: [] }]);
    const [stop] = b1.createOp("Less", [uMinusD, dIn], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [cont] = b1.createOp("Not", [stop], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [dNext] = b1.createOp("Add", [dIn, dIn], {}, [{ type: DataType.INT64, shape: [] }]);
    const [bitNext] = b1.createOp("Add", [bitIn, bitIn], {}, [{ type: DataType.INT64, shape: [] }]);

    addBodyOutput(g1, cont, `${tag}_l1_cond_out`, `${tag}_l1_id_cond`, DataType.BOOL, []);
    addBodyOutput(g1, dNext, `${tag}_l1_d_out`, `${tag}_l1_id_d`, DataType.INT64, []);
    addBodyOutput(g1, bitNext, `${tag}_l1_bit_out`, `${tag}_l1_id_bit`, DataType.INT64, []);
    addBodyOutput(g1, dIn, `${tag}_l1_d_scan`, `${tag}_l1_id_dscan`, DataType.INT64, []);
    addBodyOutput(g1, bitIn, `${tag}_l1_bit_scan`, `${tag}_l1_id_bscan`, DataType.INT64, []);

    const { outputs: l1Outs } = attachLoopOp(
        outerBuilder,
        `${tag}_shift_loop`,
        [maxTrip, condTrue, v, oneI64],
        g1,
        [
            { name: `${tag}_d_fin`, dtype: DataType.INT64, shape: [] },
            { name: `${tag}_bit_fin`, dtype: DataType.INT64, shape: [] },
            { name: `${tag}_d_tbl`, dtype: DataType.INT64, shape: [-1] },
            { name: `${tag}_bit_tbl`, dtype: DataType.INT64, shape: [-1] },
        ],
    );
    const dTable = l1Outs[2];
    const bitTable = l1Outs[3];

    const [tblShape] = outerBuilder.createOp("Shape", [dTable], {}, [
        { type: DataType.INT64, shape: [1] },
    ]);
    const [tblLen] = outerBuilder.createOp("Gather", [tblShape, zeroI64], { axis: 0 }, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [lastIdx] = outerBuilder.createOp("Sub", [tblLen, oneI64], {}, [
        { type: DataType.INT64, shape: [] },
    ]);

    // Loop 2: Walk tables in reverse (L-1 .. 0) to subtract & accumulate quotient
    const g2 = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
    const b2 = new GraphBuilder(g2, `${tag}_l2`);
    const iter2 = g2
        .addNode(uniq(g2, `${tag}_l2_iter`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    const condIn2 = g2
        .addNode(uniq(g2, `${tag}_l2_cond_in`))
        .init(new TensorNode.Builder(DataType.BOOL, [], "input"))
        .as(TensorNode);
    const remIn2 = g2
        .addNode(uniq(g2, `${tag}_l2_rem_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);
    const qIn2 = g2
        .addNode(uniq(g2, `${tag}_l2_q_in`))
        .init(new TensorNode.Builder(DataType.INT64, [], "input"))
        .as(TensorNode);

    const dTblCap = ensureInnerValueNode(b2, dTable);
    const bitTblCap = ensureInnerValueNode(b2, bitTable);
    const lastIdxCap = ensureInnerValueNode(b2, lastIdx);

    const [revIdx] = b2.createOp("Sub", [lastIdxCap, iter2], {}, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [cand] = b2.createOp("Gather", [dTblCap, revIdx], { axis: 0 }, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [bit] = b2.createOp("Gather", [bitTblCap, revIdx], { axis: 0 }, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [lt] = b2.createOp("Less", [remIn2, cand], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [fits] = b2.createOp("Not", [lt], {}, [{ type: DataType.BOOL, shape: [] }]);
    const [remSub] = b2.createOp("Sub", [remIn2, cand], {}, [{ type: DataType.INT64, shape: [] }]);
    const [qAdd] = b2.createOp("Add", [qIn2, bit], {}, [{ type: DataType.INT64, shape: [] }]);
    const [remNext] = b2.createOp("Where", [fits, remSub, remIn2], {}, [
        { type: DataType.INT64, shape: [] },
    ]);
    const [qNext] = b2.createOp("Where", [fits, qAdd, qIn2], {}, [
        { type: DataType.INT64, shape: [] },
    ]);

    addBodyOutput(g2, condIn2, `${tag}_l2_cond_out`, `${tag}_l2_id_cond`, DataType.BOOL, []);
    addBodyOutput(g2, remNext, `${tag}_l2_rem_out`, `${tag}_l2_id_rem`, DataType.INT64, []);
    addBodyOutput(g2, qNext, `${tag}_l2_q_out`, `${tag}_l2_id_q`, DataType.INT64, []);

    const condTrue2 = outerBuilder.createConstant(`${tag}_cond2`, bool(true));
    const { outputs: l2Outs } = attachLoopOp(
        outerBuilder,
        `${tag}_sub_loop`,
        [tblLen, condTrue2, u, zeroI64],
        g2,
        [
            { name: `${tag}_r_abs`, dtype: DataType.INT64, shape: [] },
            { name: `${tag}_q_abs`, dtype: DataType.INT64, shape: [] },
        ],
    );

    return { rAbs: l2Outs[0], qAbs: l2Outs[1] };
}

/**
 * Lowers a 0D scalar `INT64` or `INT32` `Div` or `Mod` op into native scalar
 * primitives (`Loop`, `Add`, `Sub`, `Less`, `Equal`, `Not`, `And`, `Where`,
 * `Gather`, `Shape`, `Identity`, plus `Cast` for `INT32`).
 *
 * Semantics match ONNX exactly:
 * - `Div`: truncation toward zero.
 * - `Mod` (`fmod=1`): C remainder (sign matches dividend `a`).
 * - `Mod` (`fmod=0`, default): Python remainder (sign matches divisor `b`).
 */
export function emitScalarIntDivMod(
    builder: GraphBuilder,
    aIn: ConcreteValueNode,
    bIn: ConcreteValueNode,
    kind: "Div" | "Mod",
    fmod: number,
    dtype: DataType,
    tag: string,
): ConcreteValueNode {
    const isI32 = dtype === DataType.INT32;
    const a: ConcreteValueNode = isI32
        ? builder.createOp("Cast", [aIn], { to: DataType.INT64 }, [
              { type: DataType.INT64, shape: [] },
          ])[0]
        : aIn;
    const b: ConcreteValueNode = isI32
        ? builder.createOp("Cast", [bIn], { to: DataType.INT64 }, [
              { type: DataType.INT64, shape: [] },
          ])[0]
        : bIn;

    const zero = builder.createConstant(`${tag}_zero`, scalarInt64(0));
    const constB = readScalarIntConstant(bIn);

    // Fast trivial divisor ±1
    let resI64: ConcreteValueNode;
    if (constB === 1) {
        resI64 =
            kind === "Div"
                ? builder.createOp("Identity", [a], {}, [{ type: DataType.INT64, shape: [] }])[0]
                : zero;
    } else if (constB === -1) {
        resI64 =
            kind === "Div"
                ? builder.createOp("Sub", [zero, a], {}, [{ type: DataType.INT64, shape: [] }])[0]
                : zero;
    } else {
        const [aNeg] = builder.createOp("Less", [a, zero], {}, [
            { type: DataType.BOOL, shape: [] },
        ]);
        const [negA] = builder.createOp("Sub", [zero, a], {}, [
            { type: DataType.INT64, shape: [] },
        ]);
        const [u] = builder.createOp("Where", [aNeg, negA, a], {}, [
            { type: DataType.INT64, shape: [] },
        ]);

        let bNeg: ConcreteValueNode | undefined;
        let qAbs: ConcreteValueNode;
        let rAbs: ConcreteValueNode;

        if (constB !== undefined && constB !== 0 && Math.abs(constB) <= MAX_SAFE_DIV_MAGNITUDE) {
            const cAbs = Math.abs(constB);
            const maxMag = isI32 ? 2 ** 31 : MAX_SAFE_DIV_MAGNITUDE;
            ({ qAbs, rAbs } = emitConstantDivisorUnsigned(builder, u, cAbs, tag, maxMag));
        } else {
            [bNeg] = builder.createOp("Less", [b, zero], {}, [{ type: DataType.BOOL, shape: [] }]);
            const [negB] = builder.createOp("Sub", [zero, b], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            const [v] = builder.createOp("Where", [bNeg, negB, b], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            ({ qAbs, rAbs } = emitDynamicDivisorUnsigned(builder, u, v, tag));
        }

        const isConstBNeg = constB !== undefined && constB < 0;
        const bNegNode = bNeg ?? builder.createConstant(`${tag}_bneg`, bool(isConstBNeg));

        if (kind === "Div") {
            const [sameSign] =
                constB !== undefined
                    ? isConstBNeg
                        ? [aNeg]
                        : builder.createOp("Not", [aNeg], {}, [{ type: DataType.BOOL, shape: [] }])
                    : builder.createOp("Equal", [aNeg, bNegNode], {}, [
                          { type: DataType.BOOL, shape: [] },
                      ]);
            const [negQ] = builder.createOp("Sub", [zero, qAbs], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            [resI64] = builder.createOp("Where", [sameSign, qAbs, negQ], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
        } else {
            // Truncated remainder (sign matches dividend a)
            const [negR] = builder.createOp("Sub", [zero, rAbs], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            const [tRem] = builder.createOp("Where", [aNeg, negR, rAbs], {}, [
                { type: DataType.INT64, shape: [] },
            ]);
            if (fmod !== 0) {
                resI64 = tRem;
            } else {
                // Python/ONNX default fmod=0: if tRem != 0 && sign(a) != sign(b), add b
                const [isZeroRem] = builder.createOp("Equal", [tRem, zero], {}, [
                    { type: DataType.BOOL, shape: [] },
                ]);
                const [remNonZero] = builder.createOp("Not", [isZeroRem], {}, [
                    { type: DataType.BOOL, shape: [] },
                ]);
                const [sameSign] = builder.createOp("Equal", [aNeg, bNegNode], {}, [
                    { type: DataType.BOOL, shape: [] },
                ]);
                const [diffSign] = builder.createOp("Not", [sameSign], {}, [
                    { type: DataType.BOOL, shape: [] },
                ]);
                const [needAdjust] = builder.createOp("And", [remNonZero, diffSign], {}, [
                    { type: DataType.BOOL, shape: [] },
                ]);
                const [adjRem] = builder.createOp("Add", [tRem, b], {}, [
                    { type: DataType.INT64, shape: [] },
                ]);
                [resI64] = builder.createOp("Where", [needAdjust, adjRem, tRem], {}, [
                    { type: DataType.INT64, shape: [] },
                ]);
            }
        }
    }

    if (isI32) {
        return builder.createOp("Cast", [resI64], { to: DataType.INT32 }, [
            { type: DataType.INT32, shape: [] },
        ])[0];
    }
    return resI64;
}
