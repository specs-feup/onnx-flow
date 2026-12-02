import { describe, expect, it } from "vitest";
import Graph from "@specs-feup/flow/graph/Graph";
import {
    ConstantFoldingPass,
    ConstantNode,
    DataType,
    GraphBuilder,
    OnnxGraph,
    OperationNode,
    TensorNode,
    buildResolvedConvAttrs,
    decodeIntegerVectorFromTensorProto,
    getDataTypeMinIrVersion,
    getOpsetMinIrVersion,
    initializeSchemaRegistry,
    int32Vec,
    int64Vec,
    makeTensorProto,
    packSubByteInts,
    readConstIntegerVectorFromTensorNode,
    readScalarFromTensorNode,
    readTensorData,
    readVectorFromTensorNode,
    resolveAutoPads,
    resolveExportVersions,
    scalarFloat,
    scalarInt32,
    scalarInt64,
    toU8,
    unpackSubByteInts,
    zeroTensor,
    type TensorProto,
} from "../../../src/api.js";

function makeConst(g: OnnxGraph.Class, id: string, proto: TensorProto): ConstantNode.Class {
    return g.addNode(id).init(new ConstantNode.Builder(proto)).as(ConstantNode);
}

function foldSingleOp(
    opType: string,
    inputs: TensorProto[],
    attrs: Record<string, unknown> = {},
    maxElements = 4096,
): {
    folded: boolean;
    values?: number[] | undefined;
    shape?: (number | string)[] | undefined;
    dtype?: DataType | undefined;
} {
    const g = OnnxGraph.create();
    const b = new GraphBuilder(g, "cf");
    const cNodes = inputs.map((p, idx) => b.createConstant(`c${idx}`, p));
    const [out] = b.createOp(opType, cNodes, attrs as Record<string, never>);
    const [finalOut] = b.createOp("Identity", [out]);
    if (finalOut.is(TensorNode)) finalOut.as(TensorNode).setType("output");
    const pass = new ConstantFoldingPass(maxElements, true);
    const changed = pass.run(g);
    if (!changed) return { folded: false };
    const idOp = g
        .getOperationNodes()
        .toArray()
        .find((o) => o.type === "Identity");
    const foldedNode = idOp?.getInputs()?.[0];
    if (foldedNode && foldedNode.is(ConstantNode)) {
        const cn = foldedNode.as(ConstantNode);
        return {
            folded: true,
            values: readTensorData(cn),
            shape: cn.shape,
            dtype: cn.literalType,
        };
    }
    return { folded: changed };
}

describe("ConstantFoldingPass comprehensive op & edge-case coverage", () => {
    initializeSchemaRegistry();

    it("folds all binary arithmetic, comparison, and logical ops with broadcasting and guards", () => {
        const aF = makeTensorProto(DataType.FLOAT, [2, 2], [6, -4, 9, 2]);
        const bF = makeTensorProto(DataType.FLOAT, [2], [2, 2]);

        expect(foldSingleOp("Add", [aF, bF]).values).toEqual([8, -2, 11, 4]);
        expect(foldSingleOp("Sub", [aF, bF]).values).toEqual([4, -6, 7, 0]);
        expect(foldSingleOp("Mul", [aF, bF]).values).toEqual([12, -8, 18, 4]);
        expect(foldSingleOp("Div", [aF, bF]).values).toEqual([3, -2, 4.5, 1]);
        expect(foldSingleOp("Max", [aF, bF]).values).toEqual([6, 2, 9, 2]);
        expect(foldSingleOp("Min", [aF, bF]).values).toEqual([2, -4, 2, 2]);
        expect(foldSingleOp("Equal", [aF, bF]).values).toEqual([0, 0, 0, 1]);
        expect(foldSingleOp("Less", [aF, bF]).values).toEqual([0, 1, 0, 0]);
        expect(foldSingleOp("Greater", [aF, bF]).values).toEqual([1, 0, 1, 0]);

        // Integer Div & Mod (Euclidean and fmod=1) + div-by-zero rejection
        const aI = int64Vec([-7, 7]);
        const bI = int64Vec([3, 3]);
        expect(foldSingleOp("Div", [aI, bI]).values).toEqual([-2, 2]);
        expect(foldSingleOp("Mod", [aI, bI]).values).toEqual([2, 1]);
        expect(foldSingleOp("Mod", [aI, bI], { fmod: 1 }).values).toEqual([-1, 1]);
        expect(foldSingleOp("Div", [aI, int64Vec([0, 1])]).folded).toBe(false);
        expect(foldSingleOp("Mod", [aI, int64Vec([0, 1])]).folded).toBe(false);
        expect(foldSingleOp("Mod", [aF, bF]).folded).toBe(false); // float Mod with fmod=0

        // Logical And / Or
        const b1 = makeTensorProto(DataType.BOOL, [3], [1, 0, 1]);
        const b2 = makeTensorProto(DataType.BOOL, [3], [1, 1, 0]);
        expect(foldSingleOp("And", [b1, b2]).values).toEqual([1, 0, 0]);
        expect(foldSingleOp("Or", [b1, b2]).values).toEqual([1, 1, 1]);

        // Incompatible broadcast & maxElements guard
        expect(foldSingleOp("Add", [int64Vec([1, 2]), int64Vec([1, 2, 3])]).folded).toBe(false);
        expect(foldSingleOp("Add", [aF, bF], {}, 2).folded).toBe(false);
    });

    it("folds all unary ops, Cast variants, and rejects invalid Sqrt / unsupported Cast", () => {
        const f = makeTensorProto(DataType.FLOAT, [3], [-1.7, 0, 2.3]);
        expect(foldSingleOp("Neg", [f]).values).toEqual([1.7, -0, -2.3]);
        expect(foldSingleOp("Abs", [f]).values).toEqual([1.7, 0, 2.3]);
        expect(foldSingleOp("Floor", [f]).values).toEqual([-2, 0, 2]);
        expect(foldSingleOp("Ceil", [f]).values).toEqual([-1, 0, 3]);
        expect(foldSingleOp("Sqrt", [makeTensorProto(DataType.FLOAT, [2], [4, 9])]).values).toEqual(
            [2, 3],
        );
        expect(foldSingleOp("Sqrt", [f]).folded).toBe(false);
        expect(foldSingleOp("Not", [makeTensorProto(DataType.BOOL, [2], [0, 1])]).values).toEqual([
            1, 0,
        ]);

        expect(foldSingleOp("Cast", [f], { to: DataType.INT64 }).values).toEqual([-1, 0, 2]);
        expect(foldSingleOp("Cast", [f], { to: DataType.BOOL }).values).toEqual([1, 0, 1]);
        expect(foldSingleOp("Cast", [int64Vec([2, 3])], { to: DataType.FLOAT }).values).toEqual([
            2, 3,
        ]);
        expect(foldSingleOp("Cast", [f], { to: DataType.STRING }).folded).toBe(false);
        expect(
            foldSingleOp("Cast", [makeTensorProto(DataType.FLOAT, [1], [Infinity])], {
                to: DataType.INT64,
            }).folded,
        ).toBe(false);
    });

    it("folds Shape, Unsqueeze, Squeeze, Reshape, Concat, Gather, Slice, Transpose, Reduce, Where, and Range", () => {
        // Shape on static vs dynamic TensorNode
        const gShape = OnnxGraph.create();
        const bs = new GraphBuilder(gShape, "sh");
        const xStatic = bs.createTensor("xs", DataType.FLOAT, [2, 3, 4], "input");
        const xDyn = bs.createTensor("xd", DataType.FLOAT, [2, -1], "input");
        const [s1] = bs.createOp("Shape", [xStatic]);
        const [s2] = bs.createOp("Shape", [xDyn]);
        const [id1] = bs.createOp("Identity", [s1]);
        const [id2] = bs.createOp("Identity", [s2]);
        if (id1.is(TensorNode)) id1.as(TensorNode).setType("output");
        if (id2.is(TensorNode)) id2.as(TensorNode).setType("output");
        expect(new ConstantFoldingPass().run(gShape)).toBe(true);

        // Unsqueeze (input axes, negative axis, attr axes, duplicate/OOB rejection)
        const v2 = int64Vec([10, 20]);
        expect(foldSingleOp("Unsqueeze", [v2, int64Vec([0, -1])]).shape).toEqual([1, 2, 1]);
        expect(foldSingleOp("Unsqueeze", [v2], { axes: [0] }).shape).toEqual([1, 2]);
        expect(foldSingleOp("Unsqueeze", [v2, int64Vec([0, 0])]).folded).toBe(false);
        expect(foldSingleOp("Unsqueeze", [v2, int64Vec([5])]).folded).toBe(false);

        // Squeeze (explicit axes, negative axis, no axes, invalid non-1 dim)
        const v121 = makeTensorProto(DataType.INT64, [1, 2, 1], [10, 20]);
        expect(foldSingleOp("Squeeze", [v121, int64Vec([-1])]).shape).toEqual([1, 2]);
        expect(foldSingleOp("Squeeze", [v121]).shape).toEqual([2]);
        expect(foldSingleOp("Squeeze", [v121, int64Vec([1])]).folded).toBe(false);

        // Reshape (0 copy dim, -1 infer dim, allowzero=1, invalid cases)
        const m23 = makeTensorProto(DataType.INT64, [2, 3], [1, 2, 3, 4, 5, 6]);
        expect(foldSingleOp("Reshape", [m23, int64Vec([0, -1])]).shape).toEqual([2, 3]);
        expect(foldSingleOp("Reshape", [m23, int64Vec([3, 2])]).shape).toEqual([3, 2]);
        expect(foldSingleOp("Reshape", [m23, int64Vec([-1, -1])]).folded).toBe(false);
        expect(foldSingleOp("Reshape", [m23, int64Vec([-2, 3])]).folded).toBe(false);
        expect(foldSingleOp("Reshape", [m23, int64Vec([4, -1])]).folded).toBe(false);
        expect(foldSingleOp("Reshape", [m23, int64Vec([0, 6])], { allowzero: 1 }).folded).toBe(
            false,
        );

        // Concat (axis 1, negative axis, mismatch rejection)
        const c22a = makeTensorProto(DataType.INT64, [2, 1], [1, 2]);
        const c22b = makeTensorProto(DataType.INT64, [2, 2], [3, 4, 5, 6]);
        const catRes = foldSingleOp("Concat", [c22a, c22b], { axis: -1 });
        expect(catRes.shape).toEqual([2, 3]);
        expect(catRes.values).toEqual([1, 3, 4, 2, 5, 6]);
        expect(foldSingleOp("Concat", [c22a, int64Vec([1, 2])], { axis: 0 }).folded).toBe(false);

        // Gather (axis 1, negative index, OOB index)
        const gRes = foldSingleOp("Gather", [m23, int64Vec([-1, 0])], { axis: 1 });
        expect(gRes.shape).toEqual([2, 2]);
        expect(gRes.values).toEqual([3, 1, 6, 4]);
        expect(foldSingleOp("Gather", [m23, int64Vec([9])], { axis: 1 }).folded).toBe(false);

        // Slice (positive step, negative step, negative start/end, step=0 rejection)
        const slPos = foldSingleOp("Slice", [
            m23,
            int64Vec([0, 1]),
            int64Vec([2, 3]),
            int64Vec([0, 1]),
            int64Vec([1, 1]),
        ]);
        expect(slPos.values).toEqual([2, 3, 5, 6]);
        const slNeg = foldSingleOp("Slice", [
            int64Vec([10, 20, 30, 40]),
            int64Vec([-1]),
            int64Vec([-5]),
            int64Vec([0]),
            int64Vec([-1]),
        ]);
        expect(slNeg.values).toEqual([40, 30, 20, 10]);
        expect(
            foldSingleOp("Slice", [
                int64Vec([1, 2]),
                int64Vec([0]),
                int64Vec([2]),
                int64Vec([0]),
                int64Vec([0]),
            ]).folded,
        ).toBe(false);

        // Transpose (default perm & explicit perm & invalid perm)
        expect(foldSingleOp("Transpose", [m23]).values).toEqual([1, 4, 2, 5, 3, 6]);
        expect(foldSingleOp("Transpose", [m23], { perm: [1, 0] }).shape).toEqual([3, 2]);
        expect(foldSingleOp("Transpose", [m23], { perm: [0] }).folded).toBe(false);

        // ReduceProd & ReduceSum (keepdims 0/1, noop_with_empty_axes, all axes)
        const rSum = foldSingleOp("ReduceSum", [m23, int64Vec([1])], { keepdims: 0 });
        expect(rSum.shape).toEqual([2]);
        expect(rSum.values).toEqual([6, 15]);
        const rProd = foldSingleOp("ReduceProd", [m23], { axes: [0], keepdims: 1 });
        expect(rProd.shape).toEqual([1, 3]);
        expect(rProd.values).toEqual([4, 10, 18]);
        const rNoop = foldSingleOp("ReduceSum", [m23], { noop_with_empty_axes: 1 });
        expect(rNoop.values).toEqual([1, 2, 3, 4, 5, 6]);
        const rAll = foldSingleOp("ReduceSum", [m23], { keepdims: 0 });
        expect(rAll.values).toEqual([21]);

        // Where (broadcasted)
        const wRes = foldSingleOp("Where", [
            makeTensorProto(DataType.BOOL, [2], [1, 0]),
            makeTensorProto(DataType.FLOAT, [2, 2], [1, 2, 3, 4]),
            scalarFloat(9),
        ]);
        expect(wRes.values).toEqual([1, 9, 3, 9]);

        // Range (int, float, zero delta rejection)
        expect(
            foldSingleOp("Range", [scalarInt64(0), scalarInt64(6), scalarInt64(2)]).values,
        ).toEqual([0, 2, 4]);
        expect(
            foldSingleOp("Range", [scalarFloat(0.5), scalarFloat(2.0), scalarFloat(0.5)]).values,
        ).toEqual([0.5, 1.0, 1.5]);
        expect(foldSingleOp("Range", [scalarInt64(0), scalarInt64(4), scalarInt64(0)]).folded).toBe(
            false,
        );
    });
});

describe("ONNX Versioning & Export Version Resolution", () => {
    initializeSchemaRegistry();

    it("maps every DataType and Opset version to its exact minimum IR version", () => {
        expect(getDataTypeMinIrVersion(DataType.FLOAT6E2M3)).toBe(14);
        expect(getDataTypeMinIrVersion(DataType.FLOAT6E3M2)).toBe(14);
        expect(getDataTypeMinIrVersion(DataType.UINT2)).toBe(13);
        expect(getDataTypeMinIrVersion(DataType.INT2)).toBe(13);
        expect(getDataTypeMinIrVersion(DataType.FLOAT8E8M0)).toBe(12);
        expect(getDataTypeMinIrVersion(DataType.FLOAT4E2M1)).toBe(11);
        expect(getDataTypeMinIrVersion(DataType.UINT4)).toBe(10);
        expect(getDataTypeMinIrVersion(DataType.INT4)).toBe(10);
        expect(getDataTypeMinIrVersion(DataType.FLOAT8E4M3FN)).toBe(9);
        expect(getDataTypeMinIrVersion(DataType.FLOAT8E5M2FNUZ)).toBe(9);
        expect(getDataTypeMinIrVersion(DataType.FLOAT)).toBe(4);

        expect(getOpsetMinIrVersion(27)).toBe(14);
        expect(getOpsetMinIrVersion(25)).toBe(13);
        expect(getOpsetMinIrVersion(24)).toBe(12);
        expect(getOpsetMinIrVersion(22)).toBe(11);
        expect(getOpsetMinIrVersion(21)).toBe(10);
        expect(getOpsetMinIrVersion(19)).toBe(9);
        expect(getOpsetMinIrVersion(15)).toBe(8);
        expect(getOpsetMinIrVersion(12)).toBe(7);
        expect(getOpsetMinIrVersion(10)).toBe(5);
        expect(getOpsetMinIrVersion(9)).toBe(4);
        expect(getOpsetMinIrVersion(7)).toBe(3);
    });

    it("resolves minimum opset/IR across feature attributes, new dtypes, and nested regions", () => {
        // 1. DequantizeLinear with block_size, output_dtype, precision
        const g1 = OnnxGraph.create();
        const b1 = new GraphBuilder(g1, "v1");
        const x1 = b1.createTensor("x", DataType.INT4, [4], "input");
        const s1 = b1.createConstant("s", scalarFloat(0.1));
        b1.createOp("DequantizeLinear", [x1, s1], {
            block_size: 2,
            output_dtype: DataType.FLOAT,
            precision: 8,
        });
        expect(resolveExportVersions(g1).opsetVersion).toBeGreaterThanOrEqual(23);

        // 2. GroupNormalization + Attention(local_window_size) + QLinearMatMul(INT4) + Cast(FLOAT6E2M3/FLOAT4E2M1/INT4)
        const g2 = OnnxGraph.create();
        const b2 = new GraphBuilder(g2, "v2");
        const gx = b2.createTensor("x", DataType.FLOAT, [1, 4, 2, 2], "input");
        const gs = b2.createTensor("s", DataType.FLOAT, [4], "input");
        const gb = b2.createTensor("b", DataType.FLOAT, [4], "input");
        b2.createOp("GroupNormalization", [gx, gs, gb], { num_groups: 2, stash_type: 1 });
        b2.createOp("Attention", [gx, gx, gx], { local_window_size: 4 });
        const q4 = b2.createTensor("q4", DataType.INT4, [2, 2], "input");
        b2.createOp("MatMulInteger", [q4, q4]);
        b2.createOp("Cast", [gx], { to: DataType.INT4 });
        b2.createOp("Cast", [gx], { to: DataType.FLOAT4E2M1 });
        expect(resolveExportVersions(g2).opsetVersion).toBeGreaterThanOrEqual(25);

        // 3. Cast to FLOAT6E2M3 + tensor of FLOAT8E8M0/UINT2/FLOAT6E2M3 inside nested region + overrides
        const g3 = OnnxGraph.create();
        const inner = OnnxGraph.create();
        const bi = new GraphBuilder(inner, "vi");
        const ti = bi.createTensor("t", DataType.FLOAT6E2M3, [2], "input");
        bi.createConstant("c8", makeTensorProto(DataType.FLOAT8E8M0, [1], [1]));
        bi.createOp("Cast", [ti], { to: DataType.FLOAT6E2M3 });
        g3.addNode("loop_wrap")
            .init(new OperationNode.Builder("Loop", [], {}, [inner]))
            .as(OperationNode);
        const r3 = resolveExportVersions(g3, { targetOpset: 27, irVersion: 14 });
        expect(r3).toEqual({ irVersion: 14, opsetVersion: 27 });
    });
});

describe("TensorData extended dtype, packing, rawData, and Conv attribute coverage", () => {
    it("packs/unpacks 2-bit and 4-bit signed/unsigned integers and handles all makeTensorProto/zeroTensor types", () => {
        expect(
            unpackSubByteInts(
                Uint8Array.from(packSubByteInts([-8, -1, 0, 7], 4, true)),
                4,
                true,
                4,
            ),
        ).toEqual([-8, -1, 0, 7]);
        expect(
            unpackSubByteInts(Uint8Array.from(packSubByteInts([0, 5, 15], 4, false)), 4, false, 3),
        ).toEqual([0, 5, 15]);
        expect(
            unpackSubByteInts(
                Uint8Array.from(packSubByteInts([-2, -1, 0, 1], 2, true)),
                2,
                true,
                4,
            ),
        ).toEqual([-2, -1, 0, 1]);
        expect(
            unpackSubByteInts(
                Uint8Array.from(packSubByteInts([0, 1, 2, 3], 2, false)),
                2,
                false,
                4,
            ),
        ).toEqual([0, 1, 2, 3]);

        // Non-finite float & double encode via rawData
        expect(makeTensorProto(DataType.FLOAT, [2], [Infinity, -Infinity]).rawData).toBeDefined();
        expect(makeTensorProto(DataType.DOUBLE, [2], [NaN, 1.5]).rawData).toBeDefined();
        expect(makeTensorProto(DataType.DOUBLE, [2], [1.5, 2.5]).doubleData).toEqual([1.5, 2.5]);
        expect(makeTensorProto(DataType.UINT64, [1], [42]).uint64Data).toEqual([42]);
        expect(makeTensorProto(DataType.BOOL, [2], [0, 5]).int32Data).toEqual([0, 1]);
        expect(makeTensorProto(DataType.UINT4, [2], [1, 2]).rawData).toBeDefined();
        expect(makeTensorProto(DataType.INT4, [2], [-1, 2]).rawData).toBeDefined();
        expect(makeTensorProto(DataType.UINT2, [2], [1, 3]).rawData).toBeDefined();
        expect(makeTensorProto(DataType.INT2, [2], [-2, 1]).rawData).toBeDefined();

        expect(zeroTensor(DataType.DOUBLE, [2]).doubleData).toEqual([0, 0]);
        expect(zeroTensor(DataType.UINT64, [2]).uint64Data).toEqual([0, 0]);
        expect(zeroTensor(DataType.INT4, [3]).rawData).toBeDefined();
        expect(zeroTensor(DataType.UINT2, [5]).rawData).toBeDefined();
        expect(zeroTensor(DataType.INT32, []).int32Data).toEqual([0]);
    });

    it("decodes rawData buffers across all ONNX dtypes via readTensorData, readScalarFromTensorNode, and toU8", () => {
        expect(toU8(undefined)).toBeUndefined();
        expect(toU8(new Uint8Array([1, 2]))).toEqual(new Uint8Array([1, 2]));
        expect(toU8([3, 4])).toEqual(new Uint8Array([3, 4]));
        expect(Array.from(toU8(Buffer.from([5, 6]))!)).toEqual([5, 6]);
        expect(toU8({ type: "Buffer", data: [7, 8] })).toEqual(new Uint8Array([7, 8]));
        expect(toU8({ other: 1 })).toBeUndefined();

        const g = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const rawEntry = (id: string, dt: DataType, dims: number[], bytes: Buffer) =>
            makeConst(g, id, {
                dataType: dt,
                dims,
                rawData: { type: "Buffer", data: Array.from(bytes) },
            });

        // FLOAT, INT32, UINT32, INT64, DOUBLE, UINT64, INT16, UINT16, FLOAT16 (subnormal/Inf/NaN), BFLOAT16, UINT8, INT8, BOOL
        const b4 = Buffer.alloc(4);
        b4.writeFloatLE(2.5, 0);
        expect(readTensorData(rawEntry("r_f32", DataType.FLOAT, [], b4))).toEqual([2.5]);
        expect(readScalarFromTensorNode(rawEntry("rs_f32", DataType.FLOAT, [], b4))).toBeCloseTo(
            2.5,
        );

        const bi32 = Buffer.alloc(4);
        bi32.writeInt32LE(-12, 0);
        expect(readTensorData(rawEntry("r_i32", DataType.INT32, [], bi32))).toEqual([-12]);

        const bu32 = Buffer.alloc(4);
        bu32.writeUInt32LE(300, 0);
        expect(readTensorData(rawEntry("r_u32", DataType.UINT32, [], bu32))).toEqual([300]);

        const bi64 = Buffer.alloc(8);
        bi64.writeBigInt64LE(-99n, 0);
        expect(readTensorData(rawEntry("r_i64", DataType.INT64, [], bi64))).toEqual([-99]);

        const bf64 = Buffer.alloc(8);
        bf64.writeDoubleLE(3.25, 0);
        expect(readTensorData(rawEntry("r_f64", DataType.DOUBLE, [], bf64))).toEqual([3.25]);
        expect(readScalarFromTensorNode(rawEntry("rs_f64", DataType.DOUBLE, [], bf64))).toBeCloseTo(
            3.25,
        );

        const bu64 = Buffer.alloc(8);
        bu64.writeBigUInt64LE(123n, 0);
        expect(readTensorData(rawEntry("r_u64", DataType.UINT64, [], bu64))).toEqual([123]);

        const bi16 = Buffer.alloc(2);
        bi16.writeInt16LE(-7, 0);
        expect(readTensorData(rawEntry("r_i16", DataType.INT16, [], bi16))).toEqual([-7]);

        const bu16 = Buffer.alloc(2);
        bu16.writeUInt16LE(500, 0);
        expect(readTensorData(rawEntry("r_u16", DataType.UINT16, [], bu16))).toEqual([500]);

        // Float16: subnormal (0x0001), +Inf (0x7c00), NaN (0x7e00), -2.0 (0xc000)
        const bf16 = Buffer.alloc(8);
        bf16.writeUInt16LE(0x0001, 0);
        bf16.writeUInt16LE(0x7c00, 2);
        bf16.writeUInt16LE(0x7e00, 4);
        bf16.writeUInt16LE(0xc000, 6);
        const f16Vals = readTensorData(rawEntry("r_f16", DataType.FLOAT16, [4], bf16))!;
        expect(f16Vals[0]).toBeGreaterThan(0);
        expect(f16Vals[1]).toBe(Infinity);
        expect(Number.isNaN(f16Vals[2])).toBe(true);
        expect(f16Vals[3]).toBe(-2);

        const bbf16 = Buffer.alloc(2);
        bbf16.writeUInt16LE(0x3f80, 0);
        expect(readTensorData(rawEntry("r_bf16", DataType.BFLOAT16, [], bbf16))).toEqual([0x3f80]);

        expect(readTensorData(rawEntry("r_u8", DataType.UINT8, [], Buffer.from([200])))).toEqual([
            200,
        ]);
        expect(readTensorData(rawEntry("r_i8", DataType.INT8, [], Buffer.from([0xfe])))).toEqual([
            -2,
        ]);
        expect(readTensorData(rawEntry("r_bool", DataType.BOOL, [2], Buffer.from([0, 1])))).toEqual(
            [0, 1],
        );
        expect(
            readTensorData(rawEntry("r_str", DataType.STRING, [1], Buffer.from([65]))),
        ).toBeUndefined();

        // Sub-byte decode via readTensorData & decodeIntegerVectorFromTensorProto
        expect(
            readTensorData(makeConst(g, "r_i4", makeTensorProto(DataType.INT4, [2], [-3, 4]))),
        ).toEqual([-3, 4]);
        expect(
            readTensorData(makeConst(g, "r_u2", makeTensorProto(DataType.UINT2, [2], [1, 3]))),
        ).toEqual([1, 3]);
        expect(
            decodeIntegerVectorFromTensorProto(makeTensorProto(DataType.INT4, [2], [-2, 3])),
        ).toEqual([-2, 3]);
        expect(
            decodeIntegerVectorFromTensorProto(makeTensorProto(DataType.UINT2, [2], [0, 3])),
        ).toEqual([0, 3]);
        expect(
            decodeIntegerVectorFromTensorProto(makeTensorProto(DataType.UINT64, [2], [7, 8])),
        ).toEqual([7, 8]);
        expect(decodeIntegerVectorFromTensorProto(int32Vec([4, 5]))).toEqual([4, 5]);
        expect(
            decodeIntegerVectorFromTensorProto({
                dataType: DataType.INT64,
                dims: [1],
                rawData: { type: "Buffer", data: Array.from(bi64) },
            }),
        ).toEqual([-99]);

        // Scalar helpers on typed protos & non-constant nodes
        expect(readScalarFromTensorNode(makeConst(g, "s_i32", scalarInt32(9)))).toBe(9);
        expect(readScalarFromTensorNode(makeConst(g, "s_i64", scalarInt64(11)))).toBe(11);
        expect(
            readScalarFromTensorNode(
                makeConst(g, "s_d", makeTensorProto(DataType.DOUBLE, [], [4.5])),
            ),
        ).toBe(4.5);
        expect(readScalarFromTensorNode(undefined)).toBeUndefined();
        expect(readConstIntegerVectorFromTensorNode(undefined)).toBeUndefined();
        expect(readVectorFromTensorNode(undefined)).toBeUndefined();

        // resolveAutoPads & buildResolvedConvAttrs
        expect(resolveAutoPads("SAME_LOWER", [5, 5], [3, 3], [2, 2], [1, 1])).toEqual([1, 1, 1, 1]);
        expect(resolveAutoPads("SAME_UPPER", [4, 4], [3, 3], [2, 2], [1, 1])).toEqual([0, 0, 1, 1]);
        expect(resolveAutoPads("VALID", [5, 5], [3, 3], [1, 1], [1, 1])).toEqual([0, 0, 0, 0]);
        expect(resolveAutoPads("NOTSET", [5, 5], [3, 3], [1, 1], [1, 1], [1, 2, 1, 2])).toEqual([
            1, 2, 1, 2,
        ]);

        const opStatic = g
            .addNode("conv_s")
            .init(
                new OperationNode.Builder("Conv", [], {
                    auto_pad: "SAME_UPPER",
                    strides: [2, 2],
                    dilations: [1, 1],
                    kernel_shape: [3, 3],
                    group: 2,
                }),
            )
            .as(OperationNode);
        expect(
            buildResolvedConvAttrs(opStatic, [4, 4], [3, 3], { includeGroup: true }),
        ).toMatchObject({
            group: 2,
            pads: [0, 0, 1, 1],
        });
        expect(buildResolvedConvAttrs(opStatic, [-1, -1], [3, 3], { fixedGroup: 1 })).toMatchObject(
            {
                group: 1,
                auto_pad: "SAME_UPPER",
            },
        );
        const opValid = g
            .addNode("conv_v")
            .init(new OperationNode.Builder("Conv", [], { auto_pad: "VALID" }))
            .as(OperationNode);
        expect(buildResolvedConvAttrs(opValid, [], [])).toEqual({ auto_pad: "VALID" });
        expect(buildResolvedConvAttrs(opValid, [4], [3])).toEqual({ pads: [0, 0] });
    });
});
