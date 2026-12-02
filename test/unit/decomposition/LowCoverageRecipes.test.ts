import { describe, expect, it } from "vitest";
import {
    DataType,
    GraphBuilder,
    IndexingMode,
    LoopLoweringPass,
    LowerAttentionRecipe,
    LowerDequantizeLinearRecipe,
    LowerPadRecipe,
    LowerPowSmallIntRecipe,
    LowerQuantizeLinearRecipe,
    LowerTopKRecipe,
    OnnxGraph,
    TensorNode,
    applyRecipes,
    floatVec,
    initializeSchemaRegistry,
    int32Vec,
    int64Vec,
    makeTensorProto,
    scalarFloat,
    scalarInt64,
} from "../../../src/api.js";

describe("Low-coverage canonicalization & loop-lowering recipes", () => {
    initializeSchemaRegistry();

    it("covers LowerTopKRecipe (k=1/k=2, largest=0/1, FLOAT/INT32, rawData K, and match guards)", () => {
        const recipe = new LowerTopKRecipe();

        // 1. FLOAT k=2, largest=1, axis=-1
        const g1 = OnnxGraph.create();
        const b1 = new GraphBuilder(g1, "tk1");
        const x1 = b1.createTensor("x", DataType.FLOAT, [2, 4], "input");
        const k1 = b1.createConstant("k", int64Vec([2]));
        b1.createOp("TopK", [x1, k1], { axis: -1, largest: 1 }, [
            { type: DataType.FLOAT, shape: [2, 2] },
            { type: DataType.INT64, shape: [2, 2] },
        ]);
        expect(applyRecipes(g1, [recipe])).toBe(1);
        expect(
            g1
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Concat"),
        ).toBe(true);
        expect(
            g1
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "ArgMax"),
        ).toBe(true);

        // 2. INT32 k=1, largest=0, rawData INT32 K constant, axis=0
        const g2 = OnnxGraph.create();
        const b2 = new GraphBuilder(g2, "tk2");
        const x2 = b2.createTensor("x", DataType.INT32, [3, 2], "input");
        const bufI32 = Buffer.alloc(4);
        bufI32.writeInt32LE(1, 0);
        const k2 = b2.createConstant("k", {
            dataType: DataType.INT32,
            dims: [1],
            rawData: { type: "Buffer", data: Array.from(bufI32) },
        });
        b2.createOp("TopK", [x2, k2], { axis: 0, largest: 0 }, [
            { type: DataType.INT32, shape: [1, 2] },
            { type: DataType.INT64, shape: [1, 2] },
        ]);
        expect(applyRecipes(g2, [recipe])).toBe(1);
        expect(
            g2
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "ArgMin"),
        ).toBe(true);

        // 3. INT32 k=2, largest=1 with rawData INT64 K
        const g3 = OnnxGraph.create();
        const b3 = new GraphBuilder(g3, "tk3");
        const x3 = b3.createTensor("x", DataType.INT32, [4], "input");
        const bufI64 = Buffer.alloc(8);
        bufI64.writeBigInt64LE(2n, 0);
        const k3 = b3.createConstant("k", {
            dataType: DataType.INT64,
            dims: [1],
            rawData: { type: "Buffer", data: Array.from(bufI64) },
        });
        b3.createOp("TopK", [x3, k3], { axis: 0, largest: 1 }, [
            { type: DataType.INT32, shape: [2] },
            { type: DataType.INT64, shape: [2] },
        ]);
        expect(applyRecipes(g3, [recipe])).toBe(1);

        // 4. Non-matching guards: dynamic input, non-const K, k > dim, k = 0, int32Data K
        const g4 = OnnxGraph.create();
        const b4 = new GraphBuilder(g4, "tk4");
        const xDyn = b4.createTensor("xd", DataType.FLOAT, [-1, 4], "input");
        const kDyn = b4.createTensor("kd", DataType.INT64, [1], "input");
        const xStatic = b4.createTensor("xs", DataType.FLOAT, [2, 3], "input");
        b4.createOp("TopK", [xDyn, b4.createConstant("ka", int32Vec([2]))]);
        b4.createOp("TopK", [xStatic, kDyn]);
        b4.createOp("TopK", [xStatic, b4.createConstant("kb", int32Vec([0]))]);
        b4.createOp("TopK", [xStatic, b4.createConstant("kc", int32Vec([9]))]);
        expect(applyRecipes(g4, [recipe])).toBe(0);
    });

    it("covers LowerPadRecipe (constant, edge, reflect, negative crop, axes input, and guards)", () => {
        const recipe = new LowerPadRecipe();

        // Constant mode with explicit constant_value + negative axis subset + crop
        const g1 = OnnxGraph.create();
        const b1 = new GraphBuilder(g1, "p1");
        const x1 = b1.createTensor("x", DataType.FLOAT, [2, 4], "input");
        b1.createOp(
            "Pad",
            [
                x1,
                b1.createConstant("pads", int64Vec([1, 2])),
                b1.createConstant("val", scalarFloat(-1)),
                b1.createConstant("axes", int64Vec([-1])),
            ],
            { mode: "constant" },
            [{ type: DataType.FLOAT, shape: [2, 7] }],
        );
        expect(applyRecipes(g1, [recipe])).toBe(1);

        // Negative pads (crop) + default constant_value
        const gCrop = OnnxGraph.create();
        const bCrop = new GraphBuilder(gCrop, "pc");
        const xc = bCrop.createTensor("x", DataType.FLOAT, [4, 5], "input");
        bCrop.createOp("Pad", [xc, bCrop.createConstant("pads", int64Vec([-1, 0, -1, 1]))], {
            mode: "constant",
        });
        expect(applyRecipes(gCrop, [recipe])).toBe(1);

        // Edge mode
        const gEdge = OnnxGraph.create();
        const bEdge = new GraphBuilder(gEdge, "pe");
        const xe = bEdge.createTensor("x", DataType.FLOAT, [3, 4], "input");
        bEdge.createOp("Pad", [xe, bEdge.createConstant("pads", int64Vec([1, 2, 1, 1]))], {
            mode: "edge",
        });
        expect(applyRecipes(gEdge, [recipe])).toBe(1);

        // Reflect mode (valid) + reflect rejected when pad >= dim + unsupported mode "wrap" + dynamic
        const gRef = OnnxGraph.create();
        const bRef = new GraphBuilder(gRef, "pr");
        const xr = bRef.createTensor("x", DataType.FLOAT, [3, 4], "input");
        bRef.createOp("Pad", [xr, bRef.createConstant("pads", int64Vec([1, 2, 1, 2]))], {
            mode: "reflect",
        });
        expect(applyRecipes(gRef, [recipe])).toBe(1);

        const gRej = OnnxGraph.create();
        const bRej = new GraphBuilder(gRej, "pj");
        const xj = bRej.createTensor("x", DataType.FLOAT, [2, 3], "input");
        const xDyn = bRej.createTensor("xd", DataType.FLOAT, [-1, 3], "input");
        bRej.createOp("Pad", [xj, bRej.createConstant("p_bad_ref", int64Vec([2, 0, 0, 0]))], {
            mode: "reflect",
        });
        bRej.createOp("Pad", [xj, bRej.createConstant("p_wrap", int64Vec([1, 1, 1, 1]))], {
            mode: "wrap",
        });
        bRej.createOp("Pad", [xDyn, bRej.createConstant("p_dyn", int64Vec([1, 1, 1, 1]))], {
            mode: "constant",
        });
        expect(applyRecipes(gRej, [recipe])).toBe(0);
    });

    it("covers LowerAttentionRecipe (4D, KV cache, bool/float/cast masks, qk_matmul_output_mode 0..3, dynamic scale, guards)", () => {
        const recipe = new LowerAttentionRecipe();

        // 1. 4D MHA + past_key/past_value + 3D BOOL mask + explicit scale + softcap + qk_matmul_output_mode=0..3
        for (const mode of [0, 1, 2, 3]) {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, `a4_${mode}`);
            const q = b.createTensor("q", DataType.FLOAT, [1, 2, 3, 4], "input");
            const k = b.createTensor("k", DataType.FLOAT, [1, 2, 3, 4], "input");
            const v = b.createTensor("v", DataType.FLOAT, [1, 2, 3, 4], "input");
            const mask = b.createTensor(
                "m",
                mode === 0 ? DataType.BOOL : mode === 1 ? DataType.FLOAT : DataType.INT32,
                mode === 0 ? [1, 3, 5] : [1, 2, 3, 5],
                "input",
            );
            const pk = b.createTensor("pk", DataType.FLOAT, [1, 2, 2, 4], "input");
            const pv = b.createTensor("pv", DataType.FLOAT, [1, 2, 2, 4], "input");
            const outs = b.createOp(
                "Attention",
                [q, k, v, mask, pk, pv],
                {
                    scale: mode === 0 ? 0.5 : 0,
                    is_causal: mode === 1 ? 1 : 0,
                    softcap: mode === 2 ? 30.0 : 0.0,
                    qk_matmul_output_mode: mode,
                },
                [
                    { type: DataType.FLOAT, shape: [1, 2, 3, 4] },
                    { type: DataType.FLOAT, shape: [1, 2, 5, 4] },
                    { type: DataType.FLOAT, shape: [1, 2, 5, 4] },
                    { type: DataType.FLOAT, shape: [1, 2, 3, 5] },
                ],
            );
            for (const o of outs) {
                if (o.is(TensorNode)) o.as(TensorNode).setType("output");
            }
            expect(applyRecipes(g, [recipe])).toBe(1);
        }

        // 2. Dynamic head_dim fallback (4D with unknown headDimK)
        const gDyn = OnnxGraph.create();
        const bDyn = new GraphBuilder(gDyn, "adyn");
        const qd = bDyn.createTensor("q", DataType.FLOAT, [1, 2, -1, -1], "input");
        const kd = bDyn.createTensor("k", DataType.FLOAT, [1, 2, -1, -1], "input");
        const vd = bDyn.createTensor("v", DataType.FLOAT, [1, 2, -1, -1], "input");
        bDyn.createOp("Attention", [qd, kd, vd], {}, [
            { type: DataType.FLOAT, shape: [1, 2, -1, -1] },
        ]);
        expect(applyRecipes(gDyn, [recipe])).toBe(1);

        // 3. Non-matching guards (rank 2, 3D missing q_num_heads / kv_num_heads)
        const gBad = OnnxGraph.create();
        const bBad = new GraphBuilder(gBad, "abad");
        const q2 = bBad.createTensor("q2", DataType.FLOAT, [3, 4], "input");
        const q3 = bBad.createTensor("q3", DataType.FLOAT, [1, 3, 8], "input");
        bBad.createOp("Attention", [q2, q2, q2]);
        bBad.createOp("Attention", [q3, q3, q3], {});
        bBad.createOp("Attention", [q3, q3, q3], { q_num_heads: 2 });
        expect(applyRecipes(gBad, [recipe])).toBe(0);
    });

    it("covers LowerPowSmallIntRecipe across all supported exponents and rejection guards", () => {
        const recipe = new LowerPowSmallIntRecipe();
        const exps = [0, 1, 2, 3, 4, 5, 6, 8, 0.5, -0.5, -1, -2];

        for (const p of exps) {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, `pw_${String(p).replace(".", "d").replace("-", "m")}`);
            const x = b.createTensor("x", DataType.FLOAT, [2, 3], "input");
            const e = b.createConstant(
                "e",
                p === 2 ? makeTensorProto(DataType.FLOAT, [1, 1], [p]) : scalarFloat(p),
            );
            b.createOp("Pow", [x, e], {}, [{ type: DataType.FLOAT, shape: [2, 3] }]);
            expect(applyRecipes(g, [recipe])).toBe(1);
        }

        // Rejection guards: unsupported exp 7, non-uniform exp, float exp on INT64 base, non-const exp, rank mismatch
        const gRej = OnnxGraph.create();
        const bRej = new GraphBuilder(gRej, "pwrej");
        const xf = bRej.createTensor("xf", DataType.FLOAT, [2, 3], "input");
        const xi = bRej.createTensor("xi", DataType.INT64, [2, 3], "input");
        const edyn = bRej.createTensor("edyn", DataType.FLOAT, [], "input");
        bRej.createOp("Pow", [xf, bRej.createConstant("e7", scalarFloat(7))]);
        bRej.createOp("Pow", [xf, bRej.createConstant("evec", floatVec([2, 2]))]);
        bRej.createOp("Pow", [xi, bRej.createConstant("em1", scalarFloat(-1))]);
        bRej.createOp("Pow", [xf, edyn]);
        bRej.createOp("Pow", [
            xf,
            bRej.createConstant("e3d", makeTensorProto(DataType.FLOAT, [1, 1, 1], [2])),
        ]);
        expect(applyRecipes(gRej, [recipe])).toBe(0);
    });

    it("covers LowerQuantizeLinearRecipe and LowerDequantizeLinearRecipe (per-axis, signed/unsigned, optional ZP, guards)", () => {
        const ql = new LowerQuantizeLinearRecipe();
        const dql = new LowerDequantizeLinearRecipe();

        // 1. Per-axis INT8 QuantizeLinear with negative axis & per-axis ZP
        const g1 = OnnxGraph.create();
        const b1 = new GraphBuilder(g1, "ql1");
        const x1 = b1.createTensor("x", DataType.FLOAT, [2, 3, 4], "input");
        const s1 = b1.createConstant("s", floatVec([0.1, 0.2, 0.3, 0.4]));
        const z1 = b1.createConstant("z", makeTensorProto(DataType.INT8, [4], [0, 1, -1, 2]));
        b1.createOp("QuantizeLinear", [x1, s1, z1], { axis: -1 }, [
            { type: DataType.INT8, shape: [2, 3, 4] },
        ]);
        expect(applyRecipes(g1, [ql])).toBe(1);

        // 2. Per-tensor UINT8 QuantizeLinear without ZP (uses output_dtype attr)
        const g2 = OnnxGraph.create();
        const b2 = new GraphBuilder(g2, "ql2");
        const x2 = b2.createTensor("x", DataType.FLOAT, [2, 3], "input");
        const s2 = b2.createConstant("s", scalarFloat(0.25));
        b2.createOp("QuantizeLinear", [x2, s2], { output_dtype: DataType.UINT8 }, [
            { type: DataType.UINT8, shape: [2, 3] },
        ]);
        expect(applyRecipes(g2, [ql])).toBe(1);

        // 3. Per-axis DequantizeLinear (DOUBLE output, negative axis, with ZP) + without ZP
        const g3 = OnnxGraph.create();
        const b3 = new GraphBuilder(g3, "dql1");
        const x3 = b3.createTensor("x", DataType.INT8, [2, 4, 3], "input");
        const s3 = b3.createConstant("s", floatVec([0.1, 0.2, 0.3, 0.4]));
        const z3 = b3.createConstant("z", makeTensorProto(DataType.INT8, [4], [0, 1, -1, 2]));
        b3.createOp("DequantizeLinear", [x3, s3, z3], { axis: -2 }, [
            { type: DataType.DOUBLE, shape: [2, 4, 3] },
        ]);
        b3.createOp("DequantizeLinear", [x3, b3.createConstant("s0", scalarFloat(0.5))], {}, [
            { type: DataType.FLOAT, shape: [2, 4, 3] },
        ]);
        expect(applyRecipes(g3, [dql])).toBe(2);

        // 4. Blocked quantization (block_size != 0) rejected by both non-blocked recipes
        const g4 = OnnxGraph.create();
        const b4 = new GraphBuilder(g4, "blk");
        const x4 = b4.createTensor("x", DataType.FLOAT, [4], "input");
        const s4 = b4.createConstant("s", floatVec([0.1, 0.2]));
        b4.createOp("QuantizeLinear", [x4, s4], { block_size: 2, output_dtype: DataType.INT8 });
        b4.createOp("DequantizeLinear", [x4, s4], { block_size: 2 });
        expect(applyRecipes(g4, [ql, dql])).toBe(0);
    });

    it("covers LowerResizeRecipe coordinate modes, nearest modes, linear mode, dynamic sizes/scales, and Radix indexing", () => {
        const cases: Array<{
            mode: string;
            coord: string;
            nearest?: string;
            useSizes?: boolean;
            dynamic?: boolean;
            indexing?: IndexingMode;
        }> = [
            { mode: "nearest", coord: "half_pixel", nearest: "floor", useSizes: true },
            { mode: "nearest", coord: "pytorch_half_pixel", nearest: "ceil", useSizes: false },
            {
                mode: "nearest",
                coord: "align_corners",
                nearest: "round_prefer_ceil",
                useSizes: true,
            },
            {
                mode: "nearest",
                coord: "asymmetric",
                nearest: "round_prefer_floor",
                useSizes: false,
                indexing: IndexingMode.Radix,
            },
            { mode: "linear", coord: "align_corners", useSizes: true },
            { mode: "linear", coord: "half_pixel", useSizes: false, dynamic: true },
            { mode: "nearest", coord: "half_pixel", useSizes: true, dynamic: true },
        ];

        for (let i = 0; i < cases.length; i++) {
            const c = cases[i];
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, `rs_${i}`);
            const isDynamic = c.dynamic === true;
            const rank2Dyn = isDynamic && c.mode === "linear";
            const x = b.createTensor(
                "x",
                DataType.FLOAT,
                rank2Dyn ? [-1, -1] : isDynamic ? [1, 1, -1, -1] : [1, 1, 2, 2],
                "input",
            );
            const roi = b.createConstant("roi", floatVec([]));
            const attrs: Record<string, unknown> = {
                mode: c.mode,
                coordinate_transformation_mode: c.coord,
            };
            if (c.nearest !== undefined) attrs["nearest_mode"] = c.nearest;

            if (c.useSizes === true) {
                const sizes = isDynamic
                    ? b.createTensor("sz", DataType.INT32, [4], "input")
                    : b.createConstant("sz", int64Vec([1, 1, 4, 4]));
                const scalesEmpty = b.createConstant("sc_empty", floatVec([]));
                b.createOp("Resize", [x, roi, scalesEmpty, sizes], attrs as Record<string, never>, [
                    { type: DataType.FLOAT, shape: isDynamic ? [1, 1, -1, -1] : [1, 1, 4, 4] },
                ]);
            } else {
                const scales = isDynamic
                    ? b.createTensor("sc", DataType.DOUBLE, rank2Dyn ? [2] : [4], "input")
                    : b.createConstant("sc", floatVec([1, 1, 2, 2]));
                b.createOp("Resize", [x, roi, scales], attrs as Record<string, never>, [
                    {
                        type: DataType.FLOAT,
                        shape: rank2Dyn ? [-1, -1] : isDynamic ? [1, 1, -1, -1] : [1, 1, 4, 4],
                    },
                ]);
            }

            const pass = new LoopLoweringPass({
                coalesce: true,
                fuse: false,
                indexingMode: c.indexing ?? IndexingMode.Pointer,
            });
            expect(pass.run(g)).toBe(true);
            expect(
                g
                    .getOperationNodes()
                    .toArray()
                    .some((o) => o.type === "Loop"),
            ).toBe(true);
        }

        // Also test scalarInt64 import sanity
        expect(scalarInt64(1).int64Data).toEqual([1]);
    });
});
