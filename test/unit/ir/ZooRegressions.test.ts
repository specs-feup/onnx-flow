import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import {
    AttributeType,
    BUILTIN_TARGET_PROFILES,
    ConstantNode,
    DataType,
    GraphBuilder,
    HistoryManager,
    OnnxGraph,
    OnnxGraphTransformer,
    collectGraphMetrics,
    createGraph,
    exportGraphToOnnxBuffer,
    initializeSchemaRegistry,
    makeTensorProto,
    type RawOnnxModel,
} from "../../../src/api.js";
import { OnnxGraphExporter } from "../../../src/io/OnnxGraphExporter.js";
import { AlgebraicSimplificationPass } from "../../../src/onnx/transformation/optimization/AlgebraicSimplificationPass.js";
import { createAccumulatorCarry } from "../../../src/onnx/transformation/loop-lowering/LoopBuilder.js";
import { PostLoopLoweringPass } from "../../../src/onnx/transformation/loop-lowering/PostLoopLoweringPass.js";
import { emitScalarIntDivMod } from "../../../src/onnx/transformation/loop-lowering/ScalarIntDivMod.js";
import { TrackedGraphBuilder } from "../../../src/onnx/transformation/tracking/TrackedGraphBuilder.js";
import { IndexingMode } from "../../../src/DecompositionOptions.js";

describe("Model Zoo regression fixes (Loader, Exporter, Dropout, If-branch PostLoop, Batch Removal)", () => {
    initializeSchemaRegistry();

    it("avoids ID collisions when tensor output names match numeric node indices", () => {
        const raw: RawOnnxModel = {
            irVersion: 7,
            opsetImport: [{ domain: "", version: 12 }],
            graph: {
                name: "numeric_collision",
                input: [
                    {
                        name: "x",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimValue: 1 }, { dimValue: 4 }] },
                            },
                        },
                    },
                ],
                output: [
                    {
                        name: "y",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimValue: 1 }, { dimValue: 4 }] },
                            },
                        },
                    },
                ],
                // Node #0 produces tensor named "1", which would collide with nodeIndex "1"
                node: [
                    { name: "", opType: "Relu", input: ["x"], output: ["1"] },
                    { name: "", opType: "Relu", input: ["1"], output: ["y"] },
                ],
            },
        };

        const g = createGraph(raw);
        expect(g.getOperationNodes().length).toBe(2);
        expect(g.hasNode("1")).toBe(true);
    });

    it("decodes protobuf Buffer STRING attributes (e.g. auto_pad) and preserves TENSOR attributes on export", () => {
        const raw: RawOnnxModel = {
            irVersion: 7,
            opsetImport: [{ domain: "", version: 18 }],
            graph: {
                name: "attr_roundtrip",
                input: [
                    {
                        name: "x",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: {
                                    dim: [
                                        { dimValue: 1 },
                                        { dimValue: 1 },
                                        { dimValue: 4 },
                                        { dimValue: 4 },
                                    ],
                                },
                            },
                        },
                    },
                    {
                        name: "s",
                        type: {
                            tensorType: {
                                elemType: DataType.INT64,
                                shape: { dim: [{ dimValue: 1 }] },
                            },
                        },
                    },
                ],
                output: [
                    {
                        name: "pool_out",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: {
                                    dim: [
                                        { dimValue: 1 },
                                        { dimValue: 1 },
                                        { dimValue: 2 },
                                        { dimValue: 2 },
                                    ],
                                },
                            },
                        },
                    },
                    {
                        name: "cos_out",
                        type: {
                            tensorType: {
                                elemType: DataType.INT64,
                                shape: { dim: [{ dimValue: 2 }] },
                            },
                        },
                    },
                ],
                node: [
                    {
                        name: "pool0",
                        opType: "MaxPool",
                        input: ["x"],
                        output: ["pool_out"],
                        attribute: [
                            { name: "kernel_shape", type: AttributeType.INTS, ints: [2, 2] },
                            { name: "strides", type: AttributeType.INTS, ints: [2, 2] },
                            {
                                name: "auto_pad",
                                type: AttributeType.STRING,
                                s: Buffer.from("SAME_UPPER", "utf8") as unknown as string,
                            },
                        ],
                    },
                    {
                        name: "cos0",
                        opType: "ConstantOfShape",
                        input: ["s"],
                        output: ["cos_out"],
                        attribute: [
                            {
                                name: "value",
                                type: AttributeType.TENSOR,
                                t: makeTensorProto(DataType.INT64, [1], [1]),
                            },
                        ],
                    },
                ],
            },
        };

        const g = createGraph(raw);
        const ops = g.getOperationNodes().toArray();
        const poolOp = ops.find((o) => o.type === "MaxPool")!;
        expect(poolOp.attributes["auto_pad"]).toBe("SAME_UPPER");

        const exported = OnnxGraphExporter.exportToOnnxJson(g);
        const expPool = exported.graph!.node!.find((n) => n.opType === "MaxPool")!;
        const autoPadAttr = expPool.attribute!.find((a) => a.name === "auto_pad");
        expect(autoPadAttr?.type).toBe(AttributeType.STRING);
        expect(Buffer.from(autoPadAttr!.s!, "base64").toString("utf8")).toBe("SAME_UPPER");

        const expCos = exported.graph!.node!.find((n) => n.opType === "ConstantOfShape")!;
        const valAttr = expCos.attribute!.find((a) => a.name === "value");
        expect(valAttr?.type).toBe(AttributeType.TENSOR);
        expect(valAttr?.t?.dataType).toBe(DataType.INT64);
    });

    it("eliminates inference-mode Dropout (including unused mask) while preserving training_mode=true", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "drop");
        const x = b.createTensor("X", DataType.FLOAT, [1, 4], "input");
        const [r1] = b.createOp("Relu", [x]);
        const ratio = b.createConstant("ratio", makeTensorProto(DataType.FLOAT, [], [0.5]));
        const trainFalse = b.createConstant("tm_false", makeTensorProto(DataType.BOOL, [], [0]));
        const [dOut] = b.createOp("Dropout", [r1, ratio, trainFalse], {}, [
            { type: DataType.FLOAT, shape: [1, 4] },
            { type: DataType.BOOL, shape: [1, 4] },
        ]);
        const [finalOut] = b.createOp("Relu", [dOut]);
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === finalOut.id)
            ?.setType("output");

        const changed = new AlgebraicSimplificationPass().run(g);
        expect(changed).toBe(true);
        expect(
            g
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Dropout"),
        ).toBe(false);

        // training_mode=true must NOT be eliminated
        const gTrain = OnnxGraph.create();
        const bt = new GraphBuilder(gTrain, "drop_train");
        const xt = bt.createTensor("X", DataType.FLOAT, [1, 4], "input");
        const rt = bt.createConstant("ratio", makeTensorProto(DataType.FLOAT, [], [0.5]));
        const trainTrue = bt.createConstant("tm_true", makeTensorProto(DataType.BOOL, [], [1]));
        const [dtOut] = bt.createOp("Dropout", [xt, rt, trainTrue]);
        bt.createOp("Relu", [dtOut]);
        new AlgebraicSimplificationPass().run(gTrain);
        expect(
            gTrain
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Dropout"),
        ).toBe(true);
    });

    it("recurses PostLoopLoweringPass into If subgraphs to lower zero-fill Expand nodes", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "if_root");
        const cond = b.createTensor("cond", DataType.BOOL, [], "input");
        const shape = b.createConstant("sh", makeTensorProto(DataType.INT64, [1], [4]));

        const makeBranch = (tag: string): OnnxGraph.Class => {
            const sg = OnnxGraph.create();
            const sb = new GraphBuilder(sg, tag);
            const zero = sb.createConstant("z", makeTensorProto(DataType.FLOAT, [1], [0]));
            const sh = sb.createConstant("sh", makeTensorProto(DataType.INT64, [1], [4]));
            const [expOut] = sb.createOp("Expand", [zero, sh], {}, [
                { type: DataType.FLOAT, shape: [4] },
            ]);
            const [res] = sb.createOp("Relu", [expOut]);
            sg.getTensorNodes()
                .toArray()
                .find((t) => t.id === res.id)
                ?.setType("output");
            return sg;
        };

        const thenG = makeBranch("then");
        const elseG = makeBranch("else");
        const [ifOut] = b.createOp(
            "If",
            [cond],
            {},
            [{ type: DataType.FLOAT, shape: [4] }],
            [thenG, elseG],
        );
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === ifOut.id)
            ?.setType("output");
        expect(shape.id).toBeDefined();

        const hm = new HistoryManager(g);
        const pass = new PostLoopLoweringPass({
            loopLowering: true,
            coalesce: true,
            fuse: true,
            indexingMode: IndexingMode.Pointer,
            useScanOutputs: false,
            fuseMultiOutput: false,
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        });
        expect(pass.run(g, hm)).toBe(true);
        for (const sg of [thenG, elseG]) {
            const types = sg
                .getOperationNodes()
                .toArray()
                .map((o) => o.type);
            expect(types).not.toContain("Expand");
            expect(types).toContain("ConstantOfShape");
        }
    });

    it("supports batch TrackedGraphBuilder.removeNodes with exact undo restoration", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "batch");
        const x = b.createTensor("X", DataType.FLOAT, [2], "input");
        const [r1] = b.createOp("Relu", [x]);
        const [r2] = b.createOp("Relu", [r1]);
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === r2.id)
            ?.setType("output");
        const opsBefore = g.getOperationNodes().toArray();
        expect(opsBefore.length).toBe(2);

        const hm = new HistoryManager(g);
        const tb = new TrackedGraphBuilder(g, "batch_rem", "Remove both Relus", "batch");
        tb.removeNodes(opsBefore);
        hm.pushPatch(tb.commitPatch({ passName: "TestBatch" }));
        expect(g.getOperationNodes().length).toBe(0);

        hm.undo();
        expect(g.getOperationNodes().length).toBe(2);

        // Also ensure OnnxGraphTransformer smoke compiles cleanly after batch changes
        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        }).apply(g, false);
        expect(g.getOperationNodes().length).toBeGreaterThan(0);
    });

    it("normalizes protobuf string TensorProto dims to numbers so Concat/Reshape/Gemm keep rank 2", () => {
        const raw: RawOnnxModel = {
            irVersion: 7,
            opsetImport: [{ domain: "", version: 12 }],
            graph: {
                name: "string_dims_mobilenet",
                input: [
                    {
                        name: "x",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: {
                                    dim: [
                                        { dimParam: "batch_size" },
                                        { dimValue: 4 },
                                        { dimValue: 1 },
                                        { dimValue: 1 },
                                    ],
                                },
                            },
                        },
                    },
                ],
                output: [
                    {
                        name: "out",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimParam: "batch_size" }, { dimValue: 2 }] },
                            },
                        },
                    },
                ],
                initializer: [
                    {
                        name: "idx0",
                        dataType: DataType.INT64,
                        dims: [],
                        int64Data: [0],
                    },
                    {
                        name: "neg1",
                        dataType: DataType.INT64,
                        // protobufjs decodes repeated int64 dims as strings
                        dims: ["1"] as unknown as number[],
                        int64Data: [-1],
                    },
                    {
                        name: "w",
                        dataType: DataType.FLOAT,
                        dims: ["2", "4"] as unknown as number[],
                        floatData: [1, 0, 0, 0, 0, 1, 0, 0],
                    },
                    {
                        name: "b",
                        dataType: DataType.FLOAT,
                        dims: ["2"] as unknown as number[],
                        floatData: [0, 0],
                    },
                ],
                node: [
                    { name: "s", opType: "Shape", input: ["x"], output: ["sh"] },
                    {
                        name: "g",
                        opType: "Gather",
                        input: ["sh", "idx0"],
                        output: ["n0"],
                        attribute: [{ name: "axis", type: AttributeType.INT, i: 0 }],
                    },
                    {
                        name: "u",
                        opType: "Unsqueeze",
                        input: ["n0"],
                        output: ["n1"],
                        attribute: [{ name: "axes", type: AttributeType.INTS, ints: [0] }],
                    },
                    {
                        name: "c",
                        opType: "Concat",
                        input: ["n1", "neg1"],
                        output: ["newsh"],
                        attribute: [{ name: "axis", type: AttributeType.INT, i: 0 }],
                    },
                    { name: "r", opType: "Reshape", input: ["x", "newsh"], output: ["flat"] },
                    {
                        name: "gm",
                        opType: "Gemm",
                        input: ["flat", "w", "b"],
                        output: ["out"],
                        attribute: [{ name: "transB", type: AttributeType.INT, i: 1 }],
                    },
                ],
            },
        };

        const g = createGraph(raw);
        new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: true,
        }).apply(g);

        const outTensor = g
            .getTensorNodes()
            .toArray()
            .find((t) => t.type === "output");
        expect(outTensor).toBeDefined();
        expect(outTensor!.shape.length).toBe(2);
    });

    it("lowers dynamic-batch static-spatial 1x1 Conv without Slice/ReduceProd/Concat overhead", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "c1x1_dyn");
        const x = b.createTensor("X", DataType.FLOAT, [-1, 4, 3, 3], "input");
        const w = b.createConstant(
            "W",
            makeTensorProto(DataType.FLOAT, [8, 4, 1, 1], new Array(32).fill(0.1)),
        );
        const [y] = b.createOp(
            "Conv",
            [x, w],
            { kernel_shape: [1, 1], strides: [1, 1], pads: [0, 0, 0, 0] },
            [{ type: DataType.FLOAT, shape: [-1, 8, 3, 3] }],
        );
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === y.id)
            ?.setType("output");

        new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: true,
        }).apply(g);

        const opTypes = g
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(opTypes).toContain("MatMul");
        expect(opTypes).not.toContain("Slice");
        expect(opTypes).not.toContain("ReduceProd");
        expect(opTypes).not.toContain("Concat");
        expect(opTypes).not.toContain("ScatterElements");
    });

    it("preserves custom node domains and extra opset imports on roundtrip (e.g. com.microsoft)", () => {
        const raw: RawOnnxModel = {
            irVersion: 7,
            opsetImport: [
                { domain: "", version: 12 },
                { domain: "com.microsoft", version: 1 },
            ],
            graph: {
                name: "custom_domain_roundtrip",
                input: [
                    {
                        name: "x",
                        type: {
                            tensorType: {
                                elemType: DataType.UINT8,
                                shape: { dim: [{ dimValue: 1 }, { dimValue: 4 }] },
                            },
                        },
                    },
                ],
                output: [
                    {
                        name: "y",
                        type: {
                            tensorType: {
                                elemType: DataType.UINT8,
                                shape: { dim: [{ dimValue: 1 }, { dimValue: 4 }] },
                            },
                        },
                    },
                ],
                node: [
                    {
                        name: "qadd",
                        opType: "QLinearAdd",
                        domain: "com.microsoft",
                        input: ["x"],
                        output: ["y"],
                    },
                ],
            },
        };

        const g = createGraph(raw);
        const exported = OnnxGraphExporter.exportToOnnxJson(g);
        expect(
            exported.opsetImport?.some((i) => i.domain === "com.microsoft" && i.version === 1),
        ).toBe(true);
        const expNode = exported.graph!.node!.find((n) => n.opType === "QLinearAdd")!;
        expect(expNode.domain).toBe("com.microsoft");
    });

    it("marks Slice outputs dynamic when starts/ends are runtime tensors and handles negative axes", () => {
        const raw: RawOnnxModel = {
            irVersion: 7,
            opsetImport: [{ domain: "", version: 13 }],
            graph: {
                name: "slice_dyn_and_neg_axis",
                input: [
                    {
                        name: "x",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimParam: "seq" }, { dimValue: 16 }] },
                            },
                        },
                    },
                    {
                        name: "dyn_start",
                        type: {
                            tensorType: {
                                elemType: DataType.INT64,
                                shape: { dim: [{ dimValue: 1 }] },
                            },
                        },
                    },
                    {
                        name: "dyn_end",
                        type: {
                            tensorType: {
                                elemType: DataType.INT64,
                                shape: { dim: [{ dimValue: 1 }] },
                            },
                        },
                    },
                ],
                output: [
                    {
                        name: "y_dyn",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimParam: "out_s" }, { dimValue: 16 }] },
                            },
                        },
                    },
                    {
                        name: "y_neg",
                        type: {
                            tensorType: {
                                elemType: DataType.FLOAT,
                                shape: { dim: [{ dimParam: "seq" }, { dimValue: 8 }] },
                            },
                        },
                    },
                ],
                initializer: [
                    { name: "ax0", dataType: DataType.INT64, dims: [1], int64Data: [0] },
                    { name: "s8", dataType: DataType.INT64, dims: [1], int64Data: [8] },
                    { name: "e16", dataType: DataType.INT64, dims: [1], int64Data: [16] },
                    { name: "ax_neg1", dataType: DataType.INT64, dims: [1], int64Data: [-1] },
                ],
                node: [
                    {
                        name: "slice_dyn",
                        opType: "Slice",
                        input: ["x", "dyn_start", "dyn_end", "ax0"],
                        output: ["y_dyn"],
                    },
                    {
                        name: "slice_neg",
                        opType: "Slice",
                        input: ["x", "s8", "e16", "ax_neg1"],
                        output: ["y_neg"],
                    },
                ],
            },
        };

        const g = createGraph(raw);
        const yDyn = g
            .getTensorNodes()
            .toArray()
            .find((t) => t.id === "y_dyn")!;
        expect(yDyn.shape).toEqual([-1, 16]);

        const yNeg = g
            .getTensorNodes()
            .toArray()
            .find((t) => t.id === "y_neg")!;
        expect(yNeg.shape).toEqual(["seq", 8]);

        // LowerSliceRecipe must lower slice_neg (static axis -1 -> 1) to Gather(axis=1)
        // while skipping slice_dyn (dynamic bounds on dynamic axis 0).
        new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: false,
            recipeFilter: { allowedRecipes: ["LowerSlice"] },
        }).apply(g);

        const ops = g.getOperationNodes().toArray();
        expect(ops.some((o) => o.type === "Slice")).toBe(true);
        const gather = ops.find((o) => o.type === "Gather");
        expect(gather).toBeDefined();
        expect(gather!.attributes["axis"]).toBe(1);
    });

    it("lowers QLinearAdd, unrolls 1D INT64 ReduceProd on scalar-cgra, and matches dynamic-k ScatterND", () => {
        // 1. QLinearAdd lowering
        const gq = OnnxGraph.create();
        const bq = new GraphBuilder(gq, "qa");
        const a = bq.createTensor("A", DataType.UINT8, [1, 4], "input");
        const b = bq.createTensor("B", DataType.UINT8, [4], "input");
        const sc = bq.createConstant("sc", makeTensorProto(DataType.FLOAT, [], [0.1]));
        const zp = bq.createConstant("zp", makeTensorProto(DataType.UINT8, [], [0]));
        const [qOut] = bq.createOp("QLinearAdd", [a, sc, zp, b, sc, zp, sc, zp], {}, [
            { type: DataType.UINT8, shape: [1, 4] },
        ]);
        gq.getTensorNodes()
            .toArray()
            .find((t) => t.id === qOut.id)
            ?.setType("output");
        new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: false,
            recipeFilter: { allowedRecipes: ["LowerQLinearAdd"] },
        }).apply(gq);
        const qTypes = gq
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(qTypes).not.toContain("QLinearAdd");
        expect(qTypes).toContain("DequantizeLinear");
        expect(qTypes).toContain("Add");
        expect(qTypes).toContain("QuantizeLinear");

        // 2. PostLoopLoweringPass unrolls 1D INT64 ReduceProd on scalar-cgra
        const gr = OnnxGraph.create();
        const br = new GraphBuilder(gr, "rp");
        const shVec = br.createTensor("sh", DataType.INT64, [4], "input");
        const ax0 = br.createConstant("ax0", makeTensorProto(DataType.INT64, [1], [0]));
        const [rpOut] = br.createOp("ReduceProd", [shVec, ax0], { keepdims: 0 }, [
            { type: DataType.INT64, shape: [] },
        ]);
        gr.getTensorNodes()
            .toArray()
            .find((t) => t.id === rpOut.id)
            ?.setType("output");
        const hm = new HistoryManager(gr);
        const pass = new PostLoopLoweringPass({
            loopLowering: true,
            coalesce: true,
            fuse: true,
            indexingMode: IndexingMode.Pointer,
            useScanOutputs: false,
            fuseMultiOutput: false,
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        });
        expect(pass.run(gr, hm)).toBe(true);
        const rpTypes = gr
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(rpTypes).not.toContain("ReduceProd");
        expect(rpTypes.filter((t) => t === "Gather").length).toBe(4);
        expect(rpTypes.filter((t) => t === "Mul").length).toBe(3);

        // 3. LowerScatterND matches when indices last dim is dynamic (-1)
        const gs = OnnxGraph.create();
        const bs = new GraphBuilder(gs, "snd");
        const data = bs.createTensor("D", DataType.FLOAT, [-1, 1, -1, -1], "input");
        const idx = bs.createTensor("I", DataType.INT64, [-1, 1, -1, 1, -1], "input");
        const upd = bs.createTensor("U", DataType.FLOAT, [-1, -1, -1, -1], "input");
        const [sOut] = bs.createOp("ScatterND", [data, idx, upd], {}, [
            { type: DataType.FLOAT, shape: [-1, 1, -1, -1] },
        ]);
        gs.getTensorNodes()
            .toArray()
            .find((t) => t.id === sOut.id)
            ?.setType("output");
        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        }).apply(gs);
        const sTypes = gs
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(sTypes).not.toContain("ScatterND");
        expect(sTypes).toContain("Loop");
    });

    it("uses ConstantOfShape for large static accumulator carries instead of literal zero arrays", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "carry");

        // Small static carry (<= 256) stays a compact ConstantNode
        const smallCarry = createAccumulatorCarry(b, DataType.FLOAT, [4, 4], "small");
        expect(smallCarry.initialVal.is(ConstantNode)).toBe(true);

        // Large static carry (> 256) emits native ConstantOfShape without materializing zeros
        const largeFloat = createAccumulatorCarry(b, DataType.FLOAT, [1, 16, 16, 16], "large_f");
        expect(largeFloat.initialVal.is(ConstantNode)).toBe(false);
        expect(largeFloat.shape).toEqual([4096]);

        const largeInt = createAccumulatorCarry(b, DataType.INT64, [1, 1024], "large_i");
        expect(largeInt.initialVal.is(ConstantNode)).toBe(false);
        expect(largeInt.shape).toEqual([1024]);

        const cosOps = g
            .getOperationNodes()
            .toArray()
            .filter((o) => o.type === "ConstantOfShape");
        expect(cosOps.length).toBe(2);
        // Non-FLOAT carry sets explicit single-element zero tensor attribute
        expect(cosOps.some((o) => "value" in o.attributes)).toBe(true);
        // No huge literal float/int arrays created in graph
        for (const c of g.getConstantNodes()) {
            const fl = c.constantValue.floatData?.length ?? 0;
            const il = c.constantValue.int64Data?.length ?? 0;
            expect(Math.max(fl, il)).toBeLessThanOrEqual(256);
        }
    });

    it("exports large rawData Buffers without copying to number[] or calling Object.keys on TypedArrays", async () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "rawbuf");
        const x = b.createTensor("x", DataType.FLOAT, [1, 4096], "input");
        const weightBytes = Buffer.alloc(4096 * 4);
        weightBytes.writeFloatLE(1.25, 0);
        const w = b.createConstant("w", {
            dataType: DataType.FLOAT,
            dims: [4096],
            rawData: { type: "Buffer", data: weightBytes },
        });
        const [y] = b.createOp("Add", [x, w], {}, [{ type: DataType.FLOAT, shape: [1, 4096] }]);
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === y.id)
            ?.setType("output");

        const exported = OnnxGraphExporter.exportToOnnxJson(g);
        const initW = exported.graph?.initializer?.find((t) => t.name === w.id);
        expect(Buffer.isBuffer(initW?.rawData)).toBe(true);
        // JSON.stringify still yields standard Node Buffer JSON shape
        const parsed = JSON.parse(JSON.stringify(initW)) as {
            rawData?: { type?: string; data?: number[] };
        };
        expect(parsed.rawData?.type).toBe("Buffer");
        expect(parsed.rawData?.data?.length).toBe(4096 * 4);

        const encoded = await exportGraphToOnnxBuffer(g);
        expect(encoded.byteLength).toBeGreaterThan(4096 * 4);
    });

    it("lowers dynamic 2D SAME_UPPER Conv and dynamic 1D Conv with bias to 100% scalar-cgra and matches ORT", async () => {
        ort.env.wasm.numThreads = 1;
        const cgra = BUILTIN_TARGET_PROFILES["scalar-cgra"];
        const runPair = async (
            buildGraph: () => OnnxGraph.Class,
            feeds: Record<string, ort.Tensor>,
        ): Promise<void> => {
            const gBefore = buildGraph();
            const gAfter = buildGraph();
            new OnnxGraphTransformer({ targetProfile: cgra }).apply(gAfter);

            const metrics = collectGraphMetrics(gAfter);
            const residual = Object.keys(metrics.opCountsByType).filter(
                (t) => !cgra.nativePrimitives.has(t),
            );
            expect(residual).toEqual([]);

            const bufBefore = await exportGraphToOnnxBuffer(gBefore);
            const bufAfter = await exportGraphToOnnxBuffer(gAfter);
            const sBefore = await ort.InferenceSession.create(bufBefore, {
                executionProviders: ["wasm"],
                intraOpNumThreads: 1,
            });
            const sAfter = await ort.InferenceSession.create(bufAfter, {
                executionProviders: ["wasm"],
                intraOpNumThreads: 1,
            });
            try {
                const outB = await sBefore.run(feeds);
                const outA = await sAfter.run(feeds);
                for (const name of sBefore.outputNames) {
                    expect(outA[name].dims).toEqual(outB[name].dims);
                    const da = outA[name].data as Float32Array;
                    const db = outB[name].data as Float32Array;
                    expect(da.length).toBe(db.length);
                    for (let i = 0; i < da.length; i++) {
                        expect(Math.abs(da[i] - db[i])).toBeLessThan(1e-4);
                    }
                }
            } finally {
                await sBefore.release();
                await sAfter.release();
            }
        };

        // 1. Dynamic 2D Conv with auto_pad="SAME_UPPER" & stride=[2,2] (tiny-yolov3 pattern)
        const w2d = Float32Array.from({ length: 2 * 2 * 3 * 3 }, (_, i) => ((i % 7) - 3) * 0.25);
        const b2d = Float32Array.from([0.1, -0.2]);
        await runPair(
            () => {
                const g = OnnxGraph.create();
                const b = new GraphBuilder(g, "c2d");
                const x = b.createTensor("x", DataType.FLOAT, [-1, 2, -1, -1], "input");
                const w = b.createConstant(
                    "w",
                    makeTensorProto(DataType.FLOAT, [2, 2, 3, 3], Array.from(w2d)),
                );
                const bias = b.createConstant(
                    "b",
                    makeTensorProto(DataType.FLOAT, [2], Array.from(b2d)),
                );
                const [y] = b.createOp(
                    "Conv",
                    [x, w, bias],
                    { auto_pad: "SAME_UPPER", strides: [2, 2], kernel_shape: [3, 3] },
                    [{ type: DataType.FLOAT, shape: [-1, 2, -1, -1] }],
                );
                g.getTensorNodes()
                    .toArray()
                    .find((t) => t.id === y.id)
                    ?.setType("output");
                return g;
            },
            {
                c2d_x: new ort.Tensor(
                    "float32",
                    Float32Array.from({ length: 1 * 2 * 5 * 5 }, (_, i) => (i - 20) * 0.1),
                    [1, 2, 5, 5],
                ),
            },
        );

        // 2. Dynamic 1D Conv with bias, pads=[1,1], stride=[2] (silero-vad pattern)
        const w1d = Float32Array.from({ length: 3 * 2 * 3 }, (_, i) => ((i % 5) - 2) * 0.3);
        const b1d = Float32Array.from([0.5, -0.1, 0.2]);
        await runPair(
            () => {
                const g = OnnxGraph.create();
                const b = new GraphBuilder(g, "c1d");
                const x = b.createTensor("x", DataType.FLOAT, [-1, -1, -1], "input");
                const w = b.createConstant(
                    "w",
                    makeTensorProto(DataType.FLOAT, [3, 2, 3], Array.from(w1d)),
                );
                const bias = b.createConstant(
                    "b",
                    makeTensorProto(DataType.FLOAT, [3], Array.from(b1d)),
                );
                const [y] = b.createOp(
                    "Conv",
                    [x, w, bias],
                    { pads: [1, 1], strides: [2], kernel_shape: [3] },
                    [{ type: DataType.FLOAT, shape: [-1, 3, -1] }],
                );
                g.getTensorNodes()
                    .toArray()
                    .find((t) => t.id === y.id)
                    ?.setType("output");
                return g;
            },
            {
                c1d_x: new ort.Tensor(
                    "float32",
                    Float32Array.from({ length: 2 * 2 * 7 }, (_, i) => (i - 10) * 0.15),
                    [2, 2, 7],
                ),
            },
        );
    });

    it("lowers signed scalar INT64 Div and Mod (const & dynamic divisors, fmod=0 & fmod=1) bit-exactly in ORT", async () => {
        ort.env.wasm.numThreads = 1;
        const cgra = BUILTIN_TARGET_PROFILES["scalar-cgra"];
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "idiv_test");

        const aIn = b.createTensor("a", DataType.INT64, [], "input");
        const bIn = b.createTensor("b", DataType.INT64, [], "input");
        const c3 = b.createConstant("c3", makeTensorProto(DataType.INT64, [], [3]));

        const qConst = emitScalarIntDivMod(b, aIn, c3, "Div", 0, DataType.INT64, "qc");
        const qDyn = emitScalarIntDivMod(b, aIn, bIn, "Div", 0, DataType.INT64, "qd");
        const mPy = emitScalarIntDivMod(b, aIn, bIn, "Mod", 0, DataType.INT64, "mpy");
        const mC = emitScalarIntDivMod(b, aIn, bIn, "Mod", 1, DataType.INT64, "mc");

        const outNodes = [qConst, qDyn, mPy, mC];
        for (const n of outNodes) {
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === n.id)
                ?.setType("output");
        }

        const metrics = collectGraphMetrics(g);
        const residual = Object.keys(metrics.opCountsByType).filter(
            (t) => !cgra.nativePrimitives.has(t),
        );
        expect(residual).toEqual([]);

        const buf = await exportGraphToOnnxBuffer(g);
        const sess = await ort.InferenceSession.create(buf, {
            executionProviders: ["wasm"],
            intraOpNumThreads: 1,
        });
        try {
            const cases: [number, number][] = [
                [0, 5],
                [2, 5],
                [5, 5],
                [17, 3],
                [-17, 3],
                [17, -3],
                [-17, -3],
                [-6, 3],
                [1024, 7],
            ];
            for (const [av, bv] of cases) {
                const res = await sess.run({
                    [aIn.id]: new ort.Tensor("int64", BigInt64Array.from([BigInt(av)]), []),
                    [bIn.id]: new ort.Tensor("int64", BigInt64Array.from([BigInt(bv)]), []),
                });
                const expQc = Math.trunc(av / 3);
                const expQd = Math.trunc(av / bv);
                const expMc = av - expQd * bv;
                const expMpy = ((av % bv) + bv) % bv;
                // JS ((a%b)+b)%b handles positive b; for negative b adjust Python mod:
                const pyMod = expMc !== 0 && expMc < 0 !== bv < 0 ? expMc + bv : expMc;
                expect(Number((res[qConst.id].data as BigInt64Array)[0])).toBe(expQc);
                expect(Number((res[qDyn.id].data as BigInt64Array)[0])).toBe(expQd);
                expect(Number((res[mPy.id].data as BigInt64Array)[0])).toBe(
                    bv > 0 ? expMpy : pyMod,
                );
                expect(Number((res[mC.id].data as BigInt64Array)[0])).toBe(expMc);
            }
        } finally {
            await sess.release();
        }
    });
});
