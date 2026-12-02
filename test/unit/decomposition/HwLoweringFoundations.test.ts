import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import {
    BUILTIN_TARGET_PROFILES,
    DataType,
    GraphBuilder,
    IndexingMode,
    OnnxGraph,
    OnnxGraphTransformer,
    Schedule,
    SpecializeShapesPass,
    exportGraphToOnnxBuffer,
    getLoopSemanticMeta,
    initializeSchemaRegistry,
    makeTensorProto,
} from "../../../src/api.js";

describe("HW Lowering Foundations (#1 LoopSemanticMeta & #2 SpecializeShapesPass)", () => {
    initializeSchemaRegistry();

    it("attaches rich LoopSemanticMeta (axes, carries, AGU pointers, sourceOps) to elementwise, MatMul, and Conv loops", () => {
        // 1. Broadcast elementwise Add + Relu
        const gEw = OnnxGraph.create();
        const bEw = new GraphBuilder(gEw, "ew");
        const x = bEw.createTensor("x", DataType.FLOAT, [2, 4], "input");
        const bias = bEw.createTensor("b", DataType.FLOAT, [4], "input");
        const [added] = bEw.createOp("Add", [x, bias], {}, [
            { type: DataType.FLOAT, shape: [2, 4] },
        ]);
        const [relued] = bEw.createOp("Relu", [added], {}, [
            { type: DataType.FLOAT, shape: [2, 4] },
        ]);
        gEw.getTensorNodes()
            .toArray()
            .find((t) => t.id === relued.id)
            ?.setType("output");

        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        }).apply(gEw);

        const ewLoops = gEw
            .getOperationNodes()
            .toArray()
            .filter((o) => o.type === "Loop");
        expect(ewLoops.length).toBe(1);

        const ewMeta = getLoopSemanticMeta(ewLoops[0]);
        expect(ewMeta).toBeDefined();
        expect(ewMeta!.granularity).toBe("scalar");
        expect(ewMeta!.indexingMode).toBe(IndexingMode.Pointer);
        expect(ewMeta!.tripCount).toBe(8);
        expect(ewMeta!.carries.some((c) => c.role === "output_accumulator")).toBe(true);
        expect(ewMeta!.aguPointers.length).toBeGreaterThanOrEqual(2);
        expect(ewMeta!.aguPointers.some((a) => a.isUniformStep && a.uniformStep === 1)).toBe(true);
        expect(ewMeta!.sourceOpTypes).toContain("Add");
        expect(ewMeta!.sourceOpTypes).toContain("Relu");

        // 2. Conv with nested inner k-reduction loop
        const gConv = OnnxGraph.create();
        const bConv = new GraphBuilder(gConv, "cv");
        const cx = bConv.createTensor("x", DataType.FLOAT, [1, 2, 4, 4], "input");
        const cw = bConv.createConstant(
            "w",
            makeTensorProto(DataType.FLOAT, [3, 2, 3, 3], new Array(3 * 2 * 3 * 3).fill(0.1)),
        );
        const [cy] = bConv.createOp("Conv", [cx, cw], { kernel_shape: [3, 3] }, [
            { type: DataType.FLOAT, shape: [1, 3, 2, 2] },
        ]);
        gConv
            .getTensorNodes()
            .toArray()
            .find((t) => t.id === cy.id)
            ?.setType("output");

        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
        }).apply(gConv);

        const outerConvLoop = gConv
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const outerMeta = getLoopSemanticMeta(outerConvLoop);
        expect(outerMeta).toBeDefined();
        expect(outerMeta!.tripCount).toBe(12);

        const innerConvLoop = outerConvLoop.regions[0]
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const innerMeta = getLoopSemanticMeta(innerConvLoop);
        expect(innerMeta).toBeDefined();
        expect(innerMeta!.tripCount).toBe(18);
        expect(innerMeta!.axes.every((a) => a.kind === "reduction")).toBe(true);
        expect(
            innerMeta!.carries.some(
                (c) => c.role === "scalar_reduction" && c.reductionKind === "add",
            ),
        ).toBe(true);
        expect(innerMeta!.aguPointers.length).toBeGreaterThanOrEqual(2);
    });

    it("preserves and updates LoopSemanticMeta across LoopTilingPass and Schedule.vectorize", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "tile_meta");
        const a = b.createTensor("a", DataType.FLOAT, [32], "input");
        const c = b.createTensor("c", DataType.FLOAT, [32], "input");
        const [y] = b.createOp("Add", [a, c], {}, [{ type: DataType.FLOAT, shape: [32] }]);
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === y.id)
            ?.setType("output");

        const schedule = new Schedule().split("Add", 8).vectorize("Add", 4);
        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
            schedule,
        }).apply(g);

        const outerLoop = g
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const outerMeta = getLoopSemanticMeta(outerLoop);
        expect(outerMeta?.tileSize).toBe(8);
        expect(outerMeta?.vectorWidth).toBe(4);

        const innerLoop = outerLoop.regions[0]
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const innerMeta = getLoopSemanticMeta(innerLoop);
        expect(innerMeta?.tileSize).toBe(8);
        expect(innerMeta?.vectorWidth).toBe(4);
    });

    it("specializes symbolic and dynamic shapes via SpecializeShapesPass, folds dynamic Shape math, and matches ORT", async () => {
        ort.env.wasm.numThreads = 1;
        const wData = Float32Array.from({ length: 2 * 2 * 3 * 3 }, (_, i) => ((i % 7) - 3) * 0.25);

        const buildDynamicConv = (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "sp");
            const x = b.createTensor("x", DataType.FLOAT, ["batch", 2, -1, -1], "input");
            const w = b.createConstant(
                "w",
                makeTensorProto(DataType.FLOAT, [2, 2, 3, 3], Array.from(wData)),
            );
            const [y] = b.createOp(
                "Conv",
                [x, w],
                { auto_pad: "SAME_UPPER", strides: [2, 2], kernel_shape: [3, 3] },
                [{ type: DataType.FLOAT, shape: ["batch", 2, -1, -1] }],
            );
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === y.id)
                ?.setType("output");
            return g;
        };

        const gRef = buildDynamicConv();
        const gSpec = buildDynamicConv();

        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
            specializeShapes: {
                inputShapes: { sp_x: [1, 2, 5, 5] },
            },
        }).apply(gSpec);

        // Specialization collapses all dynamic Shape/Div boilerplate into purely static Loops!
        const topOps = gSpec.getOperationNodes().toArray();
        expect(topOps.some((o) => o.type === "Shape")).toBe(false);
        const convLoops = topOps.filter((o) => o.type === "Loop");
        expect(convLoops.length).toBeGreaterThanOrEqual(1);
        for (const l of convLoops) {
            const meta = getLoopSemanticMeta(l);
            expect(meta).toBeDefined();
            expect(typeof meta!.tripCount).toBe("number");
        }

        // Verify numerical equivalence against unspecialized original Conv in ORT
        const feedX = new ort.Tensor(
            "float32",
            Float32Array.from({ length: 1 * 2 * 5 * 5 }, (_, i) => (i - 20) * 0.1),
            [1, 2, 5, 5],
        );
        const sRef = await ort.InferenceSession.create(await exportGraphToOnnxBuffer(gRef), {
            executionProviders: ["wasm"],
            intraOpNumThreads: 1,
        });
        const sSpec = await ort.InferenceSession.create(await exportGraphToOnnxBuffer(gSpec), {
            executionProviders: ["wasm"],
            intraOpNumThreads: 1,
        });
        try {
            const outRef = await sRef.run({ sp_x: feedX });
            const outSpec = await sSpec.run({ sp_x: feedX });
            const name = sRef.outputNames[0];
            expect(outSpec[name].dims).toEqual([1, 2, 3, 3]);
            expect(outSpec[name].dims).toEqual(outRef[name].dims);
            const da = outSpec[name].data as Float32Array;
            const db = outRef[name].data as Float32Array;
            for (let i = 0; i < da.length; i++) {
                expect(Math.abs(da[i] - db[i])).toBeLessThan(1e-4);
            }
        } finally {
            await sRef.release();
            await sSpec.release();
        }
    });

    it("supports dimOverrides, defaultDim, and validates invalid specialization options", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "sym");
        const x = b.createTensor("x", DataType.FLOAT, ["batch", "seq", -1], "input");
        const [y] = b.createOp("Relu", [x], {}, [
            { type: DataType.FLOAT, shape: ["batch", "seq", -1] },
        ]);
        g.getTensorNodes()
            .toArray()
            .find((t) => t.id === y.id)
            ?.setType("output");

        const pass = new SpecializeShapesPass({
            dimOverrides: { batch: 1, seq: 16 },
            defaultDim: 8,
        });
        expect(pass.run(g)).toBe(true);
        // Second run is a no-op
        expect(pass.run(g)).toBe(false);

        const inNode = g.getInputTensorNodes().toArray()[0];
        const outNode = g.getOutputTensorNodes().toArray()[0];
        expect(inNode.shape).toEqual([1, 16, 8]);
        expect(outNode.shape).toEqual([1, 16, 8]);

        expect(() => new SpecializeShapesPass({ defaultDim: 0 })).toThrow(/positive integer/i);
        expect(() => new SpecializeShapesPass({ dimOverrides: { batch: -2 } })).toThrow(
            /positive integer/i,
        );
        expect(() =>
            new SpecializeShapesPass({ inputShapes: { [inNode.id]: [1, 16] } }).run(g),
        ).toThrow(/rank mismatch/i);
    });
});
