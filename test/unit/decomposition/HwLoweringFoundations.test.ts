import { describe, expect, it } from "vitest";
import * as ort from "onnxruntime-web";
import {
    BUILTIN_TARGET_PROFILES,
    DataType,
    GraphBuilder,
    IndexingMode,
    LayoutLegalizationPass,
    MatrixTileLoweringPass,
    OnnxGraph,
    OnnxGraphTransformer,
    Schedule,
    SpecializeShapesPass,
    VectorLoopLoweringPass,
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

async function assertOrtGraphsMatch(
    gRef: OnnxGraph.Class,
    gTest: OnnxGraph.Class,
    feeds: Record<string, ort.Tensor>,
    tol = 1e-4,
): Promise<void> {
    ort.env.wasm.numThreads = 1;
    const sRef = await ort.InferenceSession.create(await exportGraphToOnnxBuffer(gRef), {
        executionProviders: ["wasm"],
        intraOpNumThreads: 1,
    });
    const sTest = await ort.InferenceSession.create(await exportGraphToOnnxBuffer(gTest), {
        executionProviders: ["wasm"],
        intraOpNumThreads: 1,
    });
    try {
        const outRef = await sRef.run(feeds);
        const outTest = await sTest.run(feeds);
        for (const name of sRef.outputNames) {
            expect(outTest[name].dims).toEqual(outRef[name].dims);
            const da = outTest[name].data as Float32Array;
            const db = outRef[name].data as Float32Array;
            expect(da.length).toBe(db.length);
            for (let i = 0; i < da.length; i++) {
                expect(Math.abs(da[i] - db[i])).toBeLessThan(tol);
            }
        }
    } finally {
        await sRef.release();
        await sTest.release();
    }
}

describe("HW Lowering Foundations (#3 Vector/Matrix Tile Lowering & #4 NHWC Layout Legalization)", () => {
    initializeSchemaRegistry();

    it("lowers fused elementwise chains (with non-multiple tail & trailing broadcast) into [V] vector Loops matching ORT", async () => {
        // Case A: Non-multiple tail [3, 5] = 15 elems with V = 4 (padTail = 1)
        const buildTailGraph = (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "vt");
            const x = b.createTensor("x", DataType.FLOAT, [3, 5], "input");
            const y = b.createTensor("y", DataType.FLOAT, [3, 5], "input");
            const [s] = b.createOp("Add", [x, y], {}, [{ type: DataType.FLOAT, shape: [3, 5] }]);
            const [r] = b.createOp("Relu", [s], {}, [{ type: DataType.FLOAT, shape: [3, 5] }]);
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === r.id)
                ?.setType("output");
            return g;
        };

        const gTailRef = buildTailGraph();
        const gTailVec = buildTailGraph();
        expect(new VectorLoopLoweringPass({ vectorWidth: 4 }).run(gTailVec)).toBe(true);

        const vecLoops = gTailVec
            .getOperationNodes()
            .toArray()
            .filter((o) => o.type === "Loop");
        expect(vecLoops.length).toBe(1);
        const meta = getLoopSemanticMeta(vecLoops[0]);
        expect(meta?.granularity).toBe("vector");
        expect(meta?.vectorWidth).toBe(4);
        expect(meta?.tripCount).toBe(4);
        expect(meta?.sourceOpTypes).toContain("Add");
        expect(meta?.sourceOpTypes).toContain("Relu");
        const innerAdd = vecLoops[0].regions[0]
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Add");
        expect(innerAdd?.getOutputs()[0].shape).toEqual([4]);

        await assertOrtGraphsMatch(gTailRef, gTailVec, {
            vt_x: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 15 }, (_, i) => i - 7),
                [3, 5],
            ),
            vt_y: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 15 }, (_, i) => (i % 4) - 1.5),
                [3, 5],
            ),
        });

        // Case B: Trailing contiguous broadcast [8] into NHWC [2, 3, 8] with V = 4
        const buildTrailGraph = (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "vtr");
            const x = b.createTensor("x", DataType.FLOAT, [2, 3, 8], "input");
            const bias = b.createTensor("bias", DataType.FLOAT, [8], "input");
            const [s] = b.createOp("Add", [x, bias], {}, [
                { type: DataType.FLOAT, shape: [2, 3, 8] },
            ]);
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === s.id)
                ?.setType("output");
            return g;
        };

        const gTrailRef = buildTrailGraph();
        const gTrailVec = buildTrailGraph();
        expect(new VectorLoopLoweringPass({ vectorWidth: 4 }).run(gTrailVec)).toBe(true);
        const trailLoop = gTrailVec
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        expect(getLoopSemanticMeta(trailLoop)?.granularity).toBe("vector");
        expect(getLoopSemanticMeta(trailLoop)?.tripCount).toBe(12);

        await assertOrtGraphsMatch(gTrailRef, gTrailVec, {
            vtr_x: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 48 }, (_, i) => (i - 20) * 0.2),
                [2, 3, 8],
            ),
            vtr_bias: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 8 }, (_, i) => i * 0.5 - 1.0),
                [8],
            ),
        });

        expect(() => new VectorLoopLoweringPass({ vectorWidth: 1 })).toThrow(/integer > 1/i);
    });

    it("lowers 2D and batched MatMul into [Tm, Tn, Tk] tile Loops with intact micro-kernel matching ORT", async () => {
        // Case A: 2D non-multiple [5, 7] x [7, 6] with tile [4, 4, 4]
        const buildMatMul = (
            aShape: number[],
            bShape: number[],
            outShape: number[],
        ): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mm");
            const a = b.createTensor("a", DataType.FLOAT, aShape, "input");
            const w = b.createTensor("w", DataType.FLOAT, bShape, "input");
            const [y] = b.createOp("MatMul", [a, w], {}, [
                { type: DataType.FLOAT, shape: outShape },
            ]);
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === y.id)
                ?.setType("output");
            return g;
        };

        const g2Ref = buildMatMul([5, 7], [7, 6], [5, 6]);
        const g2Tile = buildMatMul([5, 7], [7, 6], [5, 6]);
        expect(new MatrixTileLoweringPass({ matrixTile: [4, 4, 4] }).run(g2Tile)).toBe(true);

        const outerLoop = g2Tile
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const outerMeta = getLoopSemanticMeta(outerLoop);
        expect(outerMeta?.granularity).toBe("tile");
        expect(outerMeta?.tripCount).toBe(4); // ceil(5/4)=2 * ceil(6/4)=2
        expect(outerLoop.getMetadata("tiledMatrixLoop")).toBe(true);

        const innerLoop = outerLoop.regions[0]
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;
        const innerMeta = getLoopSemanticMeta(innerLoop);
        expect(innerMeta?.granularity).toBe("tile");
        expect(innerMeta?.tripCount).toBe(2); // ceil(7/4)=2
        expect(innerMeta?.axes.every((a) => a.kind === "reduction")).toBe(true);

        const microKernel = innerLoop.regions[0]
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "MatMul")!;
        expect(microKernel.getMetadata("tiledMatrixKernel")).toBe(true);
        expect(microKernel.getOutputs()[0].shape).toEqual([4, 4]);

        await assertOrtGraphsMatch(g2Ref, g2Tile, {
            mm_a: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 35 }, (_, i) => (i - 15) * 0.1),
                [5, 7],
            ),
            mm_w: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 42 }, (_, i) => ((i % 9) - 4) * 0.2),
                [7, 6],
            ),
        });

        // Case B: 3D weight-broadcast [2, 5, 7] x [7, 6]
        const g3Ref = buildMatMul([2, 5, 7], [7, 6], [2, 5, 6]);
        const g3Tile = buildMatMul([2, 5, 7], [7, 6], [2, 5, 6]);
        expect(new MatrixTileLoweringPass({ matrixTile: [4, 4, 4] }).run(g3Tile)).toBe(true);

        await assertOrtGraphsMatch(g3Ref, g3Tile, {
            mm_a: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 70 }, (_, i) => (i - 30) * 0.08),
                [2, 5, 7],
            ),
            mm_w: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 42 }, (_, i) => ((i % 7) - 3) * 0.15),
                [7, 6],
            ),
        });

        expect(() => new MatrixTileLoweringPass({ matrixTile: [4, 0, 4] })).toThrow(
            /positive integers/i,
        );
    });

    it("legalizes 1x1 Conv -> Relu -> Add -> 1x1 Conv -> GlobalAveragePool into NHWC, cancels internal transposes, and matches ORT", async () => {
        const w1Data = Float32Array.from({ length: 8 * 4 }, (_, i) => ((i % 7) - 3) * 0.15);
        const b1Data = Float32Array.from({ length: 8 }, (_, i) => i * 0.05 - 0.1);
        const shiftData = Float32Array.from({ length: 8 }, (_, i) => (i % 3) * 0.1);
        const w2Data = Float32Array.from({ length: 4 * 8 }, (_, i) => ((i % 5) - 2) * 0.2);

        const buildNchwBlock = (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "nhwc");
            const x = b.createTensor("x", DataType.FLOAT, [1, 4, 3, 3], "input");
            const w1 = b.createConstant(
                "w1",
                makeTensorProto(DataType.FLOAT, [8, 4, 1, 1], Array.from(w1Data)),
            );
            const b1 = b.createConstant(
                "b1",
                makeTensorProto(DataType.FLOAT, [8], Array.from(b1Data)),
            );
            const shift = b.createConstant(
                "shift",
                makeTensorProto(DataType.FLOAT, [1, 8, 1, 1], Array.from(shiftData)),
            );
            const w2 = b.createConstant(
                "w2",
                makeTensorProto(DataType.FLOAT, [4, 8, 1, 1], Array.from(w2Data)),
            );

            const [c1] = b.createOp("Conv", [x, w1, b1], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: [1, 8, 3, 3] },
            ]);
            const [r1] = b.createOp("Relu", [c1], {}, [
                { type: DataType.FLOAT, shape: [1, 8, 3, 3] },
            ]);
            const [a1] = b.createOp("Add", [r1, shift], {}, [
                { type: DataType.FLOAT, shape: [1, 8, 3, 3] },
            ]);
            const [c2] = b.createOp("Conv", [a1, w2], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: [1, 4, 3, 3] },
            ]);
            const [gap] = b.createOp("GlobalAveragePool", [c2], {}, [
                { type: DataType.FLOAT, shape: [1, 4, 1, 1] },
            ]);
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === gap.id)
                ?.setType("output");
            return g;
        };

        const gRef = buildNchwBlock();
        const gNhwc = buildNchwBlock();
        expect(new LayoutLegalizationPass({ targetLayout: "NHWC" }).run(gNhwc)).toBe(true);

        const ops = gNhwc.getOperationNodes().toArray();
        // Both 1x1 Convs became NHWC MatMuls, GlobalAveragePool became NHWC ReduceMean
        expect(ops.filter((o) => o.type === "Conv").length).toBe(0);
        const nhwcMatMuls = ops.filter(
            (o) => o.type === "MatMul" && o.getMetadata("dataLayout") === "NHWC",
        );
        expect(nhwcMatMuls.length).toBe(2);
        const nhwcRelu = ops.find(
            (o) => o.type === "Relu" && o.getMetadata("dataLayout") === "NHWC",
        );
        expect(nhwcRelu).toBeDefined();
        const nhwcReduce = ops.find(
            (o) => o.type === "ReduceMean" && o.getMetadata("dataLayout") === "NHWC",
        );
        expect(nhwcReduce).toBeDefined();

        // Internal [0,3,1,2] <-> [0,2,3,1] transposes between Conv1 -> Relu -> Add -> Conv2 -> GAP were cancelled
        const layoutTransposes = ops.filter((o) => {
            if (o.type !== "Transpose") return false;
            const perm = o.attributes["perm"] as { value?: number[] } | number[] | undefined;
            const vals = Array.isArray(perm) ? perm : perm?.value;
            return (
                vals !== undefined &&
                vals.length === 4 &&
                (vals.join(",") === "0,2,3,1" || vals.join(",") === "0,3,1,2")
            );
        });
        // Only entry NCHW->NHWC, channel-broadcast constant transpose, and final NHWC->NCHW remain (<= 3)
        expect(layoutTransposes.length).toBeLessThanOrEqual(3);

        await assertOrtGraphsMatch(gRef, gNhwc, {
            nhwc_x: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 1 * 4 * 3 * 3 }, (_, i) => (i - 16) * 0.15),
                [1, 4, 3, 3],
            ),
        });
    });

    it("combines SpecializeShapes + NHWC LayoutLegalization + MatrixTile + VectorLoop end-to-end and matches ORT", async () => {
        const w1Data = Float32Array.from({ length: 8 * 8 }, (_, i) => ((i % 7) - 3) * 0.12);
        const b1Data = Float32Array.from({ length: 8 }, (_, i) => (i - 3) * 0.05);
        const w2Data = Float32Array.from({ length: 8 * 8 }, (_, i) => ((i % 5) - 2) * 0.14);

        const buildResidualBlock = (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "e2e");
            const x = b.createTensor("x", DataType.FLOAT, ["batch", 8, -1, -1], "input");
            const w1 = b.createConstant(
                "w1",
                makeTensorProto(DataType.FLOAT, [8, 8, 1, 1], Array.from(w1Data)),
            );
            const b1 = b.createConstant(
                "b1",
                makeTensorProto(DataType.FLOAT, [8], Array.from(b1Data)),
            );
            const w2 = b.createConstant(
                "w2",
                makeTensorProto(DataType.FLOAT, [8, 8, 1, 1], Array.from(w2Data)),
            );

            const [c1] = b.createOp("Conv", [x, w1, b1], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [r1] = b.createOp("Relu", [c1], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [c2] = b.createOp("Conv", [r1, w2], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [res] = b.createOp("Add", [c2, x], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            g.getTensorNodes()
                .toArray()
                .find((t) => t.id === res.id)
                ?.setType("output");
            return g;
        };

        const gRef = buildResidualBlock();
        const gCompiled = buildResidualBlock();

        new OnnxGraphTransformer({
            targetProfile: BUILTIN_TARGET_PROFILES["scalar-cgra"],
            specializeShapes: { inputShapes: { e2e_x: [1, 8, 3, 3] } },
            preferredLayout: "NHWC",
            matrixTile: [4, 4, 4],
            vectorWidth: 4,
        }).apply(gCompiled);

        const topOps = gCompiled.getOperationNodes().toArray();
        expect(topOps.some((o) => o.type === "Shape")).toBe(false);

        const allLoops = topOps.filter((o) => o.type === "Loop");
        const tileLoops = allLoops.filter((l) => getLoopSemanticMeta(l)?.granularity === "tile");
        const vecLoops = allLoops.filter((l) => getLoopSemanticMeta(l)?.granularity === "vector");
        expect(tileLoops.length).toBe(2); // Both 1x1 Convs lowered to [4,4,4] matrix tile loops!
        expect(vecLoops.length).toBeGreaterThanOrEqual(2); // Bias+Relu fused vector loop + residual Add vector loop!

        // Ensure [4,4] matrix micro-kernels survived LoopLoweringPass & PostLoopLoweringPass intact
        for (const tl of tileLoops) {
            const inner = tl.regions[0]
                .getOperationNodes()
                .toArray()
                .find((o) => o.type === "Loop")!;
            const mm = inner.regions[0]
                .getOperationNodes()
                .toArray()
                .find((o) => o.type === "MatMul")!;
            expect(mm.getOutputs()[0].shape).toEqual([4, 4]);
        }

        await assertOrtGraphsMatch(gRef, gCompiled, {
            e2e_x: new ort.Tensor(
                "float32",
                Float32Array.from({ length: 1 * 8 * 3 * 3 }, (_, i) => (i - 30) * 0.1),
                [1, 8, 3, 3],
            ),
        });
    });
});
