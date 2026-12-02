import { describe, expect, it } from "vitest";
import Graph from "@specs-feup/flow/graph/Graph";
import {
    CgraDotFormatter,
    DataType,
    GraphBuilder,
    IndexingMode,
    LayoutLegalizationPass,
    MatrixTileLoweringPass,
    OnnxDotFormatter,
    OnnxEdge,
    OnnxGraph,
    OperationNode,
    PartitionedGraph,
    TensorNode,
    VectorLoopLoweringPass,
    bool,
    floatVec,
    initializeSchemaRegistry,
    int32Vec,
    makeTensorProto,
    scalarFloat,
} from "../../../src/api.js";

describe("DOT Formatters, PartitionedGraph & HW-Lowering Pass Edge Cases", () => {
    initializeSchemaRegistry();

    it("covers CgraDotFormatter ops (Add, Mul, ReduceSum, Where, Greater, Unsqueeze, Concat) and validation errors", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "cgra");
        const x = b.createTensor("x", DataType.FLOAT, [4], "input");
        const y = b.createTensor("y", DataType.FLOAT, [4], "input");
        const zZero = b.createConstant("z0", int32Vec([0, 0, 0, 0]));
        const [a] = b.createOp("Add", [x, y], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [m] = b.createOp("Mul", [a, y], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [gt] = b.createOp("Greater", [m, zZero], {}, [{ type: DataType.BOOL, shape: [4] }]);
        const [w] = b.createOp("Where", [gt, m, x], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [rs] = b.createOp("ReduceSum", [w], {}, [{ type: DataType.FLOAT, shape: [1] }]);
        const [u] = b.createOp("Unsqueeze", [rs], {}, [{ type: DataType.FLOAT, shape: [1] }]);
        const [c] = b.createOp("Concat", [u, rs], { axis: 0 }, [
            { type: DataType.FLOAT, shape: [2] },
        ]);
        if (c.is(TensorNode)) c.as(TensorNode).setType("output");

        const dot = g.toString(new CgraDotFormatter());
        expect(dot).toContain("type=add");
        expect(dot).toContain("type=mul");
        expect(dot).toContain("feedback=1");
        expect(dot).toContain('type=">0"');
        expect(dot).toContain("type=mux");
        expect(dot).toContain("type=concat");

        // Error branches: 2D tensor, Greater non-zero RHS, Greater wrong input count, If node, unsupported op
        const g2d = OnnxGraph.create();
        g2d.addNode("t2d").init(new TensorNode.Builder(DataType.FLOAT, [2, 2], "input"));
        expect(() => g2d.toString(new CgraDotFormatter())).toThrow(/only 1D tensors/i);

        const gBadGt = OnnxGraph.create();
        const bgt = new GraphBuilder(gBadGt, "gt");
        bgt.createOp("Greater", [
            bgt.createTensor("a", DataType.FLOAT, [2], "input"),
            bgt.createConstant("nz", int32Vec([1, 0])),
        ]);
        expect(() => gBadGt.toString(new CgraDotFormatter())).toThrow(/zero constant vector/i);

        const gGt1 = OnnxGraph.create();
        const bgt1 = new GraphBuilder(gGt1, "gt1");
        bgt1.createOp("Greater", [bgt1.createTensor("a", DataType.FLOAT, [2], "input")]);
        expect(() => gGt1.toString(new CgraDotFormatter())).toThrow(/two inputs/i);

        const gIf = OnnxGraph.create();
        gIf.addNode("if0").init(new OperationNode.Builder("If", []));
        expect(() => gIf.toString(new CgraDotFormatter())).toThrow(/not implemented/i);

        const gUnsup = OnnxGraph.create();
        gUnsup.addNode("div0").init(new OperationNode.Builder("Div", []));
        expect(() => gUnsup.toString(new CgraDotFormatter())).toThrow(/not supported/i);
    });

    it("covers OnnxDotFormatter If clusters, showCarryBackEdges, DataMovement/ControlFlow/index nodes", () => {
        const g = OnnxGraph.create();
        const b = new GraphBuilder(g, "od");
        const cond = b.createConstant("cond", bool(true));
        const x = b.createTensor("x", DataType.FLOAT, [2, 2], "input");
        const idx = g
            .addNode("idx_n")
            .init(new TensorNode.Builder(DataType.INT64, [], "index"))
            .as(TensorNode);
        const [gath] = b.createOp("Gather", [x, idx], { axis: 0 }, [
            { type: DataType.FLOAT, shape: [2] },
        ]);
        const bigConst = b.createConstant("big", floatVec([1, 2, 3, 4, 5, 6, 7, 8]));
        b.createOp("Add", [gath, bigConst]);

        // Build If node with then_branch (op + output) and else_branch (output-only)
        const thenG = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const tb = new GraphBuilder(thenG, "th");
        const tc = tb.createConstant("c", scalarFloat(1));
        const [ty] = tb.createOp("Identity", [tc], {}, [{ type: DataType.FLOAT, shape: [] }]);
        if (ty.is(TensorNode)) ty.as(TensorNode).setType("output");

        const elseG = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        elseG.addNode("el_out").init(new TensorNode.Builder(DataType.FLOAT, [], "output"));

        const ifOut = g
            .addNode("if_out")
            .init(new TensorNode.Builder(DataType.FLOAT, [], "output"))
            .as(TensorNode);
        const ifOp = g
            .addNode("if_node")
            .init(new OperationNode.Builder("If", [cond], {}, [thenG, elseG]))
            .as(OperationNode);
        g.addEdge(cond, ifOp).init(new OnnxEdge.Builder(DataType.BOOL, []));
        g.addEdge(ifOp, ifOut).init(new OnnxEdge.Builder(DataType.FLOAT, []));

        const dot = g.toString(new OnnxDotFormatter({ showCarryBackEdges: true }));
        expect(dot).toContain("cluster_");
        expect(dot).toContain("Gather");
        expect(dot).toContain("idx_n");
    });

    it("covers PartitionedGraph error branches, accessors, self-loops, and cycle detection", () => {
        const gA = OnnxGraph.create();
        const gB = OnnxGraph.create();

        // Empty PartitionedGraph errors
        const empty = new PartitionedGraph([]);
        expect(() => empty.head).toThrow(/empty/i);
        expect(() => empty.tail).toThrow(/fewer than 2/i);

        // Duplicate partition ID error
        expect(
            () =>
                new PartitionedGraph([
                    { id: "p0", graph: gA, inputs: [], outputs: [] },
                    { id: "p0", graph: gB, inputs: [], outputs: [] },
                ]),
        ).toThrow(/Duplicate partition id/i);

        // Non-head/tail named partitions + self-loop connection + accessors
        const pg = new PartitionedGraph(
            [
                { id: "p0", graph: gA, inputs: ["x"], outputs: ["m"] },
                { id: "p1", graph: gB, inputs: ["m"], outputs: ["y"] },
            ],
            [
                { fromPartition: "p0", toPartition: "p0", tensorId: "self" },
                { fromPartition: "p0", toPartition: "p1", tensorId: "m" },
            ],
        );
        expect(pg.head).toBe(gA);
        expect(pg.tail).toBe(gB);
        expect(pg.getGraph("p0")).toBe(gA);
        expect(pg.getGraph("missing")).toBeUndefined();
        expect(pg.getGraphs()).toEqual([gA, gB]);
        expect(pg.getPartitionIds()).toEqual(["p0", "p1"]);
        expect(pg.getBoundaryTensors("p0")).toHaveLength(2);
        expect(pg.getExecutionOrder().map((p) => p.id)).toEqual(["p0", "p1"]);

        // Cyclic dependency error
        const cyclic = new PartitionedGraph(
            [
                { id: "a", graph: gA, inputs: [], outputs: [] },
                { id: "b", graph: gB, inputs: [], outputs: [] },
            ],
            [
                { fromPartition: "a", toPartition: "b", tensorId: "t1" },
                { fromPartition: "b", toPartition: "a", tensorId: "t2" },
            ],
        );
        expect(() => cyclic.getExecutionOrder()).toThrow(/Cyclic dependency/i);
    });

    it("covers edge branches in LayoutLegalizationPass, MatrixTileLoweringPass, and VectorLoopLoweringPass", () => {
        // 1. LayoutLegalizationPass: NCHW no-op, Concat sinking with negative axis, and Conv skip guards
        const gNchw = OnnxGraph.create();
        expect(new LayoutLegalizationPass({ targetLayout: "NCHW" }).run(gNchw)).toBe(false);

        const gCat = OnnxGraph.create();
        const bc = new GraphBuilder(gCat, "lc");
        const x = bc.createTensor("x", DataType.FLOAT, [1, 4, 2, 2], "input");
        const w = bc.createConstant(
            "w",
            makeTensorProto(DataType.FLOAT, [4, 4, 1, 1], new Array(16).fill(0.1)),
        );
        const w3 = bc.createConstant(
            "w3",
            makeTensorProto(DataType.FLOAT, [4, 4, 3, 3], new Array(144).fill(0.1)),
        );
        const [c1] = bc.createOp("Conv", [x, w], { kernel_shape: [1, 1] }, [
            { type: DataType.FLOAT, shape: [1, 4, 2, 2] },
        ]);
        const [c2] = bc.createOp("Conv", [x, w], { kernel_shape: [1, 1] }, [
            { type: DataType.FLOAT, shape: [1, 4, 2, 2] },
        ]);
        const [cat] = bc.createOp("Concat", [c1, c2], { axis: -3 }, [
            { type: DataType.FLOAT, shape: [1, 8, 2, 2] },
        ]);
        // Non-1x1 / grouped / strided / padded Convs should be skipped safely
        bc.createOp("Conv", [x, w3], { kernel_shape: [3, 3] }, [
            { type: DataType.FLOAT, shape: [1, 4, 1, 1] },
        ]);
        bc.createOp("Conv", [x, w], { kernel_shape: [1, 1], group: 2 }, [
            { type: DataType.FLOAT, shape: [1, 4, 2, 2] },
        ]);
        bc.createOp("Conv", [x, w], { kernel_shape: [1, 1], strides: [2, 2] }, [
            { type: DataType.FLOAT, shape: [1, 4, 1, 1] },
        ]);
        bc.createOp("Conv", [x, w], { kernel_shape: [1, 1], pads: [1, 1, 1, 1] }, [
            { type: DataType.FLOAT, shape: [1, 4, 4, 4] },
        ]);
        if (cat.is(TensorNode)) cat.as(TensorNode).setType("output");
        expect(new LayoutLegalizationPass({ targetLayout: "NHWC" }).run(gCat)).toBe(true);
        const catOp = gCat
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Concat")!;
        expect(catOp.getMetadata("dataLayout")).toBe("NHWC");

        // 2. MatrixTileLoweringPass: equal-batch 3D + Radix indexing + dynamic skip
        const gMt = OnnxGraph.create();
        const bm = new GraphBuilder(gMt, "mt");
        const ma = bm.createTensor("a", DataType.FLOAT, [2, 4, 4], "input");
        const mb = bm.createTensor("b", DataType.FLOAT, [2, 4, 4], "input");
        const [my] = bm.createOp("MatMul", [ma, mb], {}, [
            { type: DataType.FLOAT, shape: [2, 4, 4] },
        ]);
        const md = bm.createTensor("d", DataType.FLOAT, [-1, 4], "input");
        bm.createOp("MatMul", [md, bm.createTensor("w", DataType.FLOAT, [4, 4], "input")], {}, [
            { type: DataType.FLOAT, shape: [-1, 4] },
        ]);
        if (my.is(TensorNode)) my.as(TensorNode).setType("output");
        expect(
            new MatrixTileLoweringPass({
                matrixTile: [4, 4, 4],
                indexingMode: IndexingMode.Radix,
            }).run(gMt),
        ).toBe(true);

        // 3. VectorLoopLoweringPass: Radix indexing + Div one-padding tail + scalar input + fuse=false
        const gVl = OnnxGraph.create();
        const bv = new GraphBuilder(gVl, "vl");
        const vx = bv.createTensor("x", DataType.FLOAT, [3, 5], "input");
        const vy = bv.createTensor("y", DataType.FLOAT, [3, 5], "input");
        const vs = bv.createConstant("s", scalarFloat(2));
        const [vd] = bv.createOp("Div", [vx, vy], {}, [{ type: DataType.FLOAT, shape: [3, 5] }]);
        const [vm] = bv.createOp("Mul", [vd, vs], {}, [{ type: DataType.FLOAT, shape: [3, 5] }]);
        const vTrX = bv.createTensor("tx", DataType.FLOAT, [2, 8], "input");
        const vTrB = bv.createTensor("tb", DataType.FLOAT, [8], "input");
        bv.createOp("Add", [vTrX, vTrB], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
        if (vm.is(TensorNode)) vm.as(TensorNode).setType("output");
        expect(
            new VectorLoopLoweringPass({
                vectorWidth: 4,
                fuse: false,
                indexingMode: IndexingMode.Radix,
            }).run(gVl),
        ).toBe(true);
    });
});
