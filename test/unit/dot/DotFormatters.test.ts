import { describe, it, expect } from "vitest";
import Graph from "@specs-feup/flow/graph/Graph";
import OnnxGraph from "../../../src/onnx/ir/OnnxGraph.js";
import TensorNode from "../../../src/onnx/ir/TensorNode.js";
import OperationNode from "../../../src/onnx/ir/OperationNode.js";
import OnnxEdge from "../../../src/onnx/ir/OnnxEdge.js";
import { GraphBuilder } from "../../../src/onnx/ir/GraphBuilder.js";
import { DataType } from "../../../src/onnx/ir/OnnxTypes.js";
import OnnxDotFormatter from "../../../src/onnx/dot/OnnxDotFormatter.js";
import CgraDotFormatter from "../../../src/onnx/dot/CgraDotFormatter.js";
import OnnxGraphTransformer from "../../../src/onnx/transformation/index.js";
import { Schedule } from "../../../src/onnx/transformation/schedule/Schedule.js";
import { scalarFloat, floatVec } from "../../../src/onnx/utils/TensorData.js";

describe("DOT Formatters (Onnx & CGRA)", () => {
    function createComplexGraph(): OnnxGraph.Class {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const builder = new GraphBuilder(graph);

        const inNode = graph
            .addNode("input_0")
            .init(new TensorNode.Builder(DataType.FLOAT, [1, 4], "input"))
            .as(TensorNode);
        const constNode = builder.createConstant("const_val", scalarFloat(1.5));
        const [addOut] = builder.createOp("Add", [inNode, constNode], { alpha: 1.0 });

        const innerGraph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const innerIn = innerGraph
            .addNode("inner_x")
            .init(new TensorNode.Builder(DataType.FLOAT, [1, 4], "input"))
            .as(TensorNode);
        const innerOut = innerGraph
            .addNode("inner_y")
            .init(new TensorNode.Builder(DataType.FLOAT, [1, 4], "output"))
            .as(TensorNode);
        const innerOp = innerGraph
            .addNode("inner_id")
            .init(new OperationNode.Builder("Identity", [innerIn]))
            .as(OperationNode);
        innerGraph.addEdge(innerIn, innerOp).init(new OnnxEdge.Builder(DataType.FLOAT, [1, 4]));
        innerGraph.addEdge(innerOp, innerOut).init(new OnnxEdge.Builder(DataType.FLOAT, [1, 4]));

        graph
            .addNode("loop_op")
            .init(new OperationNode.Builder("Loop", [addOut], {}, [innerGraph]))
            .as(OperationNode);

        return graph;
    }

    function create1DGraph(): OnnxGraph.Class {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const builder = new GraphBuilder(graph);

        const inNode = graph
            .addNode("input_0")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);
        const constNode = builder.createConstant("const_val", floatVec([1.0, 2.0, 3.0, 4.0]));
        builder.createOp("Add", [inNode, constNode]);

        return graph;
    }

    it("formats graph to DOT using OnnxDotFormatter", () => {
        const graph = createComplexGraph();
        const formatter = new OnnxDotFormatter();
        const dot = graph.toString(formatter);

        expect(typeof dot).toBe("string");
        expect(dot).toContain("digraph");
        expect(dot).toContain("input_0");
        expect(dot).toContain("const_val");
        expect(dot).toContain("Add");
        expect(dot).toContain("subgraph cluster_");
        // Verify styled Loop cluster and recursive styling inside Loop body
        expect(dot).toContain("#FFFBEB");
        expect(dot).toContain("#DBEAFE");
        expect(dot).toContain("#DCFCE7");
    });

    it("propagates custom styling callbacks recursively into nested Loop regions", () => {
        const graph = createComplexGraph();
        const customFormatter = new OnnxDotFormatter("", (node) => ({
            ...OnnxDotFormatter.defaultGetNodeAttrs(node),
            color: "#123456",
        }));
        const dot = graph.toString(customFormatter);
        // Inner loop Identity node must inherit the custom stroke color
        expect(dot).toContain("looploop_op_inner_id");
        expect(dot).toContain("#123456");
    });

    it("wires multi-output Loop ports directly without stub nodes and connects RegionArgument captures", () => {
        const graph = OnnxGraph.create();
        const b = new GraphBuilder(graph, "res");
        const x = b.createTensor("X", DataType.FLOAT, [1, 4, 4], "input");
        const [r1] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
        const [s1] = b.createOp("Sigmoid", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
        const [n1] = b.createOp("Neg", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
        if (s1.is(TensorNode)) s1.as(TensorNode).setType("output");
        if (n1.is(TensorNode)) n1.as(TensorNode).setType("output");

        new OnnxGraphTransformer({
            targetProfile: "vector-dsp",
            fuse: true,
            fuseMultiOutput: true,
        }).apply(graph, false);

        const dotDefault = graph.toString(new OnnxDotFormatter());
        // Must have port-to-port labels, capture edges, and no raw Loop stub edges
        expect(dotDefault).toContain("trip M");
        expect(dotDefault).toContain("init carry[0]");
        expect(dotDefault).toContain("out[0] (carry[0])");
        expect(dotDefault).toContain("out[2] (carry[2])");
        expect(dotDefault).toContain("capture");
        expect(dotDefault).not.toContain("next carry[0]");
        // No standalone undeclared Loop stub node edge (Loop_res_Neg -> ...) or undeclared anchor
        expect(dotDefault).not.toMatch(/^\s*Loop_res_Neg\s*->/m);
        expect(dotDefault).not.toMatch(/\bloopLoop_res_Neg_Loop_res_Neg\b/);

        // Structural invariant: every edge endpoint must reference a declared DOT node (zero ghost stubs)
        const declaredNodes = new Set<string>();
        for (const m of dotDefault.matchAll(/^\s*([A-Za-z0-9_]+)\s+\[/gm)) {
            if (m[1] !== "graph" && m[1] !== "node" && m[1] !== "edge") {
                declaredNodes.add(m[1]);
            }
        }
        for (const m of dotDefault.matchAll(/^\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)\s*\[/gm)) {
            expect(declaredNodes.has(m[1]), `Undeclared edge source stub: ${m[1]}`).toBe(true);
            expect(declaredNodes.has(m[2]), `Undeclared edge target stub: ${m[2]}`).toBe(true);
        }

        // Optional showCarryBackEdges adds dotted feedback edges without affecting default
        const dotWithBackEdges = graph.toString(new OnnxDotFormatter({ showCarryBackEdges: true }));
        expect(dotWithBackEdges).toContain("next cond");
        expect(dotWithBackEdges).toContain("next carry[0]");
        expect(dotWithBackEdges).toContain("style=dotted");
    });

    it("connects cross-subgraph captures across nested Loops (sfu-loops Softmax)", () => {
        const graph = OnnxGraph.create();
        const b = new GraphBuilder(graph, "sm");
        const x = b.createTensor("X", DataType.FLOAT, [2, 8], "input");
        const [y] = b.createOp("Softmax", [x], { axis: -1 }, [
            { type: DataType.FLOAT, shape: [2, 8] },
        ]);
        if (y.is(TensorNode)) y.as(TensorNode).setType("output");

        new OnnxGraphTransformer({
            targetProfile: "vector-dsp",
            schedule: Schedule.preset("sfu-loops"),
        }).apply(graph, false);

        const dot = graph.toString(new OnnxDotFormatter());
        expect(dot).toContain("scan_out[0]");
        expect(dot).toContain("out[0] (scan[0])");
        expect(dot).toContain("capture");
        // No duplicate root graph attrs inside nested clusters
        expect((dot.match(/bgcolor=white/g) ?? []).length).toBe(1);

        // Zero undeclared stub nodes across nested Loops
        const declared = new Set<string>();
        for (const m of dot.matchAll(/^\s*([A-Za-z0-9_]+)\s+\[/gm)) {
            if (m[1] !== "graph" && m[1] !== "node" && m[1] !== "edge") declared.add(m[1]);
        }
        for (const m of dot.matchAll(/^\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)\s*\[/gm)) {
            expect(declared.has(m[1]), `Undeclared nested Loop source stub: ${m[1]}`).toBe(true);
            expect(declared.has(m[2]), `Undeclared nested Loop target stub: ${m[2]}`).toBe(true);
        }
    });

    it("formats graph to DOT using CgraDotFormatter", () => {
        const graph = create1DGraph();
        const formatter = new CgraDotFormatter();
        const dot = graph.toString(formatter);

        expect(typeof dot).toBe("string");
        expect(dot).toContain("digraph");
        expect(dot).toContain("input_0");
        expect(dot).toContain("const_val");
        expect(dot).toContain("Add");
    });
});
