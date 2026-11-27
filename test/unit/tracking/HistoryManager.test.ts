import { describe, it, expect } from "vitest";
import Graph from "@specs-feup/flow/graph/Graph";
import OnnxGraph from "../../../src/onnx/ir/OnnxGraph.js";
import TensorNode from "../../../src/onnx/ir/TensorNode.js";
import OperationNode from "../../../src/onnx/ir/OperationNode.js";
import { GraphBuilder } from "../../../src/onnx/ir/GraphBuilder.js";
import { DataType } from "../../../src/onnx/ir/OnnxTypes.js";
import { TrackedGraphBuilder } from "../../../src/onnx/transformation/tracking/TrackedGraphBuilder.js";
import { HistoryManager } from "../../../src/onnx/transformation/tracking/HistoryManager.js";
import { getNodeMetadataHistory } from "../../../src/onnx/transformation/tracking/NodeHistory.js";
import { CanonicalizationPass } from "../../../src/onnx/transformation/canonicalization/CanonicalizationPass.js";
import { LoopLoweringPass } from "../../../src/onnx/transformation/loop-lowering/LoopLoweringPass.js";
import { ConvBnFoldingPass } from "../../../src/onnx/transformation/optimization/ConvBnFoldingPass.js";
import { ConstantFoldingPass } from "../../../src/onnx/transformation/optimization/ConstantFoldingPass.js";
import { IndexingMode } from "../../../src/DecompositionOptions.js";
import { makeTensorProto, scalarInt64 } from "../../../src/onnx/utils/index.js";
import { initializeSchemaRegistry } from "../../../src/onnx/schema/index.js";

describe("HistoryManager & TrackedGraphBuilder", () => {
    initializeSchemaRegistry();

    it("records additions and undoes them cleanly to the initial graph state", () => {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const initialInput = graph
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [2, 2], "input"))
            .as(TensorNode);

        const history = new HistoryManager(graph);
        const builder = new TrackedGraphBuilder(graph, "opp_relu_1", "Apply Relu Transformation");

        // Perform operations through TrackedGraphBuilder
        const outputs = builder.createOp("Relu", [initialInput]);
        const patch = builder.commitPatch();
        history.pushPatch(patch);

        expect(graph.getNodes().length).toBe(3); // X, Relu op, Relu output
        expect(graph.hasNode(outputs[0].id)).toBe(true);

        // Undo
        const undone = history.undo();
        expect(undone?.opportunityId).toBe("opp_relu_1");
        expect(graph.hasNode(outputs[0].id)).toBe(false);
        expect(graph.getNodes().length).toBe(1); // Only original X remains

        // Redo
        const redone = history.redo();
        expect(redone?.opportunityId).toBe("opp_relu_1");
        expect(graph.hasNode(outputs[0].id)).toBe(true);
        expect(graph.getNodes().length).toBe(3);
    });

    it("tracks replaceAllUsesWith rewires and restores them on undo", () => {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const inTensor = graph
            .addNode("in1")
            .init(new TensorNode.Builder(DataType.FLOAT, [2, 2], "input"))
            .as(TensorNode);

        const history = new HistoryManager(graph);
        const builder = new TrackedGraphBuilder(
            graph,
            "opp_replace",
            "Replace input with new intermediate",
        );

        // Create an intermediate consumer op
        const [origInter] = builder.createOp("Identity", [inTensor]);
        const consumerOp = graph
            .addNode("consumer")
            .init(new OperationNode.Builder("Relu", [origInter]))
            .as(OperationNode);
        graph.addEdge(origInter, consumerOp);

        // Create alternative node and substitute it
        const [replacement] = builder.createOp("Relu", [inTensor]);
        builder.replaceAllUsesWith(origInter, replacement);

        const patch = builder.commitPatch();
        history.pushPatch(patch);

        // Consumer inputs should point to replacement
        expect(consumerOp.getInputs()?.[0].id).toBe(replacement.id);

        // Revert
        history.undo();
        expect(consumerOp.getInputs()?.[0].id).toBe(origInter.id);
    });

    it("tracks multi-pass per-node history, transitive lineage, derived nodes, and node metadata", () => {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const builder = new GraphBuilder(graph, "lin");
        const x = graph
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [2, 2], "input"))
            .as(TensorNode);
        const [reluOut] = builder.createOp("Relu", [x], {}, [
            { type: DataType.FLOAT, shape: [2, 2] },
        ]);
        if (reluOut.is(TensorNode)) reluOut.as(TensorNode).setType("output");

        const origReluId = graph.getOperationNodes().first()!.id;
        const history = new HistoryManager(graph);

        // Pass 1: Canonicalize Relu -> Greater + Where
        new CanonicalizationPass().run(graph, history);
        const whereOp = graph
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Where")!;
        expect(history.getNodeHistory(whereOp.id)).toHaveLength(1);
        expect(history.getNodeHistory(whereOp.id)[0].passName).toBe("Canonicalization");
        expect(history.getNodeHistory(whereOp.id)[0].recipeName).toBe("LowerRelu");

        // Pass 2: Lower Greater + Where -> Loop
        new LoopLoweringPass({
            coalesce: true,
            fuse: true,
            indexingMode: IndexingMode.Pointer,
        }).run(graph, history);

        const loopOp = graph
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Loop")!;

        // Full transitive lineage on Loop: Relu -> LowerRelu -> LoopLoweringV2
        const lineage = history.getNodeLineage(loopOp.id);
        expect(lineage.map((e) => e.passName)).toEqual(["Canonicalization", "LoopLoweringV2"]);
        expect(lineage[0].recipeName).toBe("LowerRelu");
        expect(lineage[0].sourceOpTypes).toContain("Relu");
        expect(lineage[1].sourceOpTypes).toContain("Where");

        // Node metadata["history"] is populated automatically for Explorer serialization
        expect(getNodeMetadataHistory(loopOp).map((e) => e.passName)).toEqual([
            "Canonicalization",
            "LoopLoweringV2",
        ]);

        // Forward/backward lineage queries
        expect(history.getDerivedNodes(origReluId, true)).toContain(loopOp.id);
        expect(history.getSourceNodes(loopOp.id)).toContain(origReluId);
        expect(Object.keys(history.getNodeHistorySnapshot())).toContain(loopOp.id);
    });

    it("supports dependency-checked selective undo for independent branches and blocks dependent ones", () => {
        const graph = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const x1 = graph
            .addNode("X1")
            .init(new TensorNode.Builder(DataType.FLOAT, [2], "input"))
            .as(TensorNode);
        const x2 = graph
            .addNode("X2")
            .init(new TensorNode.Builder(DataType.FLOAT, [2], "input"))
            .as(TensorNode);

        const history = new HistoryManager(graph);

        // Step 0: Independent branch A (X1 -> Relu)
        const b0 = new TrackedGraphBuilder(graph, "step_a", "Add Relu on X1");
        const [aOut] = b0.createOp("Relu", [x1], {}, [{ type: DataType.FLOAT, shape: [2] }]);
        history.pushPatch(b0.commitPatch({ passName: "TestPass" }));

        // Step 1: Independent branch B (X2 -> Abs)
        const b1 = new TrackedGraphBuilder(graph, "step_b", "Add Abs on X2");
        const [bOut] = b1.createOp("Abs", [x2], {}, [{ type: DataType.FLOAT, shape: [2] }]);
        history.pushPatch(b1.commitPatch({ passName: "TestPass" }));

        // Step 2: Dependent on Step 1 (Abs output -> Neg)
        const b2 = new TrackedGraphBuilder(graph, "step_c", "Add Neg on Abs");
        const [cOut] = b2.createOp("Neg", [bOut], {}, [{ type: DataType.FLOAT, shape: [2] }]);
        history.pushPatch(b2.commitPatch({ passName: "TestPass" }));

        // Step 1 is BLOCKED by Step 2
        const check1 = history.canUndoStep(1);
        expect(check1.canUndo).toBe(false);
        expect(check1.blockingStepIndices).toEqual([2]);
        expect(() => history.undoStep(1)).toThrow(/Cannot selectively undo step 1/);

        // Step 0 is INDEPENDENT of Steps 1 & 2 -> safe selective undo!
        const check0 = history.canUndoStep(0);
        expect(check0.canUndo).toBe(true);
        const undone = history.undoStep(0);
        expect(undone.opportunityId).toBe("step_a");

        // Branch A is gone, while Branch B + C remain intact
        expect(graph.hasNode(aOut.id)).toBe(false);
        expect(graph.hasNode(bOut.id)).toBe(true);
        expect(graph.hasNode(cOut.id)).toBe(true);
        expect(history.getHistory()).toHaveLength(2);
    });

    it("records ConvBnFolding in Conv's per-node history and supports full reversible undo", () => {
        const g = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const b = new GraphBuilder(g, "cbn_hist");
        const x = g
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [1, 1, 3, 3], "input"))
            .as(TensorNode);
        const w = b.createConstant("W", makeTensorProto(DataType.FLOAT, [1, 1, 1, 1], [2]));
        const [convOut] = b.createOp("Conv", [x, w], {}, [
            { type: DataType.FLOAT, shape: [1, 1, 3, 3] },
        ]);
        const convOp = g.getOperationNodes().first()!;
        const origWeightId = w.id;
        const sc = b.createConstant("sc", makeTensorProto(DataType.FLOAT, [1], [1]));
        const bb = b.createConstant("bb", makeTensorProto(DataType.FLOAT, [1], [0]));
        const mn = b.createConstant("mn", makeTensorProto(DataType.FLOAT, [1], [0]));
        const vr = b.createConstant("vr", makeTensorProto(DataType.FLOAT, [1], [1]));
        const [y] = b.createOp("BatchNormalization", [convOut, sc, bb, mn, vr], {}, [
            { type: DataType.FLOAT, shape: [1, 1, 3, 3] },
        ]);
        if (y.is(TensorNode)) y.as(TensorNode).setType("output");

        const history = new HistoryManager(g);
        new ConvBnFoldingPass().run(g, history);

        const convHist = history.getNodeHistory(convOp.id);
        expect(convHist).toHaveLength(1);
        expect(convHist[0].passName).toBe("ConvBnFolding");
        expect(convHist[0].sourceOpTypes).toEqual(["Conv", "BatchNormalization"]);
        expect(getNodeMetadataHistory(convOp)).toHaveLength(1);
        expect(
            g
                .getOperationNodes()
                .toArray()
                .map((o) => o.type),
        ).toEqual(["Conv"]);

        // Undo must cleanly restore BatchNormalization and original Conv weights
        history.undo();
        expect(
            g
                .getOperationNodes()
                .toArray()
                .map((o) => o.type)
                .sort(),
        ).toEqual(["BatchNormalization", "Conv"]);
        expect(g.hasNode(origWeightId)).toBe(true);
        expect(convOp.getInputs()?.map((n) => n.id)).toContain(origWeightId);
    });

    it("supports opt-in trackHistory on optimization passes (defaulting to false)", () => {
        const buildConstAdd = (): OnnxGraph.Class => {
            const g = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
            const b = new GraphBuilder(g, "opt_track");
            const c1 = b.createConstant("c1", scalarInt64(3));
            const c2 = b.createConstant("c2", scalarInt64(4));
            const [sum] = b.createOp("Add", [c1, c2], {}, [{ type: DataType.INT64, shape: [] }]);
            const [out] = b.createOp("Identity", [sum], {}, [{ type: DataType.INT64, shape: [] }]);
            if (out.is(TensorNode)) out.as(TensorNode).setType("output");
            return g;
        };

        // 1. Default (trackHistory = false): folds cleanly without pushing to HistoryManager
        const gUntracked = buildConstAdd();
        const hUntracked = new HistoryManager(gUntracked);
        expect(new ConstantFoldingPass().run(gUntracked, hUntracked)).toBe(true);
        expect(hUntracked.getHistory()).toHaveLength(0);

        // 2. Opt-in (trackHistory = true): records reversible patch & restores Add on undo()
        const gTracked = buildConstAdd();
        const hTracked = new HistoryManager(gTracked);
        expect(new ConstantFoldingPass(4096, true).run(gTracked, hTracked)).toBe(true);
        expect(hTracked.getHistory()).toHaveLength(1);
        expect(
            gTracked
                .getOperationNodes()
                .toArray()
                .map((o) => o.type),
        ).toEqual(["Identity"]);

        hTracked.undo();
        expect(
            gTracked
                .getOperationNodes()
                .toArray()
                .map((o) => o.type)
                .sort(),
        ).toEqual(["Add", "Identity"]);
    });
});
