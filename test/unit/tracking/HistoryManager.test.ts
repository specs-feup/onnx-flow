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
import { isDiscoverableGraphPass } from "../../../src/onnx/transformation/GraphPass.js";
import { CanonicalizationPass } from "../../../src/onnx/transformation/canonicalization/CanonicalizationPass.js";
import { LoopLoweringPass } from "../../../src/onnx/transformation/loop-lowering/LoopLoweringPass.js";
import { LoopTilingPass } from "../../../src/onnx/transformation/loop-lowering/LoopTilingPass.js";
import { VectorLoopLoweringPass } from "../../../src/onnx/transformation/loop-lowering/VectorLoopLoweringPass.js";
import { MatrixTileLoweringPass } from "../../../src/onnx/transformation/loop-lowering/MatrixTileLoweringPass.js";
import { ConvBnFoldingPass } from "../../../src/onnx/transformation/optimization/ConvBnFoldingPass.js";
import { ConstantFoldingPass } from "../../../src/onnx/transformation/optimization/ConstantFoldingPass.js";
import { DeadCodeEliminationPass } from "../../../src/onnx/transformation/optimization/DeadCodeEliminationPass.js";
import { IndexingMode } from "../../../src/DecompositionOptions.js";
import type { TargetProfile } from "../../../src/onnx/transformation/TargetProfile.js";
import { bool, makeTensorProto, scalarInt64 } from "../../../src/onnx/utils/index.js";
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

    it("reverts and redoes nested-region patches on the exact child subgraph and detects parent-region conflicts", () => {
        const root = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const rootB = new GraphBuilder(root, "nr_root");

        // Build a Loop whose nested region contains a Relu op
        const body = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        body.addNode("iter").init(new TensorNode.Builder(DataType.INT64, [], "input"));
        const condIn = body
            .addNode("cond_in")
            .init(new TensorNode.Builder(DataType.BOOL, [], "input"))
            .as(TensorNode);
        const vIn = body
            .addNode("v_in")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);
        const bodyB = new GraphBuilder(body, "nr_body");
        const [reluOut] = bodyB.createOp("Relu", [vIn], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        if (reluOut.is(TensorNode)) reluOut.as(TensorNode).setType("output");
        const [condOut] = bodyB.createOp("Identity", [condIn], {}, [
            { type: DataType.BOOL, shape: [] },
        ]);
        if (condOut.is(TensorNode)) condOut.as(TensorNode).setType("output");

        const trip = rootB.createConstant("trip", scalarInt64(2));
        const cond = rootB.createConstant("cond", bool(true));
        const x = root
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);

        const history = new HistoryManager(root);

        // Step 0: Create the Loop node in root (tracked)
        const tbLoop = new TrackedGraphBuilder(root, "add_loop", "Add Loop with nested Relu");
        const [loopOut] = tbLoop.createOp(
            "Loop",
            [trip, cond, x],
            {},
            [{ type: DataType.FLOAT, shape: [4] }],
            [body],
        );
        if (loopOut.is(TensorNode)) loopOut.as(TensorNode).setType("output");
        history.pushPatch(tbLoop.commitPatch({ passName: "TestPass" }));

        // Step 1: Canonicalize Relu inside the nested Loop region
        new CanonicalizationPass(undefined, { recurse: true }).run(root, history);
        expect(history.getHistory()).toHaveLength(2);
        expect(
            body
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Relu"),
        ).toBe(false);
        expect(
            body
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Where"),
        ).toBe(true);

        // Step 0 (creating Loop) must be blocked by Step 1 (mutating inside Loop's region)
        const check0 = history.canUndoStep(0);
        expect(check0.canUndo).toBe(false);
        expect(check0.blockingStepIndices).toEqual([1]);

        // Undo Step 1 -> restores Relu inside `body` (NOT in `root`!)
        history.undo();
        expect(
            body
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Relu"),
        ).toBe(true);
        expect(
            root
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Relu"),
        ).toBe(false);

        // Redo Step 1 -> re-decomposes Relu inside `body`
        history.redo();
        expect(
            body
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Where"),
        ).toBe(true);

        // Cascade undo of Step 0 reverts both Step 1 and Step 0 cleanly
        const cascaded = history.undoStepCascade(0);
        expect(cascaded).toHaveLength(2);
        expect(root.getOperationNodes().toArray()).toHaveLength(0);
        expect(history.getHistory()).toHaveLength(0);
    });

    it("allows selective undo across independent branches sharing a read-only input while blocking shared-consumer WAW", () => {
        // 1. Two independent branches reading the SAME input tensor X
        const gFanout = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const bFan = new GraphBuilder(gFanout, "fan");
        const x = gFanout
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);
        const [y1] = bFan.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [y2] = bFan.createOp("Neg", [x], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        if (y1.is(TensorNode)) y1.as(TensorNode).setType("output");
        if (y2.is(TensorNode)) y2.as(TensorNode).setType("output");

        const histFan = new HistoryManager(gFanout);
        new CanonicalizationPass().run(gFanout, histFan);
        expect(histFan.getHistory()).toHaveLength(2);

        // Step 0 (Relu) and Step 1 (Neg) both read X, so Step 0 MUST be independently undoable!
        const check0 = histFan.canUndoStep(0);
        expect(check0.canUndo).toBe(true);
        expect(check0.blockingStepIndices).toEqual([]);

        histFan.undoStep(0);
        const remainingTypes = gFanout
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(remainingTypes).toContain("Relu");
        expect(remainingTypes).not.toContain("Neg");
        expect(remainingTypes).toContain("Mul");

        // 2. Diamond feeding the SAME downstream Add consumer -> WAW conflict must still block
        const gDiamond = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const bDia = new GraphBuilder(gDiamond, "dia");
        const dx = gDiamond
            .addNode("DX")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);
        const [d1] = bDia.createOp("Relu", [dx], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [d2] = bDia.createOp("Neg", [dx], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [dSum] = bDia.createOp("Add", [d1, d2], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        if (dSum.is(TensorNode)) dSum.as(TensorNode).setType("output");

        const histDia = new HistoryManager(gDiamond);
        new CanonicalizationPass().run(gDiamond, histDia);
        expect(histDia.getHistory()).toHaveLength(2);

        const checkDia0 = histDia.canUndoStep(0);
        expect(checkDia0.canUndo).toBe(false);
        expect(checkDia0.blockingStepIndices).toEqual([1]);
    });

    it("supports getDependentSteps, undoStepCascade, and undoNodeCascade without disturbing unrelated branches", () => {
        const g = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const b = new GraphBuilder(g, "casc");
        const x = g
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [4], "input"))
            .as(TensorNode);
        const [yA] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [yB] = b.createOp("Neg", [x], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        if (yA.is(TensorNode)) yA.as(TensorNode).setType("output");
        if (yB.is(TensorNode)) yB.as(TensorNode).setType("output");

        const reluId = g
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "Relu")!.id;

        const history = new HistoryManager(g);
        // Step 0: Canonicalize Relu -> Greater + Where; Step 1: Canonicalize Neg -> Mul
        new CanonicalizationPass().run(g, history);
        // Step 2+: Lower Greater+Where into Loop A, and Mul into Loop B
        new LoopLoweringPass({
            coalesce: true,
            fuse: true,
            indexingMode: IndexingMode.Pointer,
        }).run(g, history);

        const depsOfReluStep = history.getDependentSteps(0);
        expect(depsOfReluStep.length).toBeGreaterThanOrEqual(1);
        // Step 1 (Neg canonicalization) must NOT be in Relu's dependent cone!
        expect(depsOfReluStep).not.toContain(1);

        // Cascade undo of Relu restores Relu while keeping Neg's Loop intact
        const undone = history.undoNodeCascade(reluId);
        expect(undone.length).toBe(1 + depsOfReluStep.length);
        const opsAfter = g
            .getOperationNodes()
            .toArray()
            .map((o) => o.type);
        expect(opsAfter).toContain("Relu");
        expect(opsAfter).toContain("Loop");
        expect(opsAfter).not.toContain("Neg");
    });

    it("implements DiscoverableGraphPass across decision-point passes with tracked opportunity application and selective undo", () => {
        // 1. Type guard checks
        expect(isDiscoverableGraphPass(new CanonicalizationPass())).toBe(true);
        expect(
            isDiscoverableGraphPass(
                new LoopLoweringPass({
                    coalesce: true,
                    fuse: true,
                    indexingMode: IndexingMode.Pointer,
                }),
            ),
        ).toBe(true);
        expect(isDiscoverableGraphPass(new LoopTilingPass({ tileSize: 4 }))).toBe(true);
        expect(isDiscoverableGraphPass(new VectorLoopLoweringPass({ vectorWidth: 4 }))).toBe(true);
        expect(isDiscoverableGraphPass(new MatrixTileLoweringPass({ matrixTile: [4, 4, 4] }))).toBe(
            true,
        );
        expect(isDiscoverableGraphPass(new ConvBnFoldingPass())).toBe(true);
        expect(isDiscoverableGraphPass(new DeadCodeEliminationPass())).toBe(false);

        // 2. Build graph with Tanh + Relu (shared X), MatMul [8,8]x[8,8], and Conv+BN
        const g = Graph.create().init(new OnnxGraph.Builder()).as(OnnxGraph);
        const b = new GraphBuilder(g, "disc_opp");
        const x = g
            .addNode("X")
            .init(new TensorNode.Builder(DataType.FLOAT, [8], "input"))
            .as(TensorNode);
        const [tOut] = b.createOp("Tanh", [x], {}, [{ type: DataType.FLOAT, shape: [8] }]);
        const [rOut] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [8] }]);
        if (tOut.is(TensorNode)) tOut.as(TensorNode).setType("output");
        if (rOut.is(TensorNode)) rOut.as(TensorNode).setType("output");

        const ma = g
            .addNode("MA")
            .init(new TensorNode.Builder(DataType.FLOAT, [8, 8], "input"))
            .as(TensorNode);
        const mb = g
            .addNode("MB")
            .init(new TensorNode.Builder(DataType.FLOAT, [8, 8], "input"))
            .as(TensorNode);
        const [mmOut] = b.createOp("MatMul", [ma, mb], {}, [
            { type: DataType.FLOAT, shape: [8, 8] },
        ]);
        if (mmOut.is(TensorNode)) mmOut.as(TensorNode).setType("output");

        const cx = g
            .addNode("CX")
            .init(new TensorNode.Builder(DataType.FLOAT, [1, 1, 3, 3], "input"))
            .as(TensorNode);
        const cw = b.createConstant("CW", makeTensorProto(DataType.FLOAT, [1, 1, 1, 1], [2]));
        const [cOut] = b.createOp("Conv", [cx, cw], {}, [
            { type: DataType.FLOAT, shape: [1, 1, 3, 3] },
        ]);
        const sc = b.createConstant("sc", makeTensorProto(DataType.FLOAT, [1], [1]));
        const bb = b.createConstant("bb", makeTensorProto(DataType.FLOAT, [1], [0]));
        const mn = b.createConstant("mn", makeTensorProto(DataType.FLOAT, [1], [0]));
        const vr = b.createConstant("vr", makeTensorProto(DataType.FLOAT, [1], [1]));
        const [bnOut] = b.createOp("BatchNormalization", [cOut, sc, bb, mn, vr], {}, [
            { type: DataType.FLOAT, shape: [1, 1, 3, 3] },
        ]);
        if (bnOut.is(TensorNode)) bnOut.as(TensorNode).setType("output");

        const customProfile: TargetProfile = {
            name: "discover-custom",
            description: "Custom profile for DiscoverableGraphPass checks",
            nativePrimitives: new Set(["Add", "Mul", "Greater", "Where", "Loop", "Gather"]),
            vectorWidth: 4,
            matrixTile: [4, 4, 4],
        };

        // 3. Discover opportunities across all decision-point passes without mutating graph
        const canonPass = new CanonicalizationPass(undefined, { targetProfile: customProfile });
        const canonOpps = canonPass.findOpportunities(g, { allMatchingRecipes: true });
        expect(canonOpps.map((o) => o.recipeName)).toEqual(
            expect.arrayContaining(["LowerRelu", "LowerTanhSigmoid", "LowerTanhDiv"]),
        );
        expect(new ConvBnFoldingPass().findOpportunities(g)).toHaveLength(1);
        expect(
            new MatrixTileLoweringPass({
                matrixTile: [4, 4, 4],
                targetProfile: customProfile,
            }).findOpportunities(g),
        ).toHaveLength(1);
        expect(
            new VectorLoopLoweringPass({
                vectorWidth: 4,
                targetProfile: customProfile,
            }).findOpportunities(g).length,
        ).toBeGreaterThanOrEqual(2);

        // 4. Apply atomic opportunities via TrackedGraphBuilder & exercise selective + cascade undo
        const history = new HistoryManager(g);
        const applyOpp = (opp: (typeof canonOpps)[number]): void => {
            const tb = new TrackedGraphBuilder(
                opp.targetGraph ?? g,
                opp.id,
                opp.description,
                opp.scopeTag ?? "disc",
            );
            opp.apply(tb);
            history.pushPatch(
                tb.commitPatch({
                    ...(opp.passName !== undefined ? { passName: opp.passName } : {}),
                    recipeName: opp.recipeName,
                    sourceNodeIds: [...opp.sourceNodeIds],
                    ...(opp.sourceOpTypes !== undefined
                        ? { sourceOpTypes: [...opp.sourceOpTypes] }
                        : {}),
                }),
            );
        };

        const reluOpp = canonOpps.find((o) => o.recipeName === "LowerRelu")!;
        const tanhOpp = canonOpps.find((o) => o.recipeName === "LowerTanhDiv")!;
        applyOpp(reluOpp); // Step 0
        applyOpp(tanhOpp); // Step 1 (independent on shared X)

        const sinhOpp = canonPass
            .findOpportunities(g, { allMatchingRecipes: true })
            .find((o) => o.recipeName === "LowerSinh")!;
        expect(sinhOpp).toBeDefined();
        applyOpp(sinhOpp); // Step 2 (depends on Step 1)

        // Step 0 is independently undoable; Step 1 is blocked by Step 2
        expect(history.canUndoStep(0).canUndo).toBe(true);
        expect(history.canUndoStep(1).canUndo).toBe(false);
        expect(history.canUndoStep(1).blockingStepIndices).toEqual([2]);

        history.undoNode(reluOpp.targetNodeId);
        expect(
            g
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Relu"),
        ).toBe(true);

        // Cascade undo of Tanh (now step 0) reverts Sinh + Tanh cleanly
        const cascaded = history.undoStepCascade(0);
        expect(cascaded).toHaveLength(2);
        expect(
            g
                .getOperationNodes()
                .toArray()
                .some((o) => o.type === "Tanh"),
        ).toBe(true);
        expect(history.getHistory()).toHaveLength(0);
    });
});
